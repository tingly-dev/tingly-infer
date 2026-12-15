package mlxrt

import (
	"errors"
	"runtime"
)

// Stream is an MLX execution stream. Streams are per OS thread: create one on
// the goroutine that will evaluate (after runtime.LockOSThread) and keep all
// calls for that executor on that goroutine.
type Stream struct {
	s *streamState
}

// ErrNilStream matches an operation without a stream.
var ErrNilStream = errors.New("mlxrt: nil stream")

type streamState struct {
	l       *Library
	h       handle
	cleanup runtime.Cleanup
}

func (s *Stream) handle() (handle, error) {
	if s == nil || s.s == nil || s.s.h == 0 {
		return 0, ErrNilStream
	}
	return s.s.h, nil
}

// Release frees the native stream. The stream must not be in use.
func (s *Stream) Release() {
	if s == nil || s.s == nil {
		return
	}
	st := s.s
	// See (*Array).Release: Stop while the attached pointer is reachable.
	st.cleanup.Stop()
	runtime.KeepAlive(st)
	callMu.Lock()
	h := st.h
	st.h = 0
	if h != 0 {
		st.l.m.streamFree(h)
	}
	callMu.Unlock()
}

// Device reports the stream's device and index.
func (s *Stream) Device() (Device, int, error) {
	h, err := s.handle()
	if err != nil {
		return 0, 0, err
	}
	var dev handle
	var typ, idx int32
	err = s.s.l.call("mlx_stream_get_device", func() int32 {
		if rc := s.s.l.m.streamGetDevice(&dev, h); rc != 0 {
			return rc
		}
		if rc := s.s.l.m.deviceGetType(&typ, dev); rc != 0 {
			return rc
		}
		return s.s.l.m.streamGetIndex(&idx, h)
	})
	if dev != 0 {
		callMu.Lock()
		s.s.l.m.deviceFree(dev)
		callMu.Unlock()
	}
	return Device(typ), int(idx), err
}

// DefaultDevice returns mlx_get_default_device. MLX's default is the GPU on
// Apple Silicon and the CPU elsewhere; a CPU-only build rejects
// SetDefaultDevice(GPU).
func (l *Library) DefaultDevice() (Device, error) {
	var dev handle
	var typ int32
	err := l.call("mlx_get_default_device", func() int32 {
		if rc := l.m.getDefaultDevice(&dev); rc != 0 {
			return rc
		}
		return l.m.deviceGetType(&typ, dev)
	})
	if dev != 0 {
		callMu.Lock()
		l.m.deviceFree(dev)
		callMu.Unlock()
	}
	return Device(typ), err
}

// SetDefaultDevice sets MLX's process-wide default device. Streams are
// thread-affine, but the default device is not: it affects every executor.
func (l *Library) SetDefaultDevice(d Device) error {
	var dev handle
	err := l.call("mlx_set_default_device", func() int32 {
		dev = l.m.deviceNewType(int32(d), 0)
		if dev == 0 {
			return 1
		}
		return l.m.setDefaultDevice(dev)
	})
	if dev != 0 {
		callMu.Lock()
		l.m.deviceFree(dev)
		callMu.Unlock()
	}
	return err
}

// DeviceAvailable reports mlx_device_is_available for d.
func (l *Library) DeviceAvailable(d Device) (bool, error) {
	var ok bool
	err := l.call("mlx_device_is_available", func() int32 {
		dev := l.m.deviceNewType(int32(d), 0)
		if dev == 0 {
			return 1
		}
		defer l.m.deviceFree(dev)
		return l.m.deviceAvailable(&ok, dev)
	})
	return ok, err
}

// newStream acquires a stream for the current thread.
func (l *Library) newStream(op string, d Device, fresh bool) (*Stream, error) {
	var sh handle
	err := l.call(op, func() int32 {
		dev := l.m.deviceNewType(int32(d), 0)
		if dev == 0 {
			return 1
		}
		defer l.m.deviceFree(dev)
		if fresh {
			sh = l.m.streamNewDevice(dev)
			if sh == 0 {
				return 1
			}
			return 0
		}
		return l.m.getDefaultStream(&sh, dev)
	})
	if err != nil {
		return nil, err
	}
	st := &streamState{l: l, h: sh}
	s := &Stream{s: st}
	st.cleanup = runtime.AddCleanup(st, func(h handle) {
		callMu.Lock()
		l.m.streamFree(h)
		callMu.Unlock()
	}, sh)
	return s, nil
}

// Stream returns the current thread's default stream for device d. Create it
// on the goroutine that will evaluate, with runtime.LockOSThread held.
func (l *Library) Stream(d Device) (*Stream, error) {
	return l.newStream("mlx_get_default_stream", d, false)
}

// NewStream creates a fresh stream on device d for the current thread.
func (l *Library) NewStream(d Device) (*Stream, error) {
	return l.newStream("mlx_stream_new_device", d, true)
}

// SetDefaultStream makes s the default stream of its device for this thread.
func (l *Library) SetDefaultStream(s *Stream) error {
	h, err := s.handle()
	if err != nil {
		return err
	}
	return l.call("mlx_set_default_stream", func() int32 {
		return l.m.setDefaultStream(h)
	})
}

// Eval materializes arrays now (mlx_eval).
func (l *Library) Eval(arrays ...*Array) error {
	if len(arrays) == 0 {
		return nil
	}
	return l.call("mlx_eval", func() int32 {
		v, rc := l.vector(arrays)
		if rc != 0 {
			return rc
		}
		defer l.m.vecFree(v)
		return l.m.eval(v)
	})
}

// AsyncEval schedules evaluation and returns immediately (mlx_async_eval).
// A failure then reaches the process-wide MLX error handler from a worker
// thread; this binding cannot attribute it to the call, so prefer Eval when
// the error matters.
func (l *Library) AsyncEval(arrays ...*Array) error {
	if len(arrays) == 0 {
		return nil
	}
	return l.call("mlx_async_eval", func() int32 {
		v, rc := l.vector(arrays)
		if rc != 0 {
			return rc
		}
		defer l.m.vecFree(v)
		return l.m.asyncEval(v)
	})
}

// vector builds an mlx_vector_array. The caller frees the result while still
// holding the MLX lock.
func (l *Library) vector(arrays []*Array) (handle, int32) {
	v := l.m.vecNew()
	if v == 0 {
		return 0, 1
	}
	for _, a := range arrays {
		if a == nil || a.s == nil || a.s.h == 0 {
			l.m.vecFree(v)
			return 0, 1
		}
		if rc := l.m.vecAppend(v, a.s.h); rc != 0 {
			l.m.vecFree(v)
			return 0, rc
		}
	}
	return v, 0
}
