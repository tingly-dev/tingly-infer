package whisper

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/ebitengine/purego"
)

// whisper_full accepts an abort callback that it polls while encoding and
// decoding. The binding registers one process-wide callback and passes the
// context id as user data, because purego callbacks cannot be created per call
// without exhausting its fixed callback pool.
var (
	abortOnce    sync.Once
	abortFunc    uintptr
	nextContext  atomic.Uint64
	liveContexts sync.Map // uint64 -> *Context
)

// registerAbort assigns the context an id and makes it reachable from the
// callback. NewContext calls it once the native context exists.
func (c *Context) registerAbort() {
	abortOnce.Do(func() {
		abortFunc = purego.NewCallback(func(userData unsafe.Pointer) bool {
			v, ok := liveContexts.Load(uint64(uintptr(userData)))
			if !ok {
				// The context was freed while whisper.cpp still polled it.
				return true
			}
			return v.(*Context).pollAbort()
		})
	})
	c.id = nextContext.Add(1)
	liveContexts.Store(c.id, c)
}

// pollAbort records one native abort-callback poll and reports whether the
// running TranscribeContext was cancelled.
func (c *Context) pollAbort() bool {
	c.progress.Add(1)
	return c.abortRequested()
}

// abortRequested reports whether the running TranscribeContext was cancelled.
func (c *Context) abortRequested() bool {
	ctx := c.abortCtx.Load()
	return ctx != nil && (*ctx).Err() != nil
}

func (c *Context) unregisterAbort() {
	if c.id != 0 {
		liveContexts.Delete(c.id)
	}
}

// abortTarget is the callback pointer and user data passed to whisper_full.
func abortTarget(c *Context) (uintptr, uintptr) {
	return abortFunc, uintptr(c.id)
}

// TranscribeContext is Transcribe with cancellation. Cancelling ctx makes the
// native abort callback stop whisper_full; the returned error is then ctx's
// error rather than the native return code. The abort callback is polled by
// whisper.cpp between decoder steps, so a call returns promptly on cancel.
func (c *Context) TranscribeContext(ctx context.Context, samples []float32, p Params) (Result, error) {
	if err := ctx.Err(); err != nil {
		return Result{}, err
	}
	if len(samples) == 0 {
		return Result{}, fmt.Errorf("%w: empty audio", ErrTranscribe)
	}
	if err := p.validate(); err != nil {
		return Result{}, err
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.abortCtx.Store(&ctx)
	defer c.abortCtx.Store(nil)
	res, err := c.transcribe(samples, p)
	if ctx.Err() != nil {
		return Result{}, ctx.Err()
	}
	return res, err
}
