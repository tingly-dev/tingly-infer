package isolate

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/observe"
)

// Handler is the child's implementation of the calls.
type Handler struct {
	// Control runs a low-frequency call: load, status, forget or gpus.
	Control func(ctx context.Context, method string, body []byte) ([]byte, error)
	// Chat runs one generation. send forwards an event to the host. A
	// returned Reply is sent even with an error, for its timings and status.
	Chat func(ctx context.Context, req *ChatRequest, send func(*Event) error) (*Reply, error)
	// Image runs one image generation. send forwards progress to the host,
	// which also counts it as watchdog progress.
	Image func(ctx context.Context, req *ImageRequest, send func(*Event) error) (*ImageReply, error)
	// Embed runs one embedding batch. Progress ticks prove liveness to the
	// host watchdog just like chat events do.
	Embed func(ctx context.Context, req *EmbedRequest, send func(*Event) error) (*EmbedReply, error)
	// Transcribe runs one whole-file transcription. A long native call sends
	// periodic progress frames so the host watchdog does not mistake it for a
	// hang; cancelling ctx aborts the native call between decoder steps.
	Transcribe func(ctx context.Context, req *TranscribeRequest, send func(*Event) error) (*TranscribeReply, error)
	// Status returns a snapshot for pongs, nil before the model is loaded.
	Status func() []byte
	// Code classifies an error for the host.
	Code func(error) string
	// Detail optionally attaches structured data to an error reply, for
	// example a failed load's probe result. The host interprets it by method.
	Detail func(error) []byte
}

// ProgressEvery throttles progress frames of one call.
const ProgressEvery = 250 * time.Millisecond

// Child reports whether this process was started by a supervisor.
func Child() bool { return os.Getenv(EnvChannel) != "" }

// Open connects a child to its supervisor and returns its token. It clears
// the channel and token variables so that nothing the child starts inherits
// them.
func Open() (*Conn, string, error) {
	channel, token := os.Getenv(EnvChannel), os.Getenv(EnvToken)
	os.Unsetenv(EnvChannel)
	os.Unsetenv(EnvToken)
	in, out, ok := strings.Cut(channel, ",")
	a, errA := strconv.ParseUint(in, 10, 64)
	b, errB := strconv.ParseUint(out, 10, 64)
	if !ok || errA != nil || errB != nil || token == "" {
		return nil, "", errors.New("invalid worker channel")
	}
	r, w := os.NewFile(uintptr(a), "worker-in"), os.NewFile(uintptr(b), "worker-out")
	if r == nil || w == nil {
		return nil, "", errors.New("invalid worker channel descriptors")
	}
	return NewConn(r, w), token, nil
}

// Serve answers calls until the host closes the channel or it breaks. It
// then cancels running calls and waits up to grace for them to return.
func Serve(conn *Conn, token string, h Handler, grace time.Duration) error {
	if err := conn.Send(&Frame{Op: OpHello, Token: token}); err != nil {
		return err
	}
	var mu sync.Mutex
	cancels := map[uint64]context.CancelFunc{}
	var wg sync.WaitGroup
	for {
		f, err := conn.Recv()
		if err != nil {
			mu.Lock()
			for _, cancel := range cancels {
				cancel()
			}
			mu.Unlock()
			done := make(chan struct{})
			go func() { wg.Wait(); close(done) }()
			select {
			case <-done:
			case <-time.After(grace):
			}
			return err
		}
		switch f.Op {
		case OpPing:
			var body []byte
			if h.Status != nil {
				body = h.Status()
			}
			conn.Send(&Frame{ID: f.ID, Op: OpPong, Body: body})
		case OpCancel:
			mu.Lock()
			if cancel := cancels[f.ID]; cancel != nil {
				cancel()
			}
			mu.Unlock()
		case OpCall:
			ctx, cancel := context.WithCancel(context.Background())
			mu.Lock()
			cancels[f.ID] = cancel
			mu.Unlock()
			wg.Add(1)
			go func() {
				defer wg.Done()
				reply := serveCall(ctx, conn, h, f)
				mu.Lock()
				delete(cancels, f.ID)
				mu.Unlock()
				cancel()
				conn.Send(reply)
			}()
		}
	}
}

func serveCall(ctx context.Context, conn *Conn, h Handler, f *Frame) (reply *Frame) {
	reply = &Frame{ID: f.ID, Op: OpDone}
	var err error
	defer func() {
		// A Go panic is a bug, not a native crash: report it and keep serving.
		if p := recover(); p != nil {
			err = fmt.Errorf("worker panic: %v", p)
		}
		if err != nil {
			reply.Err = &Error{Message: err.Error()}
			if h.Code != nil {
				reply.Err.Code = h.Code(err)
			}
			if h.Detail != nil {
				reply.Err.Detail = h.Detail(err)
			}
		}
	}()
	if f.Chat == nil && f.Image == nil && f.Embed == nil && f.Transcribe == nil {
		if h.Control == nil {
			err = fmt.Errorf("unsupported call %q", f.Method)
			return reply
		}
		reply.Body, err = h.Control(ctx, f.Method, f.Body)
		return reply
	}
	if f.Image != nil {
		if h.Image == nil {
			err = errors.New("image calls are not supported by this worker")
			return reply
		}
		var out *ImageReply
		out, err = h.Image(ctx, f.Image, func(ev *Event) error {
			return conn.Send(&Frame{ID: f.ID, Op: OpEvent, Event: ev})
		})
		if out != nil {
			reply.Reply = &Reply{Image: out}
			if h.Status != nil {
				reply.Reply.Status = h.Status()
			}
		}
		return reply
	}
	if f.Embed != nil {
		if h.Embed == nil {
			err = errors.New("embedding calls are not supported by this worker")
			return reply
		}
		ctx, send := watched(ctx, conn, f.ID)
		var out *EmbedReply
		out, err = h.Embed(ctx, f.Embed, send)
		if out != nil {
			reply.Reply = &Reply{Embed: out}
			if h.Status != nil {
				reply.Reply.Status = h.Status()
			}
		}
		return reply
	}
	if f.Transcribe != nil {
		if h.Transcribe == nil {
			err = errors.New("transcription calls are not supported by this worker")
			return reply
		}
		ctx, send := watched(ctx, conn, f.ID)
		var out *TranscribeReply
		out, err = h.Transcribe(ctx, f.Transcribe, send)
		if out != nil {
			reply.Reply = &Reply{Transcribe: out}
			if h.Status != nil {
				reply.Reply.Status = h.Status()
			}
		}
		return reply
	}
	ctx, send := watched(ctx, conn, f.ID)
	reply.Reply, err = h.Chat(ctx, f.Chat, send)
	return reply
}

// watched returns a context whose progress ticks are forwarded to the host
// as empty event frames, plus the event sender for the call. The host counts
// both as watchdog progress.
func watched(ctx context.Context, conn *Conn, id uint64) (context.Context, func(*Event) error) {
	var last atomic.Int64
	now := time.Now().UnixNano()
	last.Store(now)
	send := func(ev *Event) error {
		last.Store(time.Now().UnixNano())
		return conn.Send(&Frame{ID: id, Op: OpEvent, Event: ev})
	}
	tick := func() {
		now, prev := time.Now().UnixNano(), last.Load()
		if now-prev >= int64(ProgressEvery) && last.CompareAndSwap(prev, now) {
			conn.Send(&Frame{ID: id, Op: OpEvent, Event: &Event{Kind: EventProgress}})
		}
	}
	return observe.WithTick(ctx, tick), send
}
