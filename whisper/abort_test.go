package whisper

import (
	"context"
	"errors"
	"testing"
)

// A zero Context has no native handle, so a cancelled context must be
// reported before the binding touches it.
func TestTranscribeContextCanceled(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := (&Context{}).TranscribeContext(ctx, []float32{0}, Params{}); !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
}

func TestTranscribeContextEmptyAudio(t *testing.T) {
	if _, err := (&Context{}).TranscribeContext(context.Background(), nil, Params{}); !errors.Is(err, ErrTranscribe) {
		t.Fatalf("err = %v, want ErrTranscribe", err)
	}
}

// The abort callback routes through the context's current call, so the flag
// must follow that call's context.
func TestAbortRequested(t *testing.T) {
	c := &Context{}
	if c.abortRequested() {
		t.Fatal("a context with no call requested an abort")
	}
	ctx, cancel := context.WithCancel(context.Background())
	c.abortCtx.Store(&ctx)
	if c.abortRequested() {
		t.Fatal("a live context requested an abort")
	}
	cancel()
	if !c.abortRequested() {
		t.Fatal("a cancelled context did not request an abort")
	}
	c.abortCtx.Store(nil)
	if c.abortRequested() {
		t.Fatal("clearing the call left an abort requested")
	}
}

// pollAbort is the liveness signal the worker sends to its supervisor: each
// native callback poll advances Progress even while the call keeps running.
func TestPollAbortProgress(t *testing.T) {
	c := &Context{}
	if c.Progress() != 0 {
		t.Fatal("initial progress is not zero")
	}
	if c.pollAbort() {
		t.Fatal("live call requested abort")
	}
	if c.Progress() != 1 {
		t.Fatalf("progress = %d, want 1", c.Progress())
	}
	var nilCtx *Context
	if nilCtx.Progress() != 0 {
		t.Fatal("nil context progress is not zero")
	}
}
