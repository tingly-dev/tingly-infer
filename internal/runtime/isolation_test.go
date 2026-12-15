package runtime

import (
	"context"
	"errors"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

// fakeWorkerEnv makes a re-executed test binary serve fakeWorkerModel.
const fakeWorkerEnv = "TINGLY_INFER_TEST_FAKE_WORKER"

// TestMain lets the test binary act as an isolated worker.
func TestMain(m *testing.M) {
	if os.Getenv(fakeWorkerEnv) != "" {
		workerOpen = fakeWorkerModel
		workerOpenImage = fakeWorkerImageModel
	}
	MaybeRunWorker()
	os.Exit(m.Run())
}

// fakeWorkerModel acts on the last user message: "crash" dies mid-stream,
// "hang" blocks without progress and ignores cancellation, "slow" streams
// until cancelled, "tool" calls a tool, anything else answers "hello world".
func fakeWorkerModel(req workerLoad) (*endpoint, error) {
	o := req.Options
	return &endpoint{
		spec:         fakeIsolatedSpec(),
		caps:         Capabilities{Streaming: true, Tools: true, SessionCache: o.Sessions > 0},
		backend:      "llama",
		window:       o.Context,
		admission:    scheduler.NewAdmission(max(1, o.Parallel), o.Queue, time.Second),
		observations: new(observe.Recorder),
		sessions:     cache.New(o.Sessions, 0, time.Minute, func() cache.State { return nil }),
		generate:     fakeWorkerGenerate,
		close:        func() error { return nil },
	}, nil
}

func fakeWorkerGenerate(ctx context.Context, msgs []contracts.Message, opt contracts.ChatOptions, emit func(string) error) (contracts.Result, error) {
	prompt := msgs[len(msgs)-1].Content
	trace := observe.From(ctx)
	trace.Begin(3)
	piece := func(s string) error {
		trace.Token()
		if err := contracts.Start(opt); err != nil {
			return err
		}
		if opt.OnBlock != nil {
			if err := opt.OnBlock(contracts.BlockEvent{Kind: contracts.BlockDelta, Block: contracts.Block{Type: contracts.BlockText, Text: s}}); err != nil {
				return err
			}
		}
		if emit != nil {
			return emit(s)
		}
		return nil
	}
	switch prompt {
	case "crash":
		if err := piece("partial"); err != nil {
			return contracts.Result{}, err
		}
		time.Sleep(50 * time.Millisecond)
		go panic("simulated native crash")
		select {}
	case "hang":
		select {}
	case "slow":
		for i := 0; ; i++ {
			if err := ctx.Err(); err != nil {
				return contracts.Result{}, err
			}
			if err := piece("x"); err != nil {
				return contracts.Result{}, err
			}
			time.Sleep(10 * time.Millisecond)
		}
	case "tool":
		var c contracts.ToolCall
		c.ID, c.Type, c.Function.Name, c.Function.Arguments = "call_1", "function", "lookup", `{"q":"x"}`
		if opt.OnToolCall != nil {
			if err := opt.OnToolCall(0, c); err != nil {
				return contracts.Result{}, err
			}
		}
		return contracts.Result{ToolCalls: []contracts.ToolCall{c}, FinishReason: "tool_calls", StopReason: contracts.StopToolUse, PromptTokens: 3, CompletionTokens: 4}, nil
	}
	for _, s := range []string{"hello", " world"} {
		if err := piece(s); err != nil {
			return contracts.Result{}, err
		}
	}
	return contracts.Result{Text: "hello world", Blocks: []contracts.Block{{Type: contracts.BlockText, Text: "hello world"}},
		PromptTokens: 3, CompletionTokens: 2, FinishReason: "stop", StopReason: contracts.StopEndTurn}, nil
}

func fakeIsolatedSpec() (s model.Spec) {
	s.Info.ID, s.Info.SHA256, s.Sequences, s.Tools = "fake-isolated", "sha-fake", true, true
	return s
}

func isolatedOptions(hang time.Duration) CPUOptions {
	return CPUOptions{Backend: "llama", Library: "unused", Parallel: 2, Sessions: 2, Context: 512,
		Isolation: &Isolation{HangTimeout: hang, MaxBackoff: 200 * time.Millisecond}}
}

func openFakeIsolated(t *testing.T, o CPUOptions) *Runtime {
	t.Helper()
	t.Setenv(fakeWorkerEnv, "1")
	ep, err := loadIsolated("fake.gguf", fakeIsolatedSpec(), o)
	if err != nil {
		t.Fatal(err)
	}
	r := &Runtime{id: "fake-isolated", ep: ep}
	t.Cleanup(func() { r.Close() })
	return r
}

func say(prompt string) []contracts.Message {
	return []contracts.Message{{Role: "user", Content: prompt}}
}

func TestIsolatedChat(t *testing.T) {
	r := openFakeIsolated(t, isolatedOptions(time.Minute))
	var text strings.Builder
	var blocks int
	res, err := r.Chat(t.Context(), say("hi"), contracts.ChatOptions{MaxTokens: 8, OnBlock: func(contracts.BlockEvent) error { blocks++; return nil }},
		func(s string) error { text.WriteString(s); return nil })
	if err != nil || res.Text != "hello world" || text.String() != "hello world" || blocks != 2 || res.Usage().OutputTokens != 2 {
		t.Fatalf("%+v %q %d %v", res, text.String(), blocks, err)
	}
	var calls []string
	res, err = r.Chat(t.Context(), say("tool"), contracts.ChatOptions{MaxTokens: 8, OnToolCall: func(_ int, c contracts.ToolCall) error {
		calls = append(calls, c.Function.Name)
		return nil
	}}, nil)
	if err != nil || len(calls) != 1 || calls[0] != "lookup" || res.StopReason != contracts.StopToolUse {
		t.Fatal(res, calls, err)
	}
	// A failing callback stops the request with its own error.
	stop := errors.New("client gone")
	if _, err := r.Chat(t.Context(), say("slow"), contracts.ChatOptions{MaxTokens: 8}, func(string) error { return stop }); !errors.Is(err, stop) {
		t.Fatal(err)
	}
	st := r.Status()
	if st.Worker == nil || st.Worker.State != "ready" || st.Worker.PID == 0 || st.SessionLimit != 2 || st.Backend != "llama" {
		t.Fatalf("%+v", st)
	}
	if m := r.Metrics(); m.Requests != 3 || m.Failed != 1 || m.Output != 2 {
		t.Fatalf("%+v", m)
	}
}

// A crash mid-stream fails the in-flight request with a retriable error and
// loses the worker's sessions; the next request succeeds after the restart.
func TestIsolatedCrashRestarts(t *testing.T) {
	r := openFakeIsolated(t, isolatedOptions(time.Minute))
	res, key, err := r.ChatSession(t.Context(), "tb", "", say("hi"), contracts.ChatOptions{MaxTokens: 8}, nil)
	if err != nil || key == "" || res.Text != "hello world" {
		t.Fatal(res, key, err)
	}
	if st := r.Status(); st.Sessions != 1 {
		t.Fatalf("%+v", st)
	}
	var streamed string
	_, err = r.Chat(t.Context(), say("crash"), contracts.ChatOptions{MaxTokens: 8}, func(s string) error { streamed += s; return nil })
	if !errors.Is(err, ErrWorker) || !errors.Is(err, ErrBusy) || streamed != "partial" || !strings.Contains(err.Error(), "exit status 2") {
		t.Fatalf("%q %v", streamed, err)
	}
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	if res, err := r.Chat(ctx, say("hi"), contracts.ChatOptions{MaxTokens: 8}, nil); err != nil || res.Text != "hello world" {
		t.Fatal(res, err)
	}
	if _, _, err := r.ChatSession(ctx, "tb", key, say("hi"), contracts.ChatOptions{MaxTokens: 8}, nil); !errors.Is(err, cache.ErrStale) {
		t.Fatal("session survived the crash:", err)
	}
	st := r.Status()
	if st.Worker.Crashes != 1 || st.Worker.Restarts != 1 || st.Worker.Hangs != 0 || st.Worker.State != "ready" || !strings.Contains(st.Worker.LastExit, "exit status 2") {
		t.Fatalf("%+v", st.Worker)
	}
	if m := r.Metrics(); m.Busy != 0 || m.Failed != 2 {
		t.Fatalf("crash and stale session count as errors: %+v", m)
	}
	var b strings.Builder
	if err := r.WriteMetrics(&b); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{`tingly_infer_worker_crashes_total{model="fake-isolated",replica="0"} 1`, `tingly_infer_worker_restarts_total{model="fake-isolated",replica="0"} 1`, `tingly_infer_worker_up{model="fake-isolated",replica="0"} 1`} {
		if !strings.Contains(b.String(), want) {
			t.Fatalf("missing %s in\n%s", want, b.String())
		}
	}
}

// The watchdog kills a worker whose request makes no progress.
func TestIsolatedHangWatchdog(t *testing.T) {
	r := openFakeIsolated(t, isolatedOptions(400*time.Millisecond))
	// Progress ticks keep a long, otherwise silent request alive.
	ctx, cancel := context.WithTimeout(t.Context(), 1500*time.Millisecond)
	defer cancel()
	if _, err := r.Chat(ctx, say("slow"), contracts.ChatOptions{MaxTokens: 8}, nil); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatal(err)
	}
	if st := r.Status(); st.Worker.Hangs != 0 {
		t.Fatalf("progressing request killed: %+v", st.Worker)
	}
	started := time.Now()
	_, err := r.Chat(t.Context(), say("hang"), contracts.ChatOptions{MaxTokens: 8}, nil)
	if !errors.Is(err, ErrWorker) || !strings.Contains(err.Error(), "hung") || time.Since(started) > 10*time.Second {
		t.Fatal(err, time.Since(started))
	}
	ctx, cancel = context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	if res, err := r.Chat(ctx, say("hi"), contracts.ChatOptions{MaxTokens: 8}, nil); err != nil || res.Text != "hello world" {
		t.Fatal(res, err)
	}
	if st := r.Status(); st.Worker.Hangs != 1 || st.Worker.Crashes != 0 {
		t.Fatalf("%+v", st.Worker)
	}
}

// Cancelling forwards to the worker, which stops and keeps serving.
func TestIsolatedCancel(t *testing.T) {
	r := openFakeIsolated(t, isolatedOptions(time.Minute))
	ctx, cancel := context.WithCancel(t.Context())
	n := 0
	_, err := r.Chat(ctx, say("slow"), contracts.ChatOptions{MaxTokens: 8}, func(string) error {
		if n++; n == 3 {
			cancel()
		}
		return nil
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	if st := r.Status(); st.Active != 0 || st.Worker.Crashes != 0 || st.Worker.Restarts != 0 {
		t.Fatalf("%+v", st)
	}
	if res, err := r.Chat(t.Context(), say("hi"), contracts.ChatOptions{MaxTokens: 8}, nil); err != nil || res.Text != "hello world" {
		t.Fatal(res, err)
	}
	if m := r.Metrics(); m.Canceled != 1 {
		t.Fatalf("%+v", m)
	}
}

// Isolated instances under a Manager keep lifecycle, unloading and status.
func TestIsolatedManager(t *testing.T) {
	t.Setenv(fakeWorkerEnv, "1")
	o := isolatedOptions(time.Minute)
	m, err := newManager([]ModelConfig{{ID: "iso", Path: "fake.gguf", Options: o, Replicas: []Replica{{}, {}}}}, 0, &Manager{
		resolve: func(ModelConfig) (model.Spec, error) { return fakeIsolatedSpec(), nil },
		open:    loadEndpoint,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if res, err := m.Chat(t.Context(), "iso", say("hi"), contracts.ChatOptions{MaxTokens: 8}, nil); err != nil || res.Text != "hello world" {
		t.Fatal(res, err)
	}
	if _, err := m.Chat(t.Context(), "iso", say("crash"), contracts.ChatOptions{MaxTokens: 8}, nil); !errors.Is(err, ErrWorker) {
		t.Fatal(err)
	}
	s := m.Status()["iso"]
	var crashes uint64
	for _, r := range s.Replicas {
		if r.Runtime != nil && r.Runtime.Worker != nil {
			crashes += r.Runtime.Worker.Crashes
		}
	}
	if crashes != 1 {
		t.Fatalf("%+v", s)
	}
	if err := m.Unload("iso"); err != nil {
		t.Fatal(err)
	}
	if s := m.Status()["iso"]; s.State != "registered" || s.Unloads != 1 {
		t.Fatalf("%+v", s)
	}
}

func TestIsolationValidation(t *testing.T) {
	spec := fakeIsolatedSpec()
	for _, o := range []CPUOptions{
		{Isolation: &Isolation{}}, // GoInfer CPU
		{Backend: "llama", Library: "x", GPULayers: -2, Isolation: &Isolation{}}, // Metal planner
		{Backend: "llama", Library: "x", Isolation: &Isolation{HangTimeout: -1}},
		{Backend: "llama", Library: "x", Isolation: &Isolation{Command: []string{""}}},
	} {
		if _, err := o.resolve(spec); err == nil {
			t.Fatalf("accepted %+v", o)
		}
	}
	if _, err := (CPUOptions{Backend: "llama", Library: "x", Isolation: &Isolation{}}).resolve(spec); err != nil {
		t.Fatal(err)
	}
}
