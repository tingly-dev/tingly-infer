package runtime

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/backend/llamacpp"
	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/isolate"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	"github.com/tingly-dev/tingly-infer/whisper"
)

// fakeWorkerEnv makes a re-executed test binary serve fakeWorkerModel.
const fakeWorkerEnv = "TINGLY_INFER_TEST_FAKE_WORKER"

// fakeEmbedEnv selects the fake model's embedding shape: "both" exposes chat
// and embeddings, "only" is an encoder-only embedding checkpoint.
const fakeEmbedEnv = "TINGLY_INFER_TEST_FAKE_EMBED"

// fakeLoadEnv makes the fake worker block inside its load call.
const fakeLoadEnv = "TINGLY_INFER_TEST_FAKE_LOAD"

// TestMain lets the test binary act as an isolated worker.
func TestMain(m *testing.M) {
	if os.Getenv(fakeWorkerEnv) != "" {
		workerOpen = fakeWorkerModel
		workerOpenImage = fakeWorkerImageModel
		workerOpenSpeech = fakeWorkerSpeechModel
	}
	MaybeRunWorker()
	os.Exit(m.Run())
}

// fakeWorkerModel acts on the last user message: "crash" dies mid-stream,
// "hang" blocks without progress and ignores cancellation, "slow" streams
// until cancelled, "tool" calls a tool, anything else answers "hello world".
func fakeWorkerModel(req workerLoad) (*endpoint, error) {
	if os.Getenv(fakeLoadEnv) == "hang" {
		// The host must be able to kill a child stuck in native load.
		select {}
	}
	o := req.Options
	spec := fakeIsolatedSpec()
	ep := &endpoint{
		spec:         spec,
		caps:         Capabilities{Streaming: true, Tools: true, SessionCache: o.Sessions > 0},
		backend:      "llama",
		window:       o.Context,
		admission:    scheduler.NewAdmission(max(1, o.Parallel), o.Queue, time.Second),
		observations: new(observe.Recorder),
		sessions:     cache.New(o.Sessions, 0, time.Minute, func() cache.State { return nil }),
		generate:     fakeWorkerGenerate,
		close:        func() error { return nil },
	}
	if mode := os.Getenv(fakeEmbedEnv); mode != "" {
		ep.caps.Embedding = true
		ep.caps.EmbeddingOnly = mode == "only"
		ep.spec.Embedding, ep.spec.EmbeddingOnly = true, ep.caps.EmbeddingOnly
		ep.spec.Pooling, ep.spec.EmbeddingDim = "mean", 8
		ep.embed = fakeWorkerEmbed
	}
	return ep, nil
}

// fakeWorkerEmbed derives an ordered vector per text. "crash", "hang" and
// "slow" exercise the failure paths exactly as their chat counterparts do.
func fakeWorkerEmbed(ctx context.Context, texts []string) (backend.Embeddings, error) {
	for _, text := range texts {
		switch text {
		case "crash":
			time.Sleep(20 * time.Millisecond)
			go panic("simulated native crash")
			select {}
		case "hang":
			select {}
		case "slow":
			for {
				// Real progress keeps the watchdog from killing a healthy call.
				observe.From(ctx).Step()
				select {
				case <-ctx.Done():
					return backend.Embeddings{}, ctx.Err()
				case <-time.After(10 * time.Millisecond):
				}
			}
		}
	}
	out := backend.Embeddings{Tokens: len(texts)}
	for _, text := range texts {
		vec := make([]float32, 8)
		for i := range vec {
			sum := 0
			for j, b := range []byte(text) {
				sum += int(b) * (j + i + 1)
			}
			vec[i] = float32(sum%17) + 0.5
		}
		out.Vectors = append(out.Vectors, vec)
	}
	return out, nil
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

// fakeWorkerSpeechModel stands in for the whisper context. The prompt drives
// the failure mode; the request is still decoded and limited like the real
// path, so tests exercise the shared decode code.
func fakeWorkerSpeechModel(spec SpeechSpec, o CPUOptions) (*endpoint, error) {
	b := &speechBackend{
		spec: spec, version: "fake-1.9.6",
		info: whisper.Info{ModelType: "fake", Multilingual: true},
	}
	b.transcribe = func(ctx context.Context, req SpeechRequest) (SpeechResult, error) {
		return fakeSpeechTranscribe(ctx, spec, req)
	}
	b.closeFn = func() error { return nil }
	return newSpeechEndpoint(spec, o, b), nil
}

func fakeSpeechTranscribe(ctx context.Context, spec SpeechSpec, req SpeechRequest) (SpeechResult, error) {
	samples, audio, err := decodeSpeechAudio(req.Audio, spec.MaxBytes, spec.MaxSeconds)
	if err != nil {
		return SpeechResult{}, err
	}
	switch req.Prompt {
	case "cancel":
		<-ctx.Done()
		return SpeechResult{}, ctx.Err()
	case "crash":
		time.Sleep(10 * time.Millisecond)
		go panic("simulated whisper crash")
		select {}
	case "busy":
		return SpeechResult{}, fmt.Errorf("%w: admission full", scheduler.ErrBusy)
	case "policy":
		return SpeechResult{}, fmt.Errorf("%w: bad language", ErrPolicy)
	case "backend":
		return SpeechResult{}, errors.New("native whisper failed")
	case "hang":
		// Ignore context and never report native progress.
		select {}
	}
	half := len(samples) / 2
	_, task := speechTranslate(spec, req)
	return SpeechResult{
		Text: "fake transcript", Language: cmpOr(req.Language, "en"), Task: task, Audio: audio,
		Segments: []SpeechSegment{
			{Text: "fake ", Start: 0, End: time.Duration(half) * time.Second / whisper.SampleRate},
			{Text: "transcript", Start: time.Duration(half) * time.Second / whisper.SampleRate, End: audio},
		},
	}, nil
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

// fakeEmbedSpec is the host descriptor of the fake embedding model.
func fakeEmbedSpec(only bool) (s model.Spec) {
	s = fakeIsolatedSpec()
	s.Embedding, s.EmbeddingOnly = true, only
	s.Pooling, s.EmbeddingDim = "mean", 8
	return s
}

// isolatedEmbedOptions has no sessions or prefixes: an encoder-only
// checkpoint has no chat KV state.
func isolatedEmbedOptions(hang time.Duration) CPUOptions {
	return CPUOptions{Backend: "llama", Library: "unused", Parallel: 1, Context: 512,
		Isolation: &Isolation{HangTimeout: hang, MaxBackoff: 200 * time.Millisecond}}
}

// fakeVector mirrors fakeWorkerEmbed so tests can assert ordering.
func fakeVector(text string) []float32 {
	vec := make([]float32, 8)
	for i := range vec {
		sum := 0
		for j, b := range []byte(text) {
			sum += int(b) * (j + i + 1)
		}
		vec[i] = float32(sum%17) + 0.5
	}
	return vec
}

func openFakeIsolatedEmbed(t *testing.T, mode string, o CPUOptions) *Runtime {
	t.Helper()
	t.Setenv(fakeWorkerEnv, "1")
	t.Setenv(fakeEmbedEnv, mode)
	ep, err := loadIsolated("fake.gguf", fakeEmbedSpec(mode == "only"), o)
	if err != nil {
		t.Fatal(err)
	}
	r := &Runtime{id: "fake-isolated", ep: ep}
	t.Cleanup(func() { r.Close() })
	return r
}

func newFakeIsolatedManager(t *testing.T, spec model.Spec, o CPUOptions) *Manager {
	t.Helper()
	t.Setenv(fakeWorkerEnv, "1")
	m, err := newManager([]ModelConfig{{ID: "iso", Path: "fake.gguf", Options: o}}, 0, &Manager{
		resolve: func(ModelConfig) (model.Spec, error) { return spec, nil },
		open:    loadEndpoint,
	})
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func say(prompt string) []contracts.Message {
	return []contracts.Message{{Role: "user", Content: prompt}}
}

// A forced shutdown must kill a child that is still inside model load, before
// the endpoint (and its worker handle) is published.
func TestTerminateWorkersDuringLoad(t *testing.T) {
	t.Setenv(fakeWorkerEnv, "1")
	t.Setenv(fakeLoadEnv, "hang")
	iso := &Isolation{HangTimeout: time.Minute, LoadTimeout: time.Minute}
	o := CPUOptions{Backend: "llama", Library: "unused", Parallel: 1, Context: 512, Isolation: iso}
	done := make(chan error, 1)
	go func() {
		_, err := loadIsolated("fake.gguf", fakeIsolatedSpec(), o)
		done <- err
	}()
	deadline := time.Now().Add(10 * time.Second)
	for iso.trackedWorkers() == 0 {
		if time.Now().After(deadline) {
			t.Fatal("a loading child was not tracked")
		}
		time.Sleep(5 * time.Millisecond)
	}
	if n := iso.terminateWorkers(); n != 1 {
		t.Fatalf("killed %d workers", n)
	}
	select {
	case err := <-done:
		if err == nil {
			t.Fatal("a hung load returned success")
		}
	case <-time.After(10 * time.Second):
		t.Fatal("killing the loading child did not unblock load")
	}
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

// Embed runs on the same child as chat when the model declares pooled
// embeddings: vectors keep input order and chat keeps working afterwards.
func TestIsolatedEmbedBoth(t *testing.T) {
	r := openFakeIsolatedEmbed(t, "both", isolatedOptions(time.Minute))
	texts := []string{"a", "bb", "ccc"}
	vectors, usage, err := r.Embed(t.Context(), texts)
	if err != nil || len(vectors) != len(texts) || usage.InputTokens != len(texts) {
		t.Fatalf("%v %+v", err, usage)
	}
	for i, text := range texts {
		want := fakeVector(text)
		if len(vectors[i]) != len(want) {
			t.Fatalf("vector %d width %d", i, len(vectors[i]))
		}
		for j := range want {
			if vectors[i][j] != want[j] {
				t.Fatalf("vector %d differs at %d: %v != %v", i, j, vectors[i], want)
			}
		}
	}
	// The child is not restarted between the two kinds of call.
	if res, err := r.Chat(t.Context(), say("hi"), contracts.ChatOptions{MaxTokens: 8}, nil); err != nil || res.Text != "hello world" {
		t.Fatal(res, err)
	}
	if st := r.Status(); !st.Capabilities.Embedding || st.Capabilities.EmbeddingOnly || st.Worker.Crashes != 0 {
		t.Fatalf("%+v", st)
	}
	if m := r.Metrics(); m.EmbeddingRequests != 1 || m.EmbeddingTokens != uint64(len(texts)) || m.Requests != 2 {
		t.Fatalf("%+v", m)
	}
	// The single-model HTTP handler advertises and serves both calls even
	// though the vectors cross the worker wire and no local embed func exists.
	h := r.Handler()
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("GET", "/v1/models", nil))
	var list struct {
		Data []struct {
			ID   string `json:"id"`
			Caps struct {
				Chat       bool `json:"chat"`
				Embeddings bool `json:"embeddings"`
			} `json:"capabilities"`
		} `json:"data"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &list); err != nil || len(list.Data) != 1 || !list.Data[0].Caps.Chat || !list.Data[0].Caps.Embeddings {
		t.Fatalf("models %s: %v", w.Body.String(), err)
	}
	w = httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/embeddings", strings.NewReader(`{"model":"fake-isolated","input":["a"]}`)))
	if w.Code != 200 {
		t.Fatalf("handler embeddings %d: %s", w.Code, w.Body.String())
	}
}

// A pooled decoder chat checkpoint may declare a GGUF embedding_length that
// differs from llama.cpp's output width; the worker's engine is authoritative.
func TestIsolatedEmbedPooledDeclaredWidth(t *testing.T) {
	t.Setenv(fakeWorkerEnv, "1")
	t.Setenv(fakeEmbedEnv, "both")
	spec := fakeEmbedSpec(false)
	spec.EmbeddingDim = 4 // disagrees with the worker's actual width 8
	ep, err := loadIsolated("fake.gguf", spec, isolatedOptions(time.Minute))
	if err != nil {
		t.Fatal(err)
	}
	r := &Runtime{id: spec.ID, ep: ep}
	defer r.Close()
	vectors, _, err := r.Embed(t.Context(), []string{"a"})
	if err != nil || len(vectors) != 1 || len(vectors[0]) != 8 {
		t.Fatalf("%v %v", vectors, err)
	}
}

// An encoder-only checkpoint can be declared isolated and is embedding-only.
// Chat keeps the in-process rejection message.
func TestIsolatedEmbedOnly(t *testing.T) {
	r := openFakeIsolatedEmbed(t, "only", isolatedEmbedOptions(time.Minute))
	if _, _, err := r.Embed(t.Context(), []string{"a"}); err != nil {
		t.Fatal(err)
	}
	_, err := r.Chat(t.Context(), say("hi"), contracts.ChatOptions{MaxTokens: 8}, nil)
	if !errors.Is(err, ErrUnsupported) || !strings.Contains(err.Error(), "embeddings only") {
		t.Fatalf("chat on embedding model: %v", err)
	}
	if st := r.Status(); !st.Capabilities.Embedding || !st.Capabilities.EmbeddingOnly {
		t.Fatalf("%+v", st.Capabilities)
	}
}

// A crash mid-embed fails the in-flight call with a retriable error; the
// next request waits for the restart and succeeds.
func TestIsolatedEmbedCrashRestarts(t *testing.T) {
	r := openFakeIsolatedEmbed(t, "both", isolatedOptions(time.Minute))
	pid := r.Status().Worker.PID
	if _, _, err := r.Embed(t.Context(), []string{"crash"}); !errors.Is(err, ErrWorker) || !errors.Is(err, ErrBusy) {
		t.Fatalf("%v", err)
	}
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	if vectors, _, err := r.Embed(ctx, []string{"ok"}); err != nil || len(vectors) != 1 {
		t.Fatal(vectors, err)
	}
	st := r.Status()
	if st.Worker == nil || st.Worker.Crashes != 1 || st.Worker.Restarts != 1 || st.Worker.State != isolate.StateReady || st.Worker.PID == pid {
		t.Fatalf("%+v", st.Worker)
	}
	// A crash is a failed request, not admission backpressure.
	if m := r.Metrics(); m.EmbeddingFailed != 1 || m.EmbeddingBusy != 0 {
		t.Fatalf("%+v", m)
	}
}

// The watchdog kills a child whose embedding makes no progress, and the next
// request succeeds after the restart.
func TestIsolatedEmbedHang(t *testing.T) {
	r := openFakeIsolatedEmbed(t, "both", isolatedOptions(400*time.Millisecond))
	start := time.Now()
	if _, _, err := r.Embed(t.Context(), []string{"hang"}); !errors.Is(err, ErrWorker) || !strings.Contains(err.Error(), "hung") || time.Since(start) > 10*time.Second {
		t.Fatal(err, time.Since(start))
	}
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	if _, _, err := r.Embed(ctx, []string{"ok"}); err != nil {
		t.Fatal(err)
	}
	if st := r.Status(); st.Worker.Hangs != 1 || st.Worker.Crashes != 0 {
		t.Fatalf("%+v", st.Worker)
	}
}

// Cancelling an embed frees the child without killing it; it keeps serving.
func TestIsolatedEmbedCancel(t *testing.T) {
	r := openFakeIsolatedEmbed(t, "both", isolatedOptions(time.Minute))
	ctx, cancel := context.WithTimeout(t.Context(), 150*time.Millisecond)
	defer cancel()
	if _, _, err := r.Embed(ctx, []string{"slow"}); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatal(err)
	}
	if st := r.Status(); st.Active != 0 || st.Worker.Crashes != 0 || st.Worker.Hangs != 0 || st.Worker.Restarts != 0 {
		t.Fatalf("%+v", st)
	}
	if _, _, err := r.Embed(t.Context(), []string{"ok"}); err != nil {
		t.Fatal(err)
	}
	if m := r.Metrics(); m.EmbeddingCanceled != 1 {
		t.Fatalf("%+v", m)
	}
}

// Oversize batches are rejected before the wire, so the child is untouched.
func TestIsolatedEmbedOversize(t *testing.T) {
	r := openFakeIsolatedEmbed(t, "both", isolatedOptions(time.Minute))
	pid := r.Status().Worker.PID
	many := make([]string, llamacpp.MaxEmbedInputs+1)
	for i := range many {
		many[i] = "x"
	}
	if _, _, err := r.Embed(t.Context(), many); err == nil || !strings.Contains(err.Error(), "limit 2048") {
		t.Fatalf("many: %v", err)
	}
	if _, _, err := r.Embed(t.Context(), []string{strings.Repeat("x", MaxEmbedBytes+1)}); err == nil || !strings.Contains(err.Error(), "bytes") {
		t.Fatalf("bytes: %v", err)
	}
	if st := r.Status(); st.Worker.PID != pid || st.Worker.Crashes != 0 {
		t.Fatalf("%+v", st.Worker)
	}
	if _, _, err := r.Embed(t.Context(), []string{"ok"}); err != nil {
		t.Fatal(err)
	}
}

// A Manager advertises and routes both calls for a pooled chat model and
// only embeddings for an encoder-only one.
func TestIsolatedEmbedManager(t *testing.T) {
	for _, tc := range []struct {
		name  string
		mode  string
		spec  func() model.Spec
		opts  CPUOptions
		chat  bool
		embed bool
	}{
		{"both", "both", func() model.Spec { return fakeEmbedSpec(false) }, isolatedOptions(time.Minute), true, true},
		{"only", "only", func() model.Spec { return fakeEmbedSpec(true) }, isolatedEmbedOptions(time.Minute), false, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv(fakeEmbedEnv, tc.mode)
			m := newFakeIsolatedManager(t, tc.spec(), tc.opts)
			defer m.Close()
			if vectors, _, err := m.Embed(t.Context(), "iso", []string{"a", "b"}); err != nil || len(vectors) != 2 {
				t.Fatal(vectors, err)
			}
			if _, err := m.Chat(t.Context(), "iso", say("hi"), contracts.ChatOptions{MaxTokens: 8}, nil); tc.chat != (err == nil) {
				t.Fatalf("chat available=%v: %v", tc.chat, err)
			}
			w := httptest.NewRecorder()
			m.ServeHTTP(w, httptest.NewRequest("GET", "/v1/models", nil))
			var list struct {
				Data []struct {
					ID   string `json:"id"`
					Caps struct {
						Chat       bool `json:"chat"`
						Embeddings bool `json:"embeddings"`
					} `json:"capabilities"`
				} `json:"data"`
			}
			if err := json.Unmarshal(w.Body.Bytes(), &list); err != nil || len(list.Data) != 1 {
				t.Fatalf("%s: %v", w.Body.String(), err)
			}
			if got := list.Data[0].Caps; got.Chat != tc.chat || got.Embeddings != tc.embed {
				t.Fatalf("caps %+v", got)
			}
			w = httptest.NewRecorder()
			m.ServeHTTP(w, httptest.NewRequest("POST", "/v1/embeddings", strings.NewReader(`{"model":"iso","input":["a"]}`)))
			if w.Code != 200 {
				t.Fatalf("embeddings route %d: %s", w.Code, w.Body.String())
			}
			// A crash mid-embedding is a retriable failure at the HTTP layer.
			w = httptest.NewRecorder()
			m.ServeHTTP(w, httptest.NewRequest("POST", "/v1/embeddings", strings.NewReader(`{"model":"iso","input":["crash"]}`)))
			if w.Code != 429 || w.Header().Get("Retry-After") == "" {
				t.Fatalf("crash route %d: %s", w.Code, w.Body.String())
			}
			for deadline := time.Now().Add(30 * time.Second); ; time.Sleep(10 * time.Millisecond) {
				st := m.Status()["iso"]
				// A one-replica service reports the replica directly; more
				// replicas are nested.
				crashed := st.Runtime != nil && st.Runtime.Worker != nil &&
					st.Runtime.Worker.Crashes > 0 && st.Runtime.Worker.State == "ready"
				for _, r := range st.Replicas {
					crashed = crashed || r.Runtime != nil && r.Runtime.Worker != nil &&
						r.Runtime.Worker.Crashes > 0 && r.Runtime.Worker.State == "ready"
				}
				if crashed {
					break
				}
				if time.Now().After(deadline) {
					t.Fatal("worker did not restart")
				}
			}
			w = httptest.NewRecorder()
			m.ServeHTTP(w, httptest.NewRequest("POST", "/v1/embeddings", strings.NewReader(`{"model":"iso","input":["ok"]}`)))
			if w.Code != 200 {
				t.Fatalf("after restart %d: %s", w.Code, w.Body.String())
			}
		})
	}
}

func TestIsolationValidation(t *testing.T) {
	spec := fakeIsolatedSpec()
	for _, o := range []CPUOptions{
		{Backend: "mlx", Isolation: &Isolation{}},                                    // workers run llama.cpp only
		{Backend: "llama", Library: "x", OffloadLayers: -2, Isolation: &Isolation{}}, // Metal planner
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
