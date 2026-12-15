package isolate

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/observe"
)

const childEnv = "TINGLY_ISOLATE_TEST_CHILD"

func TestMain(m *testing.M) {
	if mode := os.Getenv(childEnv); mode != "" && Child() {
		os.Exit(child(mode))
	}
	os.Exit(m.Run())
}

// child runs the test worker. echo streams each message content as one
// event; the other modes break the handshake.
func child(mode string) int {
	conn, token, err := Open()
	if err != nil {
		return 3
	}
	switch mode {
	case "badtoken":
		token = strings.Repeat("0", len(token))
	case "silent":
		time.Sleep(time.Hour)
	case "exit":
		return 7
	}
	Serve(conn, token, Handler{
		Control: func(_ context.Context, method string, body []byte) ([]byte, error) {
			switch method {
			case "env":
				return []byte(os.Getenv(EnvToken) + os.Getenv(EnvChannel)), nil
			case "fail":
				return nil, errors.New("refused")
			}
			return body, nil
		},
		Chat: func(ctx context.Context, req *ChatRequest, send func(*Event) error) (*Reply, error) {
			for _, m := range req.Messages {
				if err := send(&Event{Kind: EventText, Text: m.Content}); err != nil {
					return nil, err
				}
			}
			return &Reply{Result: contracts.Result{Text: req.Key, PromptTokens: len(req.Messages)}}, nil
		},
		Embed: func(_ context.Context, req *EmbedRequest, _ func(*Event) error) (*EmbedReply, error) {
			out := &EmbedReply{PromptTokens: len(req.Texts)}
			for _, text := range req.Texts {
				out.Vectors = append(out.Vectors, []float32{float32(len(text)), 1})
			}
			return out, nil
		},
		Code: func(error) string { return "test" },
	}, time.Second)
	return 0
}

func start(t *testing.T, mode string, load time.Duration) (*Worker, error) {
	t.Helper()
	t.Setenv(childEnv, mode)
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	w, err := Start(Config{Command: []string{exe}, LoadTimeout: load})
	if w != nil {
		t.Cleanup(func() { w.Close() })
	}
	return w, err
}

func TestHandshakeFailures(t *testing.T) {
	for mode, want := range map[string]string{"badtoken": "handshake failed", "silent": "deadline", "exit": "exit status 7"} {
		if _, err := start(t, mode, 500*time.Millisecond); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: %v", mode, err)
		}
	}
}

func TestChildEnvironmentCleared(t *testing.T) {
	w, err := start(t, "echo", 0)
	if err != nil {
		t.Fatal(err)
	}
	c, err := w.Client(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	f, err := c.Call(t.Context(), &Frame{Method: "env"}, false, nil)
	if err != nil || len(f.Body) != 0 {
		t.Fatalf("%q %v", f.Body, err)
	}
	f, err = c.Call(t.Context(), &Frame{Method: "fail"}, false, nil)
	if err != nil || f.Err == nil || f.Err.Code != "test" || f.Err.Message != "refused" {
		t.Fatal(f, err)
	}
}

// Calls share one channel; a slow event consumer does not hold up others.
func TestMultiplexedCalls(t *testing.T) {
	w, err := start(t, "echo", 0)
	if err != nil {
		t.Fatal(err)
	}
	c, err := w.Client(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	release := make(chan struct{})
	slow := make(chan error, 1)
	go func() {
		_, err := c.Call(t.Context(), &Frame{Chat: &ChatRequest{Messages: []contracts.Message{{Content: "a"}, {Content: "b"}}}}, true, func(*Event) error {
			<-release
			return nil
		})
		slow <- err
	}()
	var wg sync.WaitGroup
	for i := range 8 {
		wg.Go(func() {
			key := fmt.Sprint(i)
			var got []string
			msgs := []contracts.Message{{Content: key + "-1"}, {Content: key + "-2"}, {Content: key + "-3"}}
			f, err := c.Call(t.Context(), &Frame{Chat: &ChatRequest{Messages: msgs, Key: key}}, true, func(ev *Event) error {
				got = append(got, ev.Text)
				return nil
			})
			if err != nil || f.Reply.Result.Text != key || strings.Join(got, ",") != key+"-1,"+key+"-2,"+key+"-3" {
				t.Errorf("%d: %v %v", i, got, err)
			}
		})
	}
	wg.Wait()
	close(release)
	if err := <-slow; err != nil {
		t.Fatal(err)
	}
}

// Killing the child fails the in-flight call with ErrLost and restarts it.
func TestKillRestarts(t *testing.T) {
	w, err := start(t, "echo", 0)
	if err != nil {
		t.Fatal(err)
	}
	c, _ := w.Client(t.Context())
	pid := w.Stats().PID
	w.Kill()
	for w.Stats().Crashes == 0 {
		time.Sleep(5 * time.Millisecond)
	}
	if _, err := c.Call(t.Context(), &Frame{Method: "x"}, false, nil); !errors.Is(err, ErrLost) {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(t.Context(), 20*time.Second)
	defer cancel()
	c, err = w.Client(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if f, err := c.Call(ctx, &Frame{Method: "x", Body: []byte("ok")}, false, nil); err != nil || string(f.Body) != "ok" {
		t.Fatal(err)
	}
	s := w.Stats()
	if s.Crashes != 1 || s.Kills != 1 || s.Restarts != 1 || s.PID == pid || s.State != StateReady {
		t.Fatalf("%+v", s)
	}
	w.Close()
	if s := w.Stats(); s.Kills != 1 {
		t.Fatalf("graceful close counted a forced kill: %+v", s)
	}
	if _, err := w.Client(ctx); !errors.Is(err, ErrClosed) {
		t.Fatal(err)
	}
	if _, err := c.Call(ctx, &Frame{Method: "x"}, false, nil); !errors.Is(err, ErrClosed) {
		t.Fatal(err)
	}
}

// Options must survive the wire unchanged, including pointer-to-zero and
// the json:"-" fields that the HTTP schema hides.
func TestChatRequestRoundTrip(t *testing.T) {
	off := false
	opt := contracts.ChatOptions{ParallelToolCalls: &off, Priority: 2, MaxTokens: 9, LogitBias: map[int]float32{5: 0, 7: -1},
		Prefix: cache.PrefixKey{Scope: "s"}, Identity: cache.Identity{Tenant: "t", User: "u"}, ToolChoice: []byte(`"auto"`)}
	opt.Tools = []contracts.Tool{{Type: "function", CacheControl: &contracts.CacheControl{Type: "ephemeral", TTL: "1h"}}}
	msgs := []contracts.Message{{Role: "user", Blocks: []contracts.Block{
		{Type: contracts.BlockImage, Source: &contracts.ImageSource{Type: "base64", MediaType: "image/png", Data: "aW1n"}},
		{Type: contracts.BlockToolResult, ToolUseID: "x", CacheControl: &contracts.CacheControl{Type: "ephemeral"}, Content: []contracts.Block{{Type: contracts.BlockText, Text: "r"}}},
	}}}
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	conn := NewConn(r, w)
	defer conn.Close()
	go conn.Send(&Frame{Op: OpCall, Chat: NewChatRequest(msgs, opt)})
	f, err := conn.Recv()
	if err != nil {
		t.Fatal(err)
	}
	if f.Chat.Options.ParallelToolCalls != nil {
		t.Log("gob now keeps pointers to zero values")
	}
	got := f.Chat.ChatOptions()
	if got.ParallelToolCalls == nil || *got.ParallelToolCalls || got.Priority != 2 || len(got.LogitBias) != 2 || got.Prefix.Scope != "s" || got.Identity.User != "u" || string(got.ToolChoice) != `"auto"` || len(got.Tools) != 1 || got.Tools[0].CacheControl == nil || got.Tools[0].CacheControl.TTL != "1h" {
		t.Fatalf("%+v", got)
	}
	if b := f.Chat.Messages[0].Blocks; len(b) != 2 || b[0].Type != contracts.BlockImage || b[0].Source == nil || b[0].Source.Data != "aW1n" || b[1].Content[0].Text != "r" || b[1].CacheControl == nil {
		t.Fatalf("%+v", f.Chat.Messages)
	}
	if (&ChatRequest{}).ChatOptions().ParallelToolCalls != nil {
		t.Fatal("unset became set")
	}
}

// An embedding batch must survive the wire in order, including the
// passthrough prefix policy, pooling expectation and float32 vectors.
func TestEmbedWire(t *testing.T) {
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	conn := NewConn(r, w)
	defer conn.Close()
	req := &EmbedRequest{Texts: []string{"a", "bb", ""}, Prefix: PrefixPassthrough, Pooling: "mean", Dim: 3}
	vectors := [][]float32{{1, 2, 3}, {-1, 0.5, 0}, {0, 0, 1}}
	done := make(chan error, 1)
	go func() {
		if err := conn.Send(&Frame{ID: 7, Op: OpCall, Embed: req}); err != nil {
			done <- err
			return
		}
		done <- conn.Send(&Frame{ID: 7, Op: OpDone, Reply: &Reply{Embed: &EmbedReply{Vectors: vectors, PromptTokens: 9, Sample: observe.Sample{Total: 12.5}}}})
	}()
	f, err := conn.Recv()
	if err != nil {
		t.Fatal(err)
	}
	if f.Embed == nil || f.Embed.Prefix != PrefixPassthrough || f.Embed.Pooling != "mean" || f.Embed.Dim != 3 || len(f.Embed.Texts) != 3 || f.Embed.Texts[1] != "bb" {
		t.Fatalf("%+v", f.Embed)
	}
	f, err = conn.Recv()
	if err != nil {
		t.Fatal(err)
	}
	if f.Reply == nil || f.Reply.Embed == nil || f.Reply.Embed.PromptTokens != 9 || f.Reply.Embed.Sample.Total != 12.5 {
		t.Fatalf("%+v", f.Reply)
	}
	got := f.Reply.Embed.Vectors
	if len(got) != len(vectors) {
		t.Fatalf("%d vectors", len(got))
	}
	for i := range vectors {
		for j := range vectors[i] {
			if got[i][j] != vectors[i][j] {
				t.Fatalf("vector %d differs at %d: %v != %v", i, j, got[i], vectors[i])
			}
		}
	}
	if err := <-done; err != nil {
		t.Fatal(err)
	}
}
