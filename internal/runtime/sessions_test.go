package runtime

import (
	"encoding/json"
	"net/http/httptest"
	"os"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/backend/goinfer"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/server"
	"github.com/townsendmerino/goinfer/decoder"
)

func TestSessionCheckpoint(t *testing.T) {
	path := os.Getenv("TINGLY_QWEN")
	if path == "" {
		t.Skip("set TINGLY_QWEN")
	}
	m, err := OpenCPUWithOptions(path, CPUOptions{Sessions: 1})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	h := m.Handler()
	call := func(key, auth string, code int) (string, string, int) {
		t.Helper()
		req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"qwen2.5-0.5b-instruct","max_tokens":12,"messages":[{"role":"user","content":"中国的首都是哪里？请简短回答。"}]}`))
		req.Header.Set(server.SessionHeader, key)
		req.Header.Set("Authorization", auth)
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)
		if w.Code != code {
			t.Fatalf("status %d %s", w.Code, w.Body)
		}
		if code != 200 {
			return "", "", 0
		}
		var result struct {
			Choices []struct{ Message contracts.Message }
			Usage   struct {
				Details struct {
					Cached int `json:"cached_tokens"`
				} `json:"prompt_tokens_details"`
			}
		}
		if err := json.Unmarshal(w.Body.Bytes(), &result); err != nil || len(result.Choices) != 1 {
			t.Fatal(w.Body)
		}
		return w.Header().Get(server.SessionHeader), result.Choices[0].Message.Content, result.Usage.Details.Cached
	}
	key, cold, n := call("new", "A", 200)
	if key == "" || n != 0 || !strings.Contains(cold, "北京") {
		t.Fatal("bad initial generation")
	}
	call(key, "B", 409)
	same, warm, n := call(key, "A", 200)
	if key != same || warm != cold || n < 1 {
		t.Fatalf("prefix reuse=%d cold=%q warm=%q", n, cold, warm)
	}
	t.Logf("reused %d tokens", n)
	if id, _, n := call("", "A", 200); id != "" || n != 0 {
		t.Fatal("unexpected implicit reuse")
	}
}

// TestPrefixProfile is deliberately opt-in. Run without other inference jobs.
// Times cover prompt rendering, encoding, prefill and one generated token.
func TestPrefixProfile(t *testing.T) {
	if os.Getenv("TINGLY_PROFILE") != "1" {
		t.Skip("enable with TINGLY_PROFILE=1")
	}
	m, err := OpenCPUWithOptions(os.Getenv("TINGLY_QWEN"), CPUOptions{Context: 4096, Sessions: 1})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	for _, words := range []int{96, 1024, 3000} {
		msg := []contracts.Message{{Role: "user", Content: strings.Repeat(" hello", words) + " Say hi."}}
		session := m.engine.Model.NewSession(128)
		measure := func(s *decoder.Session) (contracts.Result, time.Duration) {
			start := time.Now()
			opt := contracts.ChatOptions{MaxTokens: 1}
			contracts.BindSession(&opt, &goinfer.State{Session: s})
			r, err := m.Chat(t.Context(), msg, opt, nil)
			elapsed := time.Since(start)
			if err != nil {
				t.Fatal(err)
			}
			return r, elapsed
		}
		ref, _ := measure(session)
		samples := 1
		if words == 96 {
			samples = 30
		}
		cold, warm := make([]time.Duration, samples), make([]time.Duration, samples)
		var reused int
		for i := range samples {
			a, x := measure(nil)
			b, y := measure(session)
			if a.Text != ref.Text || b.Text != ref.Text || b.CachedTokens < 1 {
				t.Fatal("prefix parity or reuse failed")
			}
			cold[i], warm[i], reused = x, y, b.CachedTokens
		}
		slices.Sort(cold)
		slices.Sort(warm)
		p95 := (95*samples+99)/100 - 1
		var mem runtime.MemStats
		runtime.ReadMemStats(&mem)
		if samples == 1 {
			t.Logf("tokens=%d cached=%d n=1 cold=%v warm=%v Go_heap=%d MiB", ref.PromptTokens, reused, cold[0], warm[0], mem.HeapAlloc>>20)
			continue
		}
		t.Logf("tokens=%d cached=%d n=%d cold_median=%v cold_p95=%v warm_median=%v warm_p95=%v Go_heap=%d MiB", ref.PromptTokens, reused, samples, cold[(samples-1)/2], cold[p95], warm[(samples-1)/2], warm[p95], mem.HeapAlloc>>20)
	}
}

// A recurrent model must restore more than attention KV when the user
// continues a conversation or replaces its last turn.
func TestQwen35SessionParity(t *testing.T) {
	path := os.Getenv("TINGLY_QWEN35")
	if path == "" {
		t.Skip("set TINGLY_QWEN35")
	}
	m, err := OpenCPUWithOptions(path, CPUOptions{Sessions: 1})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	session := m.engine.Model.NewSession(128)
	first := contracts.Message{Role: "user", Content: "中国的首都是哪里？请简短回答。"}
	compare := func(history []contracts.Message, expectReuse bool) string {
		t.Helper()
		opt := contracts.ChatOptions{MaxTokens: 24}
		ref, err := m.Chat(t.Context(), history, opt, nil)
		if err != nil {
			t.Fatal(err)
		}
		contracts.BindSession(&opt, &goinfer.State{Session: session})
		got, err := m.Chat(t.Context(), history, opt, nil)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("prompt=%d reused=%d", got.PromptTokens, got.CachedTokens)
		if expectReuse && got.CachedTokens == 0 {
			t.Fatal("continuation did not reuse prefix")
		}
		if got.Text == "" || got.Text != ref.Text || got.CompletionTokens != ref.CompletionTokens || got.FinishReason != ref.FinishReason {
			t.Fatalf("session=%+v fresh=%+v", got, ref)
		}
		return got.Text
	}
	answer := contracts.Message{Role: "assistant", Content: compare([]contracts.Message{first}, false)}
	for i, question := range []string{"只回答数字：1+1等于几？", "只回答数字：3+4等于几？"} {
		compare([]contracts.Message{first, answer, {Role: "user", Content: question}}, i == 0)
	}
}
