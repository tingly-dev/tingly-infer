package runtime

import (
	"encoding/json"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/server"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
)

func TestSessionCheckpoint(t *testing.T) {
	path := testassets.Getenv("TINGLY_QWEN")
	if path == "" {
		testassets.Skip(t, "set TINGLY_QWEN")
	}
	m := openLlama(t, path, CPUOptions{Sessions: 1})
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
