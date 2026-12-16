package runtime

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
)

// TestContextOverflowLive pins the policy against the real Qwen2.5-0.5B Q8_0
// at a 512-token window: the default policy returns a 400 that names the
// budget, and truncate drops the oldest round, reports the dropped tokens and
// still answers the current question.
func TestContextOverflowLive(t *testing.T) {
	path := os.Getenv("TINGLY_QWEN")
	if path == "" {
		t.Skip("set TINGLY_QWEN to the official Q8_0 checkpoint")
	}
	long := strings.Repeat("这是一段用来填满上下文的长文本。", 60)
	msgs := []contracts.Message{
		{Role: "user", Content: "请记住下面的内容。" + long},
		{Role: "assistant", Content: "好的，我记住了。"},
		{Role: "user", Content: "中国的首都是哪里？请用一句话回答。"},
	}
	body := func(model string) string {
		raw, err := json.Marshal(map[string]any{"model": model, "messages": msgs, "max_tokens": 32, "temperature": 0})
		if err != nil {
			t.Fatal(err)
		}
		return string(raw)
	}

	t.Run("error", func(t *testing.T) {
		m, err := OpenCPUWithOptions(path, CPUOptions{Context: 512})
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		w := httptest.NewRecorder()
		m.Handler().ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body(m.ID()))))
		t.Logf("error policy status=%d body=%s", w.Code, w.Body.String())
		if w.Code != http.StatusBadRequest {
			t.Fatalf("status %d: %s", w.Code, w.Body)
		}
		var e struct {
			Error struct{ Message, Param, Code string }
		}
		if err := json.Unmarshal(w.Body.Bytes(), &e); err != nil {
			t.Fatal(err)
		}
		if e.Error.Code != "context_length_exceeded" || e.Error.Param != "messages" || !strings.Contains(e.Error.Message, "context is 512") {
			t.Fatalf("error %+v", e.Error)
		}
	})

	t.Run("truncate", func(t *testing.T) {
		m, err := OpenCPUWithOptions(path, CPUOptions{Context: 512, Policy: Policy{ContextOverflow: contracts.OverflowTruncate}})
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		w := httptest.NewRecorder()
		m.Handler().ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body(m.ID()))))
		t.Logf("truncate status=%d body=%s", w.Code, w.Body.String())
		if w.Code != http.StatusOK {
			t.Fatalf("status %d: %s", w.Code, w.Body)
		}
		var c struct {
			Choices []struct {
				Message struct{ Content string }
			}
			Usage struct {
				Prompt    int `json:"prompt_tokens"`
				Truncated int `json:"truncated_tokens"`
			}
		}
		if err := json.Unmarshal(w.Body.Bytes(), &c); err != nil {
			t.Fatal(err)
		}
		if c.Usage.Truncated <= 0 || c.Usage.Prompt <= 0 || c.Usage.Prompt+32 > 512 {
			t.Fatalf("usage %+v", c.Usage)
		}
		if len(c.Choices) != 1 || !strings.Contains(c.Choices[0].Message.Content, "北京") {
			t.Fatalf("answer %+v", c.Choices)
		}
	})
}
