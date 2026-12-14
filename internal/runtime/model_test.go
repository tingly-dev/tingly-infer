package runtime

import (
	"encoding/json"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestRejectRequests(t *testing.T) {
	h := new(Model).Handler()
	for _, body := range []string{
		`{}`, `{"model":"unknown"}`, `{"model":"stories260K","messages":[]}`,
		`{"model":"stories260K","messages":[{"role":"user","content":"hi"}],"stream":true}`,
		`{"model":"stories260K","messages":[{"role":"user","content":"hi"}],"max_tokens":512}`,
	} {
		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body)))
		if w.Code/100 != 4 || !json.Valid(w.Body.Bytes()) {
			t.Errorf("%s: %d %s", body, w.Code, w.Body)
		}
	}
}

func loadStories(t testing.TB) *Model {
	t.Helper()
	dir := os.Getenv("TINGLY_INFER_ASSETS")
	if dir == "" {
		t.Skip("set TINGLY_INFER_ASSETS to run the checkpoint test")
	}
	m, err := Load(filepath.Join(dir, "stories260K.bin"), filepath.Join(dir, "tok512.bin"))
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func TestStoriesHTTP(t *testing.T) {
	m := loadStories(t)
	h := m.Handler()
	for range 2 {
		t.Run("generate", func(t *testing.T) {
			t.Parallel()
			w := httptest.NewRecorder()
			h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"stories260K","messages":[{"role":"user","content":"Once upon a time"}],"max_tokens":48}`)))
			var res struct {
				Choices []struct{ Message struct{ Content string } }
				Usage   struct {
					Total int `json:"total_tokens"`
				}
			}
			if w.Code != 200 || json.Unmarshal(w.Body.Bytes(), &res) != nil || len(res.Choices) != 1 || !strings.HasPrefix(res.Choices[0].Message.Content, ", there was a little girl named Lily.") || res.Usage.Total != 53 {
				t.Fatalf("%d %s", w.Code, w.Body)
			}
		})
	}
}
