package runtime

import (
	"context"
	"errors"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/scheduler"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
)

func TestRuntimeSharesAdmission(t *testing.T) {
	closed := 0
	ep := &endpoint{caps: Capabilities{Streaming: true}, admission: scheduler.NewAdmission(1, 0, 0), close: func() error { closed++; return nil }}
	r := &Runtime{id: "local", ep: ep}
	ep.generate = func(ctx context.Context, _ []contracts.Message, _ contracts.ChatOptions, emit func(string) error) (contracts.Result, error) {
		return contracts.Result{}, emit("text")
	}
	h := r.Handler()
	sentinel := errors.New("disconnect")
	_, err := r.Chat(t.Context(), nil, contracts.ChatOptions{}, func(string) error {
		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"local"}`)))
		if w.Code != 429 {
			t.Fatal(w.Code)
		}
		return sentinel
	})
	if !errors.Is(err, sentinel) || ep.admission.Active() != 0 {
		t.Fatal(err)
	}
	r.Close()
	r.Close()
	if _, err = r.Chat(t.Context(), nil, contracts.ChatOptions{}, nil); !errors.Is(err, ErrClosed) || closed != 1 {
		t.Fatal(err, closed)
	}
}
