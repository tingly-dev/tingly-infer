package server

import (
	"context"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/media"
	"github.com/tingly-dev/tingly-infer/protocol"
)

// The body budget is computed from protocol's media bounds. Keep them equal to
// the policy internal/media applies to the same request, or the decoder could
// admit a body the media checks then reject (or the reverse).
func TestProtocolMediaBoundsMatchPolicy(t *testing.T) {
	p := media.DefaultPolicy()
	if protocol.MaxImages != p.MaxImages || protocol.MaxImageBytes != p.MaxImageBytes ||
		protocol.MaxAudios != p.MaxAudios || protocol.MaxAudioBytes != p.MaxAudioBytes {
		t.Fatalf("protocol media bounds %d/%d/%d/%d diverge from media policy %d/%d/%d/%d",
			protocol.MaxImages, protocol.MaxImageBytes, protocol.MaxAudios, protocol.MaxAudioBytes,
			p.MaxImages, p.MaxImageBytes, p.MaxAudios, p.MaxAudioBytes)
	}
}

// A JSON body over the route cap answers 413 through the MaxBytesReader path,
// not a generic 400, so clients can tell an oversized body apart.
func TestOversizedJSONBodyIs413(t *testing.T) {
	h := imageHandler(t, func(context.Context, ImageRequest) (ImageResult, error) {
		t.Fatal("oversized request reached the engine")
		return ImageResult{}, nil
	})
	body := `{"model":"img","prompt":"` + strings.Repeat("a", protocol.MaxImageBodyBytes) + `"}`
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/images/generations", strings.NewReader(body)))
	if rec.Code != 413 || !strings.Contains(rec.Body.String(), "request body too large") {
		t.Fatalf("%d %s", rec.Code, rec.Body.String())
	}
}
