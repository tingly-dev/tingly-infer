package server

import (
	"encoding/json"
	"testing"
)

func TestAdapterOptions(t *testing.T) {
	scale := func(v float32) *float32 { return &v }
	for _, tc := range []struct {
		name  string
		req   ChatRequest
		scale float32
		err   bool
	}{
		{"base", ChatRequest{}, 0, false},
		{"default", ChatRequest{Adapter: "tone"}, 1, false},
		{"explicit", ChatRequest{Adapter: "tone", AdapterScale: scale(0)}, 0, false},
		{"fraction", ChatRequest{Adapter: "tone", AdapterScale: scale(0.5)}, 0.5, false},
		{"orphan", ChatRequest{AdapterScale: scale(1)}, 0, true},
	} {
		opt, err := tc.req.Options()
		if tc.err != (err != nil) {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if err == nil && (opt.Adapter != tc.req.Adapter || opt.AdapterScale != tc.scale) {
			t.Fatalf("%s: %+v", tc.name, opt)
		}
	}
	var req ChatRequest
	if err := json.Unmarshal([]byte(`{"model":"m","adapter":"tone","adapter_scale":2}`), &req); err != nil || req.Adapter != "tone" || req.AdapterScale == nil || *req.AdapterScale != 2 {
		t.Fatal(req, err)
	}
}
