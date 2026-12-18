package main

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/catalog"
)

func TestPlanRAMGuidance(t *testing.T) {
	cat, err := catalog.Load()
	if err != nil {
		t.Fatal(err)
	}
	const gib = uint64(1 << 30)

	// Matching by configured ID and by the setup layout's parent directory.
	if m, ok := catalogModelFor(cat, "qwen3-4b", ""); !ok || m.Name != "qwen3-4b" {
		t.Fatalf("ID match = %+v, %v", m, ok)
	}
	if m, ok := catalogModelFor(cat, "custom-id", "/opt/models/qwen3-4b/model.gguf"); !ok || m.Name != "qwen3-4b" {
		t.Fatalf("path match = %+v, %v", m, ok)
	}
	if _, ok := catalogModelFor(cat, "custom-id", "/opt/models/other/model.gguf"); ok {
		t.Fatal("matched an unrelated path")
	}
	if _, ok := catalogModelFor(nil, "qwen3-4b", ""); ok {
		t.Fatal("matched without a catalog")
	}

	for _, tc := range []struct {
		name        string
		total, free uint64
		known       bool
		wantVerdict string
		wantText    string
	}{
		{"ok", 16 * gib, 8 * gib, true, "ok", "qwen3-4b needs about 4 GiB RAM (8 GiB recommended); you have 16 total, 8 available"},
		{"tight", 6 * gib, 6 * gib, true, "tight", "you have 6 total, 6 available (tight)"},
		{"insufficient", 2 * gib, 2 * gib, true, "insufficient", "you have 2 total (below minimum)"},
		{"unknown", 0, 0, false, "unknown", "host memory unknown"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ram := planRAMGuidance(cat, "qwen3-4b", "", tc.total, tc.free, tc.known)
			if ram == nil {
				t.Fatal("expected RAM guidance")
			}
			if ram.MinGiB != 4 || ram.RecommendedGiB != 8 || ram.Verdict != tc.wantVerdict {
				t.Fatalf("ram = %+v", ram)
			}
			if !strings.Contains(ram.Guidance, tc.wantText) {
				t.Fatalf("guidance = %q, want %q", ram.Guidance, tc.wantText)
			}
		})
	}
	if ram := planRAMGuidance(cat, "not-in-catalog", "/tmp/other/model.gguf", 16*gib, 8*gib, true); ram != nil {
		t.Fatalf("unexpected guidance: %+v", ram)
	}
}

func TestPlanPrintsRAMGuidance(t *testing.T) {
	cat, err := catalog.Load()
	if err != nil {
		t.Fatal(err)
	}
	ram := planRAMGuidance(cat, "qwen3-4b", "", 16<<30, 8<<30, true)
	res := planResult{
		Command: "plan", Schema: planSchema, Kind: "embedding",
		Model:   planModel{ID: "qwen3-4b", Name: "model.gguf"},
		Request: planRequest{Replicas: 1, Devices: 1}, RAM: ram,
		Devices: []planDevice{{Name: "device0", Theoretical: true}},
		Summary: planSummary{Unit: "replica", Requested: 1, Maximum: -1, Fits: true, LimitedBy: "memory"},
	}
	var out bytes.Buffer
	printPlan(&out, res)
	if !strings.Contains(out.String(), "memory: qwen3-4b needs about 4 GiB RAM (8 GiB recommended); you have 16 total, 8 available") {
		t.Fatalf("missing RAM line:\n%s", out.String())
	}
	raw, err := json.Marshal(res)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(raw), `"ram":{"model":"qwen3-4b","min_gib":4,"recommended_gib":8`) {
		t.Fatalf("JSON missing ram guidance: %s", raw)
	}
}
