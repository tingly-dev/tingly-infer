package plan_test

import (
	"encoding/json"
	"os"
	"testing"

	"github.com/tingly-dev/tingly-infer/mlx/plan"
)

// TestPublicParse uses only the exported API and the committed real-config
// fixtures, as an external consumer would.
func TestPublicParse(t *testing.T) {
	config, err := os.ReadFile("testdata/configs/qwen2.json")
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile("testdata/headers/qwen2.json")
	if err != nil {
		t.Fatal(err)
	}
	var fixture struct {
		Tensors map[string]struct {
			DType string `json:"dtype"`
			Shape []int  `json:"shape"`
		} `json:"tensors"`
	}
	if err := json.Unmarshal(raw, &fixture); err != nil {
		t.Fatal(err)
	}
	headers := make(map[string]plan.Tensor, len(fixture.Tensors))
	for name, e := range fixture.Tensors {
		headers[name] = plan.Tensor{DType: e.DType, Shape: e.Shape}
	}

	p, err := plan.Parse(config, headers)
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	if p.Architecture.Family != plan.Qwen2 {
		t.Fatalf("family = %q, want %q", p.Architecture.Family, plan.Qwen2)
	}
	if p.Dims.Layers == 0 || p.Dims.HeadDim == 0 {
		t.Fatalf("unexpected dims: %+v", p.Dims)
	}
	if _, err := p.JSON(); err != nil {
		t.Fatalf("JSON: %v", err)
	}
}
