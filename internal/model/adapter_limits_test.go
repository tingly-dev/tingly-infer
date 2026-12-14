package model

import (
	"testing"

	tpl "github.com/tingly-dev/tingly-infer/internal/template"
)

func TestTemplateOverridePreservesInklingLimits(t *testing.T) {
	m := Spec{Info: Info{Architecture: "inkling2_loop", Context: 4096}, Program: &tpl.Program{Renderer: "raw"}}
	if err := selectAdapter(&m); err != nil {
		t.Fatal(err)
	}
	if !m.SingleSequence || m.MaxContext != 512 {
		t.Fatalf("override changed decoder limits: single=%v context=%d", m.SingleSequence, m.MaxContext)
	}
}
