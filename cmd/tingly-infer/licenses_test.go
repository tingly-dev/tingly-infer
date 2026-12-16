package main

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/notices"
)

func TestRunLicensesText(t *testing.T) {
	var out strings.Builder
	if err := runLicenses(nil, &out); err != nil {
		t.Fatal(err)
	}
	text := out.String()
	for _, want := range []string{
		"llama.cpp", "stable-diffusion.cpp", "MLX", "mlx-c", "purego", "MIT", "Model weights",
		"THIRD_PARTY_NOTICES.md", "License text: https://", "License body: the licence type is included",
		"License body: not bundled in release archives",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("licenses output misses %q", want)
		}
	}
}

func TestRunLicensesJSON(t *testing.T) {
	var out strings.Builder
	if err := runLicenses([]string{"-json"}, &out); err != nil {
		t.Fatal(err)
	}
	var doc notices.Document
	if err := json.Unmarshal([]byte(out.String()), &doc); err != nil {
		t.Fatalf("licenses -json is not a notices document: %v", err)
	}
	if len(doc.Groups) == 0 {
		t.Fatal("licenses -json has no groups")
	}
}

func TestRunLicensesRejectsArguments(t *testing.T) {
	if err := runLicenses([]string{"extra"}, &strings.Builder{}); err == nil {
		t.Fatal("licenses accepted a positional argument")
	}
}

func TestRunLicensesHelp(t *testing.T) {
	var out strings.Builder
	if err := runLicenses([]string{"-h"}, &out); err != nil {
		t.Fatalf("licenses -h returned %v", err)
	}
	if !strings.Contains(out.String(), "usage: tingly-infer licenses") {
		t.Fatalf("licenses -h printed no usage:\n%s", out.String())
	}
}
