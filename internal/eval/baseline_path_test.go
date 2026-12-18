package eval

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
)

func TestBaselineFileName(t *testing.T) {
	cases := []struct {
		suite, model string
		fp           Fingerprint
		want         string
	}{
		{"text", "qwen2.5-0.5b", Fingerprint{Engine: "goinfer-cpu", EngineVersion: "v0.27.0"}, "text.qwen2.5-0.5b.goinfer-cpu-v0.27.0.json"},
		{"text", "qwen2.5-0.5b", Fingerprint{Engine: "llama", EngineVersion: "b13368"}, "text.qwen2.5-0.5b.llama-b13368.json"},
		{"image", "sd-turbo", Fingerprint{Engine: "sdcpp", EngineVersion: "master-1247-bb5af6a"}, "image.sd-turbo.sdcpp-master-1247-bb5af6a.json"},
		{"smoke", "served model", Fingerprint{Engine: "http"}, "smoke.served_model.http-unknown.json"},
		{"s", "m", Fingerprint{Engine: "llama", EngineVersion: "v1.2.0-dev/next"}, "s.m.llama-v1.2.0-dev_next.json"},
	}
	for _, tc := range cases {
		if got := BaselineFileName(tc.suite, tc.model, tc.fp); got != tc.want {
			t.Errorf("BaselineFileName(%q, %q, %+v) = %q, want %q", tc.suite, tc.model, tc.fp, got, tc.want)
		}
	}
}

func TestSDCPPEngineVersion(t *testing.T) {
	cases := map[string]string{
		"unknown bb5af6a":             "master-1247-bb5af6a",
		"master-1247-bb5af6a bb5af6a": "master-1247-bb5af6a",
		"1.0 abc123":                  "1.0-abc123",
		"1.0":                         "1.0",
		"unknown deadbee":             "deadbee",
		"unknown":                     "",
		"":                            "",
	}
	for raw, want := range cases {
		if got := sdcppEngineVersion(raw); got != want {
			t.Errorf("sdcppEngineVersion(%q) = %q, want %q", raw, got, want)
		}
	}
}

func writeTestBaseline(t *testing.T, dir, suite, model, engine, version, date string) string {
	t.Helper()
	fp := Fingerprint{Engine: engine, EngineVersion: version, Date: date}
	path := filepath.Join(dir, BaselineFileName(suite, model, fp))
	if err := SaveBaseline(path, Baseline{Schema: BaselineSchema, Suite: suite, Model: model, Date: date, Fingerprint: fp}); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestResolveBaseline(t *testing.T) {
	model := "qwen2.5-0.5b"
	cur := Fingerprint{Engine: "llama", EngineVersion: "b13368"}

	t.Run("exact version", func(t *testing.T) {
		dir := t.TempDir()
		want := writeTestBaseline(t, dir, "text", model, "llama", "b13368", "2026-01-01T00:00:00Z")
		writeTestBaseline(t, dir, "text", model, "llama", "b13171", "2026-12-31T00:00:00Z")
		res, err := ResolveBaseline(dir, "text", model, cur)
		if err != nil {
			t.Fatal(err)
		}
		if res.Path != want || !res.Exact || res.EngineKey != "llama-b13368" {
			t.Fatalf("resolution = %+v, want exact %s", res, want)
		}
	})

	t.Run("same engine older version preferred over newer other engine", func(t *testing.T) {
		dir := t.TempDir()
		older := writeTestBaseline(t, dir, "text", model, "llama", "b13171", "2026-01-01T00:00:00Z")
		writeTestBaseline(t, dir, "text", model, "goinfer-cpu", "v0.27.0", "2026-12-31T00:00:00Z")
		res, err := ResolveBaseline(dir, "text", model, cur)
		if err != nil {
			t.Fatal(err)
		}
		if res.Path != older || res.Exact || res.EngineKey != "llama-b13171" {
			t.Fatalf("resolution = %+v, want fallback %s", res, older)
		}
	})

	t.Run("newest same engine version", func(t *testing.T) {
		dir := t.TempDir()
		writeTestBaseline(t, dir, "text", model, "llama", "b13171", "2026-01-01T00:00:00Z")
		newest := writeTestBaseline(t, dir, "text", model, "llama", "b13368-rc1", "2026-06-01T00:00:00Z")
		res, err := ResolveBaseline(dir, "text", model, cur)
		if err != nil {
			t.Fatal(err)
		}
		if res.Path != newest || res.Exact || res.EngineKey != "llama-b13368-rc1" {
			t.Fatalf("resolution = %+v, want %s", res, newest)
		}
	})

	t.Run("any engine newest when no same engine", func(t *testing.T) {
		dir := t.TempDir()
		writeTestBaseline(t, dir, "text", model, "goinfer-cpu", "v0.26.0", "2026-01-01T00:00:00Z")
		newer := writeTestBaseline(t, dir, "text", model, "goinfer-cpu", "v0.27.0", "2026-06-01T00:00:00Z")
		res, err := ResolveBaseline(dir, "text", model, cur)
		if err != nil {
			t.Fatal(err)
		}
		if res.Path != newer || res.Exact || res.EngineKey != "goinfer-cpu-v0.27.0" {
			t.Fatalf("resolution = %+v, want %s", res, newer)
		}
	})

	t.Run("legacy unversioned fallback", func(t *testing.T) {
		dir := t.TempDir()
		legacy := filepath.Join(dir, "text."+model+".json")
		if err := SaveBaseline(legacy, Baseline{Schema: BaselineSchema, Suite: "text", Model: model}); err != nil {
			t.Fatal(err)
		}
		res, err := ResolveBaseline(dir, "text", model, cur)
		if err != nil {
			t.Fatal(err)
		}
		if res.Path != legacy || !res.Legacy || res.Exact {
			t.Fatalf("resolution = %+v, want legacy %s", res, legacy)
		}
	})

	t.Run("different model with matching prefix is ignored", func(t *testing.T) {
		dir := t.TempDir()
		writeTestBaseline(t, dir, "text", model+".instruct", "llama", "b13171", "2026-12-31T00:00:00Z")
		truth := writeTestBaseline(t, dir, "text", model, "llama", "b13000", "2026-01-01T00:00:00Z")
		res, err := ResolveBaseline(dir, "text", model, cur)
		if err != nil {
			t.Fatal(err)
		}
		if res.Path != truth || res.EngineKey != "llama-b13000" {
			t.Fatalf("resolution = %+v, want %s", res, truth)
		}
	})

	t.Run("malformed candidate is skipped", func(t *testing.T) {
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, "text."+model+".broken.json"), []byte("{"), 0o644); err != nil {
			t.Fatal(err)
		}
		good := writeTestBaseline(t, dir, "text", model, "llama", "b13171", "2026-01-01T00:00:00Z")
		res, err := ResolveBaseline(dir, "text", model, cur)
		if err != nil {
			t.Fatal(err)
		}
		if res.Path != good {
			t.Fatalf("resolution = %+v, want %s", res, good)
		}
	})

	t.Run("same date uses natural version order", func(t *testing.T) {
		dir := t.TempDir()
		writeTestBaseline(t, dir, "text", model, "goinfer-cpu", "v0.9.0", "2026-01-01T00:00:00Z")
		newer := writeTestBaseline(t, dir, "text", model, "goinfer-cpu", "v0.10.0", "2026-01-01T00:00:00Z")
		res, err := ResolveBaseline(dir, "text", model, Fingerprint{Engine: "goinfer-cpu", EngineVersion: "v0.11.0"})
		if err != nil {
			t.Fatal(err)
		}
		if res.Path != newer || res.EngineKey != "goinfer-cpu-v0.10.0" {
			t.Fatalf("resolution = %+v, want %s", res, newer)
		}
	})

	t.Run("missing", func(t *testing.T) {
		dir := t.TempDir()
		_, err := ResolveBaseline(dir, "text", model, cur)
		if !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("err = %v, want not exist", err)
		}
	})
}
