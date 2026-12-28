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
		writeTestBaseline(t, dir, "text", model, "sdcpp", "master-1", "2026-12-31T00:00:00Z")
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
		writeTestBaseline(t, dir, "text", model, "sdcpp", "master-1", "2026-01-01T00:00:00Z")
		newer := writeTestBaseline(t, dir, "text", model, "sdcpp", "master-2", "2026-06-01T00:00:00Z")
		res, err := ResolveBaseline(dir, "text", model, cur)
		if err != nil {
			t.Fatal(err)
		}
		if res.Path != newer || res.Exact || res.EngineKey != "sdcpp-master-2" {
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
		writeTestBaseline(t, dir, "text", model, "llama", "b9", "2026-01-01T00:00:00Z")
		newer := writeTestBaseline(t, dir, "text", model, "llama", "b10", "2026-01-01T00:00:00Z")
		res, err := ResolveBaseline(dir, "text", model, Fingerprint{Engine: "llama", EngineVersion: "b11"})
		if err != nil {
			t.Fatal(err)
		}
		if res.Path != newer || res.EngineKey != "llama-b10" {
			t.Fatalf("resolution = %+v, want %s", res, newer)
		}
	})

	t.Run("directory with glob metacharacters", func(t *testing.T) {
		dir := filepath.Join(t.TempDir(), "baselines[1]")
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		older := writeTestBaseline(t, dir, "text", model, "llama", "b13171", "2026-01-01T00:00:00Z")
		res, err := ResolveBaseline(dir, "text", model, cur)
		if err != nil {
			t.Fatal(err)
		}
		if res.Path != older || res.Exact || res.EngineKey != "llama-b13171" {
			t.Fatalf("resolution = %+v, want fallback %s", res, older)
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

func hostFingerprint(version, osArch, profile, date string) Fingerprint {
	fp := Fingerprint{Engine: "llama", EngineVersion: version, OS: osArch, Date: date, Config: map[string]any{"mode": "in-process"}}
	if profile != "" {
		fp.Config["profile"] = profile
	}
	return fp
}

func writeHostBaseline(t *testing.T, dir, name string, fp Fingerprint) string {
	t.Helper()
	path := filepath.Join(dir, name)
	if err := SaveBaseline(path, Baseline{Schema: BaselineSchema, Suite: "thinking", Model: "qwen3-0.6b", Date: fp.Date, Fingerprint: fp}); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestBaselineHost(t *testing.T) {
	for _, tc := range []struct {
		fp   Fingerprint
		want string
	}{
		{hostFingerprint("b1", "linux/amd64", "", ""), "linux-amd64-cpu"},
		{hostFingerprint("b1", "darwin/arm64", "metal", ""), "darwin-arm64-metal"},
		{hostFingerprint("b1", "", "metal", ""), ""},
	} {
		if got := BaselineHost(tc.fp); got != tc.want {
			t.Errorf("BaselineHost(%+v) = %q, want %q", tc.fp, got, tc.want)
		}
	}
	linux := hostFingerprint("b1", "linux/amd64", "", "")
	if CrossHost(linux, linux) || CrossHost(hostFingerprint("b1", "", "", ""), hostFingerprint("b1", "darwin/arm64", "metal", "")) {
		t.Fatal("same or unknown host reported as cross-host")
	}
	if !CrossHost(linux, hostFingerprint("b1", "darwin/arm64", "metal", "")) || !CrossHost(linux, hostFingerprint("b1", "linux/amd64", "cuda", "")) {
		t.Fatal("different OS or profile not reported as cross-host")
	}
}

func TestResolveBaselinePrefersSameHost(t *testing.T) {
	const suite, model = "thinking", "qwen3-0.6b"
	mac := hostFingerprint("b13368", "darwin/arm64", "metal", "2026-12-28T00:00:00Z")
	linux := hostFingerprint("b13368", "linux/amd64", "", "2026-12-27T00:00:00Z")

	t.Run("host-qualified file wins over the canonical cross-host file", func(t *testing.T) {
		dir := t.TempDir()
		writeHostBaseline(t, dir, BaselineFileName(suite, model, linux), linux)
		want := writeHostBaseline(t, dir, HostBaselineFileName(suite, model, mac), mac)
		res, err := ResolveBaseline(dir, suite, model, mac)
		if err != nil {
			t.Fatal(err)
		}
		if res.Path != want || !res.Exact {
			t.Fatalf("resolution = %+v, want %s", res, want)
		}
		// The Linux host still resolves its own canonical file.
		res, err = ResolveBaseline(dir, suite, model, linux)
		if err != nil {
			t.Fatal(err)
		}
		if res.Path != filepath.Join(dir, BaselineFileName(suite, model, linux)) {
			t.Fatalf("linux resolution = %+v", res)
		}
	})

	t.Run("same host older version beats other host same version", func(t *testing.T) {
		dir := t.TempDir()
		writeHostBaseline(t, dir, BaselineFileName(suite, model, linux), linux)
		old := hostFingerprint("b13171", "darwin/arm64", "metal", "2026-01-01T00:00:00Z")
		want := writeHostBaseline(t, dir, HostBaselineFileName(suite, model, old), old)
		res, err := ResolveBaseline(dir, suite, model, mac)
		if err != nil {
			t.Fatal(err)
		}
		if res.Path != want || res.Exact {
			t.Fatalf("resolution = %+v, want %s", res, want)
		}
	})

	t.Run("cross-host fallback is still exact by version", func(t *testing.T) {
		dir := t.TempDir()
		want := writeHostBaseline(t, dir, BaselineFileName(suite, model, linux), linux)
		res, err := ResolveBaseline(dir, suite, model, mac)
		if err != nil {
			t.Fatal(err)
		}
		if res.Path != want || !res.Exact {
			t.Fatalf("resolution = %+v, want %s", res, want)
		}
	})
}

func TestBaselineRecordName(t *testing.T) {
	const suite, model = "thinking", "qwen3-0.6b"
	mac := hostFingerprint("b13368", "darwin/arm64", "metal", "2026-12-28T00:00:00Z")
	linux := hostFingerprint("b13368", "linux/amd64", "", "2026-12-27T00:00:00Z")
	dir := t.TempDir()
	if got := BaselineRecordName(dir, suite, model, mac); got != BaselineFileName(suite, model, mac) {
		t.Fatalf("empty dir record name = %q", got)
	}
	writeHostBaseline(t, dir, BaselineFileName(suite, model, linux), linux)
	if got := BaselineRecordName(dir, suite, model, linux); got != BaselineFileName(suite, model, linux) {
		t.Fatalf("same host record name = %q", got)
	}
	want := "thinking.qwen3-0.6b.llama-b13368.darwin-arm64-metal.json"
	if got := BaselineRecordName(dir, suite, model, mac); got != want {
		t.Fatalf("cross-host record name = %q, want %q", got, want)
	}
}
