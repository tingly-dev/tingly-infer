package ggml

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeBuild(t *testing.T, content string) string {
	t.Helper()
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, FileName()), []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
	return dir
}

func ok() error { return nil }

func TestGuardRejectsDifferentBuilds(t *testing.T) {
	Reset()
	defer Reset()
	llama := writeBuild(t, "llama ggml")
	sd := writeBuild(t, "sdcpp ggml")
	if err := Guard("llama", llama, ok); err != nil {
		t.Fatal(err)
	}
	err := Guard("sdcpp", sd, ok)
	if err == nil || !strings.Contains(err.Error(), "isolation: worker") || !strings.Contains(err.Error(), "different ggml builds") {
		t.Fatalf("conflict accepted: %v", err)
	}
}

// Two directories extracted from the same release share one build and may be
// mapped together.
func TestGuardAllowsSameBuild(t *testing.T) {
	Reset()
	defer Reset()
	a, b := writeBuild(t, "same ggml"), writeBuild(t, "same ggml")
	if err := Guard("llama", a, ok); err != nil {
		t.Fatal(err)
	}
	if err := Guard("sdcpp", b, ok); err != nil {
		t.Fatal(err)
	}
	if err := Guard("sdcpp", b, ok); err != nil {
		t.Fatalf("repeat load: %v", err)
	}
}

// A directory without a separate core library cannot prove compatibility, so
// it conflicts with any other mapped engine.
func TestGuardRejectsUnverifiable(t *testing.T) {
	Reset()
	defer Reset()
	if err := Guard("llama", t.TempDir(), ok); err != nil {
		t.Fatal(err)
	}
	if err := Guard("sdcpp", writeBuild(t, "sdcpp ggml"), ok); err == nil {
		t.Fatal("unverifiable build accepted")
	}
}

// A failed load is not recorded, so a later engine is not refused because of
// it.
func TestGuardFailedLoadNotRecorded(t *testing.T) {
	Reset()
	defer Reset()
	boom := errors.New("boom")
	if err := Guard("llama", writeBuild(t, "llama ggml"), func() error { return boom }); !errors.Is(err, boom) {
		t.Fatal(err)
	}
	if err := Guard("sdcpp", writeBuild(t, "sdcpp ggml"), ok); err != nil {
		t.Fatal(err)
	}
}

func TestProbeMissing(t *testing.T) {
	if file, digest := Probe(t.TempDir()); file != "" || digest != "" {
		t.Fatalf("probe found a missing library: %q %q", file, digest)
	}
}
