package main

import (
	"math"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestRatio(t *testing.T) {
	if got := ratio(4.88, 17.3); math.Abs(got-0.282) > 0.001 {
		t.Fatalf("ratio = %v, want about 0.282", got)
	}
	if got := ratio(1, 0); !math.IsInf(got, 1) {
		t.Fatalf("ratio with zero wall = %v, want +Inf", got)
	}
}

func TestHostTarget(t *testing.T) {
	got, err := hostTarget()
	if runtime.GOOS == "darwin" && runtime.GOARCH != "arm64" {
		if err == nil {
			t.Fatalf("hostTarget = %q, want an error on darwin/%s", got, runtime.GOARCH)
		}
		return
	}
	if err != nil {
		t.Fatalf("hostTarget: %v", err)
	}
	if !strings.HasPrefix(got, runtime.GOOS+"-"+runtime.GOARCH+"-") {
		t.Fatalf("hostTarget = %q, want prefix %s-%s-", got, runtime.GOOS, runtime.GOARCH)
	}
	switch runtime.GOOS {
	case "darwin":
		if !strings.HasSuffix(got, "-metal") {
			t.Fatalf("hostTarget = %q, want Metal profile", got)
		}
	case "windows", "linux":
		if !strings.HasSuffix(got, "-cpu") {
			t.Fatalf("hostTarget = %q, want CPU profile", got)
		}
	default:
		t.Fatalf("hostTarget = %q on unsupported host", got)
	}
}

func TestRepoRoot(t *testing.T) {
	root, err := repoRoot()
	if err != nil {
		t.Fatal(err)
	}
	if filepath.Base(root) == "" {
		t.Fatalf("empty repo root")
	}
	if _, err := filepath.Abs(filepath.Join(root, "go.mod")); err != nil {
		t.Fatal(err)
	}
}
