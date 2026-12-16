package main

import (
	"strings"
	"testing"
)

func TestVersionString(t *testing.T) {
	old := version
	version = "v1.2.3"
	defer func() { version = old }()
	line := versionString()
	for _, want := range []string{"tingly-infer", "v1.2.3", "commit", "built"} {
		if !strings.Contains(line, want) {
			t.Fatalf("versionString() = %q, missing %q", line, want)
		}
	}
}
