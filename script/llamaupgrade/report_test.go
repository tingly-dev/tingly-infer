package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestReportWritesMarkdownAndJSON(t *testing.T) {
	r := &report{
		Version: "b2", Pin: "b1", Target: "linux-amd64-cpu",
		Generated: "2026-01-01T00:00:00Z", Source: "test", Verdict: "NO-GO",
		Reasons: []string{"required symbol removed"},
		Symbols: []symbolDiff{{Library: "llama", Present: 1, Removed: []string{"llama_x"}, AddedAll: 2, Optional: []string{"llama_y"}}},
		Headers: &headerSection{Compared: 1, Changed: []declChange{{Symbol: "llama_x", Pin: "void llama_x(int)", Next: "void llama_x(long)"}}},
		Layout:  &layoutSection{Checked: 2, Changed: []layoutChange{{Key: "sizeof:llama_batch", Pin: "32", Next: "40"}}},
		Behavior: &behaviorSection{Checks: map[string]behaviorCheck{
			"chat":  {Status: "PASS", Detail: "identical"},
			"audio": {Status: "PASS", Detail: "transcript matched"},
		}},
		Integration: &integrationSection{Steps: []integrationStep{{Command: "task e2e", Status: "SKIP"}}},
		FollowUps:   []string{"fix it"},
	}
	dir := t.TempDir()
	md, js, err := r.write(dir)
	if err != nil {
		t.Fatal(err)
	}
	body, err := os.ReadFile(md)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"Verdict: NO-GO", "llama_x", "sizeof:llama_batch", "audio: PASS", "task e2e", "fix it"} {
		if !strings.Contains(string(body), want) {
			t.Fatalf("markdown lacks %q:\n%s", want, body)
		}
	}
	if _, err := os.Stat(js); err != nil {
		t.Fatal(err)
	}
	if filepath.Base(md) != "report.md" || filepath.Base(js) != "report.json" {
		t.Fatal("unexpected report names")
	}
}

func TestReportRendersHeaderProblemsEvenWithNote(t *testing.T) {
	r := &report{
		Version: "b2", Verdict: "GO-WITH-CAVEATS",
		Headers: &headerSection{Note: "headers unavailable", Problems: []string{"ggml.h: 404"}},
	}
	body := r.markdown()
	if !strings.Contains(body, "headers unavailable") || !strings.Contains(body, "ggml.h: 404") {
		t.Fatalf("markdown omitted a header problem:\n%s", body)
	}
}
