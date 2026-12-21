package asrbench

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func repoRoot(t *testing.T) string {
	t.Helper()
	root, err := RepoRoot()
	if err != nil {
		t.Fatal(err)
	}
	return root
}

func TestDefaultFixtures(t *testing.T) {
	root := repoRoot(t)
	want := map[string]struct {
		seconds  float64
		language string
	}{
		"pangram":       {seconds: 2.965, language: "en"},
		"newspaper-10s": {seconds: 10.0, language: "en"},
	}
	if len(DefaultFixtures) != len(want) {
		t.Fatalf("DefaultFixtures = %d, want %d", len(DefaultFixtures), len(want))
	}
	for _, f := range DefaultFixtures {
		expect, ok := want[f.Name]
		if !ok {
			t.Fatalf("unexpected fixture %q", f.Name)
		}
		if len(f.SHA256) != 64 || !isHex(f.SHA256) {
			t.Errorf("%s: sha256 = %q, want 64 hex characters", f.Name, f.SHA256)
		}
		if f.ExpectedLanguage != expect.language {
			t.Errorf("%s: expected language = %q, want %q", f.Name, f.ExpectedLanguage, expect.language)
		}
		if f.Name == "pangram" && f.ExpectedText == "" {
			t.Errorf("pangram: expected text is empty")
		}
		if _, err := os.Stat(filepath.Join(root, filepath.FromSlash(f.Path))); err != nil {
			t.Errorf("%s: %v", f.Path, err)
		}
		samples, seconds, err := Decode(root, f)
		if err != nil {
			t.Fatalf("%s: %v", f.Name, err)
		}
		if len(samples) == 0 {
			t.Errorf("%s: decoded no samples", f.Name)
		}
		if diff := seconds - expect.seconds; diff > 0.01 || diff < -0.01 {
			t.Errorf("%s: audio seconds = %.3f, want %.3f", f.Name, seconds, expect.seconds)
		}
	}
}

func TestDefaultFixturesArePinned(t *testing.T) {
	root := repoRoot(t)
	for _, f := range DefaultFixtures {
		f.SHA256 = strings.Repeat("0", 64)
		if _, _, err := Decode(root, f); err == nil || !strings.Contains(err.Error(), "does not match the pinned") {
			t.Errorf("%s: Decode with a wrong pin = %v, want a sha mismatch", f.Name, err)
		}
	}
}

func TestSelectFixtures(t *testing.T) {
	all, err := SelectFixtures("")
	if err != nil || len(all) != len(DefaultFixtures) {
		t.Fatalf("SelectFixtures(\"\") = %d, %v", len(all), err)
	}
	one, err := SelectFixtures("pangram")
	if err != nil || len(one) != 1 || one[0].Name != "pangram" {
		t.Fatalf("SelectFixtures(pangram) = %+v, %v", one, err)
	}
	dup, err := SelectFixtures("pangram,pangram")
	if err != nil || len(dup) != 1 {
		t.Fatalf("SelectFixtures duplicate = %+v, %v", dup, err)
	}
	if _, err := SelectFixtures("missing"); err == nil || !strings.Contains(err.Error(), "unknown fixture") {
		t.Fatalf("SelectFixtures(missing) = %v, want an unknown-fixture error", err)
	}
}

func TestWordsAndNormalize(t *testing.T) {
	got := Words(" The quick, brown fox! ")
	want := []string{"the", "quick", "brown", "fox"}
	if strings.Join(got, " ") != strings.Join(want, " ") {
		t.Fatalf("Words = %v, want %v", got, want)
	}
	if got := NormalizeText("The  quick\tbrown-fox."); got != "the quick brown fox" {
		t.Fatalf("NormalizeText = %q", got)
	}
}

func TestCheckQuality(t *testing.T) {
	pangram := DefaultFixtures[0]
	q := CheckQuality(pangram, " The quick brown fox jumps over the lazy dog! ", "en")
	if !q.Passed || !q.TextMatch || !q.LanguageMatch || len(q.MissingWords) != 0 {
		t.Fatalf("exact pangram = %+v, want pass", q)
	}
	q = CheckQuality(pangram, "The quick brown fox jumps over the dog.", "en")
	if q.Passed || q.TextMatch {
		t.Fatalf("missing word accepted: %+v", q)
	}
	if strings.Join(q.MissingWords, ",") != "lazy" {
		t.Fatalf("missing words = %v, want lazy", q.MissingWords)
	}
	q = CheckQuality(pangram, "The quick brown fox jumps over the lazy dog.", "zh")
	if q.Passed || q.LanguageMatch {
		t.Fatalf("wrong language accepted: %+v", q)
	}
	// A fixture without a text expectation checks only the language.
	newspaper := DefaultFixtures[1]
	q = CheckQuality(newspaper, "anything at all", "en")
	if !q.Passed || !q.TextMatch || !q.LanguageMatch {
		t.Fatalf("language-only fixture = %+v, want pass", q)
	}
}
