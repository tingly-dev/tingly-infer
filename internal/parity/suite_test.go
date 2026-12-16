package parity

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/llamapack"
)

// TestBaselineSuiteParses guards the shipped case matrix. It does not resolve
// model paths, so it runs without local weights or a llama.cpp library.
func TestBaselineSuiteParses(t *testing.T) {
	path := filepath.Join("..", "..", "benchmark", "parity.yaml")
	suite, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if suite.Engines.A != BaselineName || suite.Engines.B == "" || suite.Engines.B == BaselineName {
		t.Fatalf("baseline suite must compare a live engine against %q, got %+v", BaselineName, suite.Engines)
	}
	kinds := map[string]bool{}
	for _, c := range suite.Cases {
		kinds[c.Kind] = true
	}
	for _, want := range []string{"chat", "completion", "prefix", "embed", "media"} {
		if !kinds[want] {
			t.Errorf("baseline suite has no %s case", want)
		}
	}
	for _, want := range []string{"qwen25", "qwen3", "bge", "smolvlm", "lfm2-audio"} {
		if _, ok := suite.Models[want]; !ok {
			t.Errorf("baseline suite has no model %q", want)
		}
	}
	var prefix, media, adapter, kv bool
	for _, c := range suite.Cases {
		prefix = prefix || c.Kind == "prefix"
		media = media || c.Kind == "media"
		adapter = adapter || len(c.Adapters) > 0
		kv = kv || c.KVType == "q8_0"
	}
	if !(prefix && media && adapter && kv) {
		t.Fatalf("baseline coverage: prefix=%v media=%v adapter=%v kv=%v", prefix, media, adapter, kv)
	}
	if _, err := os.Stat(filepath.Join(suite.Dir, "media", "parity.png")); err != nil {
		t.Fatalf("vision case image missing: %v", err)
	}
	audio, err := os.Stat(filepath.Join(suite.Dir, "media", "audio-quick-brown-fox.wav"))
	if err != nil {
		t.Fatalf("audio case fixture missing: %v", err)
	}
	if audio.Size() > 100<<10 {
		t.Fatalf("audio fixture is %d bytes; it must stay small enough to commit", audio.Size())
	}
}

// TestParitySuiteAndBaseline keeps the shipped gate honest: the suite selects
// the recorded baseline, every case with pinned assets is required, and the
// committed baseline file covers exactly those cases.
func TestParitySuiteAndBaseline(t *testing.T) {
	suite, err := Load(filepath.Join("..", "..", "benchmark", "parity.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	if suite.Engines.A != BaselineName || suite.Engines.B != "llamart" {
		t.Fatalf("engines = %+v, want baseline vs llamart", suite.Engines)
	}
	if suite.Tolerance.LogitAbs > 1e-6 || suite.Tolerance.EmbeddingAbs > 1e-6 {
		t.Fatalf("gate tolerance is looser than 1e-6: %+v", suite.Tolerance)
	}
	required := make(map[string]bool, len(suite.Required))
	for _, name := range suite.Required {
		required[name] = true
	}
	for _, c := range suite.Cases {
		if !required[c.Name] {
			t.Errorf("case %s is not required", c.Name)
		}
	}
	base, err := readBaseline(filepath.Join("..", "..", "benchmark", "baseline", "parity.json"))
	if err != nil {
		t.Fatalf("committed baseline: %v", err)
	}
	if base.Pin != llamapack.Version {
		t.Fatalf("baseline pin %s does not match the pinned %s; re-record it", base.Pin, llamapack.Version)
	}
	for name := range required {
		if _, ok := base.Cases[name]; !ok {
			t.Errorf("required case %s has no baseline record", name)
		}
	}
}

// TestResolveFallbackAndCache covers the two path forms the audio case relies
// on: ${VAR:-fallback} and an hf:// reference read from a local hub cache.
func TestResolveFallbackAndCache(t *testing.T) {
	cache := t.TempDir()
	t.Setenv("HF_HUB_CACHE", cache)
	t.Setenv("HF_HOME", "")
	t.Setenv("XDG_CACHE_HOME", t.TempDir())
	t.Setenv("HOME", t.TempDir())

	payload := []byte("audio-bytes")
	sum := sha256.Sum256(payload)
	digest := hex.EncodeToString(sum[:])
	snapshot := filepath.Join(cache, "models--org--name", "snapshots", "0123456789abcdef0123456789abcdef01234567")
	if err := os.MkdirAll(snapshot, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(snapshot, "audio.wav"), payload, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(cache, "models--org--name", "refs"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(cache, "models--org--name", "refs", "main"), []byte("0123456789abcdef0123456789abcdef01234567\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	dir := t.TempDir()
	s := &Suite{Dir: dir}

	// The variable is unset, so the fallback resolves from the cache.
	t.Setenv("PARITY_TEST_FALLBACK", "")
	got, reason := s.resolve("${PARITY_TEST_FALLBACK:-hf://org/name/audio.wav?sha256=" + digest + "}")
	if reason != "" || got != filepath.Join(snapshot, "audio.wav") {
		t.Fatalf("cache fallback = %q, %q", got, reason)
	}

	// An exported variable still overrides the fallback.
	own := filepath.Join(dir, "own.wav")
	if err := os.WriteFile(own, payload, 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PARITY_TEST_FALLBACK", own)
	if got, reason := s.resolve("${PARITY_TEST_FALLBACK:-hf://org/name/audio.wav}"); reason != "" || got != own {
		t.Fatalf("override = %q, %q", got, reason)
	}

	// A relative fallback resolves against the suite directory.
	media := filepath.Join(dir, "media")
	if err := os.MkdirAll(media, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(media, "tone.wav"), payload, 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PARITY_TEST_FALLBACK", "")
	if got, reason := s.resolve("${PARITY_TEST_FALLBACK:-media/tone.wav}"); reason != "" || got != filepath.Join(media, "tone.wav") {
		t.Fatalf("relative fallback = %q, %q", got, reason)
	}

	// A pin must match the cached bytes.
	if _, reason := s.resolve("hf://org/name/audio.wav?sha256=" + digest); reason != "" {
		t.Fatalf("pinned cache hit = %q", reason)
	}
	if _, reason := s.resolve("hf://org/name/audio.wav?sha256=" + strings.Repeat("g", 64)); reason == "" || !strings.Contains(reason, "unsupported") {
		t.Fatalf("non-hex pin reason = %q", reason)
	}
	if _, reason := s.resolve("hf://org/name/audio.wav?sha256=" + strings.Repeat("0", 64)); reason == "" || !strings.Contains(reason, "sha256 mismatch") {
		t.Fatalf("digest mismatch reason = %q", reason)
	}

	// A file that is not cached must skip, not download.
	if _, reason := s.resolve("hf://org/name/missing.wav"); reason == "" || !strings.Contains(reason, "not in the local Hugging Face cache") {
		t.Fatalf("missing cache file reason = %q", reason)
	}
	if _, reason := s.resolve("hf://org/name/audio.wav?rev=main"); reason == "" || !strings.Contains(reason, "unsupported") {
		t.Fatalf("unknown query reason = %q", reason)
	}
	if _, reason := s.resolve("hf://org/name"); reason == "" || !strings.Contains(reason, "must be") {
		t.Fatalf("short reference reason = %q", reason)
	}
}

// TestResolvePinnedSnapshotSearch keeps a pinned reference usable after the
// upstream repository re-uploads a file: refs/main may point at the new bytes
// while the pinned blob survives in an older snapshot.
func TestResolvePinnedSnapshotSearch(t *testing.T) {
	cache := t.TempDir()
	t.Setenv("HF_HUB_CACHE", cache)
	t.Setenv("HF_HOME", "")
	t.Setenv("XDG_CACHE_HOME", t.TempDir())
	t.Setenv("HOME", t.TempDir())

	pinned := []byte("the pinned bytes")
	sum := sha256.Sum256(pinned)
	digest := hex.EncodeToString(sum[:])
	base := filepath.Join(cache, "models--org--name")
	old := filepath.Join(base, "snapshots", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
	newer := filepath.Join(base, "snapshots", "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb")
	for _, dir := range []string{old, newer, filepath.Join(base, "refs")} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(old, "audio.wav"), pinned, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(newer, "audio.wav"), []byte("a newer upload"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(base, "refs", "main"), []byte("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	s := &Suite{}
	want := filepath.Join(old, "audio.wav")
	for _, ref := range []string{
		"hf://org/name/audio.wav?sha256=" + digest,
		"hf://org/name/audio.wav?sha256=" + strings.ToUpper(digest),
	} {
		if got, reason := s.resolve(ref); reason != "" || got != want {
			t.Fatalf("pinned lookup %s = %q, %q", ref, got, reason)
		}
	}

	// A path escaping the snapshot is a malformed reference, not a cache miss.
	if _, reason := s.resolve("hf://org/name/../escape.wav"); reason == "" || !strings.Contains(reason, "invalid file") {
		t.Fatalf("escaping file reason = %q", reason)
	}
}
