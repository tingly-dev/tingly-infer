package bundle

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// TestScanArchiveRejectsPayloadExpansion keeps a small gzip archive from
// expanding to an unbounded payload before manifest validation runs.
func TestScanArchiveRejectsPayloadExpansion(t *testing.T) {
	path := filepath.Join(t.TempDir(), "bomb.tar.gz")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	gz := gzip.NewWriter(f)
	tw := tar.NewWriter(gz)
	const size = maxPayloadFloor + 8<<20
	if err := tw.WriteHeader(&tar.Header{Name: "payload/big.bin", Mode: 0o644, Size: size, Typeflag: tar.TypeReg, ModTime: time.Unix(0, 0)}); err != nil {
		t.Fatal(err)
	}
	zeros := make([]byte, 1<<20)
	for written := 0; written < size; {
		n := min(len(zeros), size-written)
		if _, err := tw.Write(zeros[:n]); err != nil {
			t.Fatal(err)
		}
		written += n
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := gz.Close(); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := scanArchive(path); err == nil || !strings.Contains(err.Error(), "payload exceeds") {
		t.Fatalf("expanding archive: %v", err)
	}
}

// TestBundleManifestRejectsUnsafeModesAndAcceptsWhisperPack checks the new
// manifest rules: world-writable files are refused and the whisper runtime
// pack kind is recognized by validation and sealing.
func TestBundleManifestRejectsUnsafeModesAndAcceptsWhisperPack(t *testing.T) {
	plan, _ := samplePlan(t)
	var buf bytes.Buffer
	m, err := Export(&buf, plan)
	if err != nil {
		t.Fatal(err)
	}
	bad := *m
	bad.Entries = append([]Entry(nil), m.Entries...)
	for i := range bad.Entries {
		if bad.Entries[i].Type == TypeFile && bad.Entries[i].Role == "config" {
			bad.Entries[i].Mode = 0o666
			break
		}
	}
	if err := Validate(&bad); err == nil || !strings.Contains(err.Error(), "world-writable") {
		t.Fatalf("world-writable entry: %v", err)
	}
	withPack := *m
	withPack.Packs = append(append([]Pack(nil), m.Packs...), Pack{Kind: "whisper", Version: "b5907", Target: hostTarget(), Dir: "lib/whisper/b5907/" + hostTarget()})
	if err := Validate(&withPack); err != nil {
		t.Fatalf("whisper pack rejected: %v", err)
	}
	badLabel := *m
	badLabel.Entries = append([]Entry(nil), m.Entries...)
	badLabel.Entries[0].Role = "role\x1b]52;c;x\x07"
	if err := Validate(&badLabel); err == nil || !strings.Contains(err.Error(), "control characters") {
		t.Fatalf("control characters in role: %v", err)
	}
	// An MLX pack must stamp the version its metadata says it carries;
	// otherwise a stale runtime would be sealed under the current path.
	badMLX := *m
	badMLX.Packs = append([]Pack(nil), m.Packs...)
	for i := range badMLX.Packs {
		if badMLX.Packs[i].Kind != "mlx" {
			continue
		}
		p := badMLX.Packs[i]
		p.MLX = &MLXMeta{MLX: "0.32.5", MlxCCommit: "abc", MlxCSource: "test", MlxCSHA256: strings.Repeat("a", 64)}
		badMLX.Packs[i] = p
	}
	if err := Validate(&badMLX); err == nil || !strings.Contains(err.Error(), "0.32.5") {
		t.Fatalf("MLX metadata version mismatch: %v", err)
	}
}
