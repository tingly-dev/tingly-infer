package model

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestResolveProjectorRejectsInvalid(t *testing.T) {
	dir := t.TempDir()
	bad := filepath.Join(dir, "bad.gguf")
	if err := os.WriteFile(bad, []byte("not a GGUF projector"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := ResolveProjector(bad); err == nil || !strings.Contains(err.Error(), "invalid projector GGUF") {
		t.Fatalf("got %v", err)
	}
	// WithProjector names the file when resolution fails.
	if _, err := WithProjector(Spec{}, bad, false); err == nil || !strings.Contains(err.Error(), bad) {
		t.Fatalf("got %v", err)
	}
	if _, err := ResolveProjector(filepath.Join(dir, "missing.gguf")); err == nil {
		t.Fatal("missing file accepted")
	}
	if err := os.WriteFile(filepath.Join(dir, "empty.gguf"), nil, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := ResolveProjector(filepath.Join(dir, "empty.gguf")); err == nil || !strings.Contains(err.Error(), "nonempty") {
		t.Fatalf("got %v", err)
	}
}

// projectorFixture builds a v3 metadata-only mmproj header. The marker makes
// two fixtures differ without changing the vision metadata.
func projectorFixture(t testing.TB, marker byte) []byte {
	t.Helper()
	var b bytes.Buffer
	write := func(v any) {
		t.Helper()
		if err := binary.Write(&b, binary.LittleEndian, v); err != nil {
			t.Fatal(err)
		}
	}
	str := func(s string) { write(uint64(len(s))); b.WriteString(s) }
	b.WriteString("GGUF")
	write(uint32(3))
	write(uint64(0))
	write(uint64(3))
	for _, kv := range [][2]string{
		{"general.architecture", "clip"},
		{"general.type", "mmproj"},
		{"clip.projector_type", "mlp"},
	} {
		str(kv[0])
		write(uint32(8))
		str(kv[1])
	}
	b.Write(bytes.Repeat([]byte{marker}, 64))
	return b.Bytes()
}

func writeProjector(t testing.TB, dir, name string, marker byte) (string, string) {
	t.Helper()
	data := projectorFixture(t, marker)
	path := filepath.Join(dir, name)
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	return path, fmt.Sprintf("%x", sha256.Sum256(data))
}

func writeAudioProjector(t testing.TB, dir, name string, marker byte) (string, string) {
	t.Helper()
	data := projectorAudioFixture(t, false, true, marker)
	path := filepath.Join(dir, name)
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	return path, fmt.Sprintf("%x", sha256.Sum256(data))
}

func writeModel(t testing.TB, dir, name string, rows uint32) (string, Spec) {
	t.Helper()
	path := filepath.Join(dir, name)
	if err := os.WriteFile(path, fixture(t, "llama", "smollm", "<|im_start|>", 1, rows), 0o600); err != nil {
		t.Fatal(err)
	}
	spec, err := Resolve(path, false)
	if err != nil {
		t.Fatal(err)
	}
	return path, spec
}

// pinCheckpoints installs entries for the duration of a test. Two entries may
// name the same projector; the catalog does not give it a second identity.
func pinCheckpoints(t *testing.T, entries map[string]Checkpoint) {
	t.Helper()
	saved := make(map[string]Checkpoint, len(entries))
	for sum := range entries {
		saved[sum] = checkpoints[sum]
	}
	for sum, entry := range entries {
		checkpoints[sum] = entry
	}
	t.Cleanup(func() {
		for sum, entry := range saved {
			if entry.ID == "" {
				delete(checkpoints, sum)
				continue
			}
			checkpoints[sum] = entry
		}
	})
}

func TestProjectorPinnedAdmission(t *testing.T) {
	dir := t.TempDir()
	projects := t.TempDir()
	modelA, specA := writeModel(t, dir, "a.gguf", 3)
	modelB, specB := writeModel(t, dir, "b.gguf", 4)
	projA, projSum := writeProjector(t, projects, "proj-a.gguf", 1)
	projB, otherSum := writeProjector(t, projects, "proj-b.gguf", 2)
	pinCheckpoints(t, map[string]Checkpoint{
		specA.SHA256: {ID: "vlm-a", Projector: projSum},
		specB.SHA256: {ID: "vlm-b", Projector: projSum},
	})

	// Both models may share the one projector, and keep separate identities
	// because their weights differ.
	a, err := Resolve(modelA, true)
	if err != nil {
		t.Fatal(err)
	}
	if a, err = WithProjector(a, projA, true); err != nil {
		t.Fatal(err)
	}
	b, err := Resolve(modelB, true)
	if err != nil {
		t.Fatal(err)
	}
	if b, err = WithProjector(b, projA, true); err != nil {
		t.Fatal(err)
	}
	if a.ID != "vlm-a" || b.ID != "vlm-b" || !a.Pinned || !b.Pinned || !a.Vision || !b.Vision {
		t.Fatalf("admission: %+v %+v", a.Info, b.Info)
	}
	if a.Projector.Role != RoleProjector || a.Projector.SHA256 != projSum || a.Projector.Size != int64(len(projectorFixture(t, 1))) {
		t.Fatalf("component: %+v", a.Projector)
	}
	if a.Projector != b.Projector {
		t.Fatalf("shared projector differs: %+v %+v", a.Projector, b.Projector)
	}
	if a.Identity == b.Identity || a.Identity == identityOf(specA.SHA256, Component{}) || a.Identity != identityOf(specA.SHA256, a.Projector) {
		t.Fatalf("identity does not cover the projector: %q %q", a.Identity, b.Identity)
	}

	// A renamed projector with the same content keeps identity.
	renamed := filepath.Join(projects, "renamed.gguf")
	if err := os.Rename(projA, renamed); err != nil {
		t.Fatal(err)
	}
	again, err := WithProjector(a, renamed, true)
	if err != nil || again.Identity != a.Identity || again.ID != a.ID {
		t.Fatalf("rename changed identity: %+v %v", again.Info, err)
	}

	// An unknown projector is refused under strict admission, naming the file.
	if _, err := WithProjector(a, projB, true); err == nil || !strings.Contains(err.Error(), projB) || !strings.Contains(err.Error(), otherSum) {
		t.Fatalf("unknown projector accepted: %v", err)
	}

	// An unpinned deployment trusts both files.
	unpinned, err := Resolve(modelA, false)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := WithProjector(unpinned, projB, false); err != nil {
		t.Fatal(err)
	}
}

// TestProjectorOnlyEntryKeepsRoute proves a catalog entry that pins only a
// projector does not rename the content-derived model ID.
func TestProjectorOnlyEntryKeepsRoute(t *testing.T) {
	dir := t.TempDir()
	projects := t.TempDir()
	model, spec := writeModel(t, dir, "m.gguf", 3)
	proj, projSum := writeProjector(t, projects, "proj.gguf", 1)
	pinCheckpoints(t, map[string]Checkpoint{spec.SHA256: {Projector: projSum}})

	pinned, err := Resolve(model, true)
	if err != nil || pinned.ID != spec.ID || !pinned.Pinned || pinned.Projector.SHA256 != "" {
		t.Fatalf("projector-only entry changed the route: %+v %v", pinned.Info, err)
	}
	declared, err := WithProjector(pinned, proj, true)
	if err != nil || declared.ID != spec.ID || declared.Projector.SHA256 != projSum || !declared.Vision {
		t.Fatalf("projector not declared: %+v %v", declared.Info, err)
	}
}

func TestProjectorPinnedRequiresCatalogEntry(t *testing.T) {
	dir := t.TempDir()
	projects := t.TempDir()
	model, _ := writeModel(t, dir, "m.gguf", 3)
	proj, _ := writeProjector(t, projects, "proj.gguf", 1)

	// Unpinned weights: strict admission refuses the projector and names it.
	unpinned, err := Resolve(model, false)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := WithProjector(unpinned, proj, true); err == nil || !strings.Contains(err.Error(), proj) {
		t.Fatalf("projector for unknown weights accepted: %v", err)
	}

	// A pinned text-only checkpoint has no projector to pair with.
	spec, err := Resolve(model, false)
	if err != nil {
		t.Fatal(err)
	}
	pinCheckpoints(t, map[string]Checkpoint{spec.SHA256: {ID: "text-only"}})
	if _, err := WithProjector(spec, proj, true); err == nil || !strings.Contains(err.Error(), proj) {
		t.Fatalf("projector for a text-only entry accepted: %v", err)
	}
}

// projectorAudioFixture writes a modality-declaring projector header. The
// encoder flags are the ones b13368 writes for audio and vision projectors.
func projectorAudioFixture(t testing.TB, vision, audio bool, marker byte) []byte {
	t.Helper()
	var b bytes.Buffer
	write := func(v any) {
		t.Helper()
		if err := binary.Write(&b, binary.LittleEndian, v); err != nil {
			t.Fatal(err)
		}
	}
	str := func(s string) { write(uint64(len(s))); b.WriteString(s) }
	kv := [][2]string{{"general.architecture", "clip"}, {"general.type", "mmproj"}, {"clip.projector_type", "lfm2a"}}
	b.WriteString("GGUF")
	write(uint32(3))
	write(uint64(0))
	write(uint64(len(kv) + 2))
	for _, pair := range kv {
		str(pair[0])
		write(uint32(8))
		str(pair[1])
	}
	for name, on := range map[string]bool{"clip.has_vision_encoder": vision, "clip.has_audio_encoder": audio} {
		str(name)
		write(uint32(7)) // GGUF bool
		if on {
			b.WriteByte(1)
		} else {
			b.WriteByte(0)
		}
	}
	b.Write(bytes.Repeat([]byte{marker}, 64))
	return b.Bytes()
}

func TestResolveProjectorModalities(t *testing.T) {
	dir := t.TempDir()
	audioPath := filepath.Join(dir, "audio.gguf")
	if err := os.WriteFile(audioPath, projectorAudioFixture(t, false, true, 1), 0o600); err != nil {
		t.Fatal(err)
	}
	info, err := ResolveProjector(audioPath)
	if err != nil || !info.Audio || info.Vision || info.Projector != "lfm2a" {
		t.Fatalf("%+v %v", info, err)
	}
	weights, base := writeModel(t, dir, "m.gguf", 3)
	declared, err := DeclareProjector(base, info, audioPath, false)
	if err != nil || !declared.Audio || declared.Vision || declared.Projector.SHA256 != info.SHA256 ||
		declared.ID != base.ID || declared.Identity == base.Identity {
		t.Fatalf("%+v %v", declared, err)
	}
	if cleared := WithoutProjector(declared); cleared.Audio || cleared.Vision || cleared.Projector.SHA256 != "" {
		t.Fatalf("%+v", cleared)
	}
	if _, err := WithProjector(mustResolve(t, weights), audioPath, false); err != nil {
		t.Fatal(err)
	}

	visionPath := filepath.Join(dir, "vision.gguf")
	if err := os.WriteFile(visionPath, projectorAudioFixture(t, true, false, 2), 0o600); err != nil {
		t.Fatal(err)
	}
	if info, err = ResolveProjector(visionPath); err != nil || !info.Vision || info.Audio {
		t.Fatalf("%+v %v", info, err)
	}
	// A projector carrying both encoders keeps the established projector
	// role, so existing vision identities (and roles) stay stable.
	bothPath := filepath.Join(dir, "both.gguf")
	if err := os.WriteFile(bothPath, projectorAudioFixture(t, true, true, 4), 0o600); err != nil {
		t.Fatal(err)
	}
	if info, err = ResolveProjector(bothPath); err != nil || !info.Vision || !info.Audio {
		t.Fatalf("%+v %v", info, err)
	}
	declared, err = DeclareProjector(base, info, bothPath, false)
	if err != nil || declared.Projector.Role != RoleProjector || !declared.Vision || !declared.Audio {
		t.Fatalf("%+v %v", declared.Info, err)
	}
	nonePath := filepath.Join(dir, "none.gguf")
	if err := os.WriteFile(nonePath, projectorAudioFixture(t, false, false, 3), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := ResolveProjector(nonePath); err == nil || !strings.Contains(err.Error(), "no multimodal encoder") {
		t.Fatalf("fixture without encoders: %v", err)
	}
}

// TestAudioProjectorPinnedAdmission mirrors vision admission for an audio-only
// projector: the catalog pins weights plus the audio mmproj, two models may
// share it without duplicating its component, and strict admission refuses an
// unknown projector while naming the file.
func TestAudioProjectorPinnedAdmission(t *testing.T) {
	dir := t.TempDir()
	projects := t.TempDir()
	modelA, specA := writeModel(t, dir, "a.gguf", 3)
	modelB, specB := writeModel(t, dir, "b.gguf", 4)
	projA, projSum := writeAudioProjector(t, projects, "audio-a.gguf", 1)
	projB, otherSum := writeAudioProjector(t, projects, "audio-b.gguf", 2)
	visionPath, _ := writeProjector(t, projects, "vision.gguf", 3)
	pinCheckpoints(t, map[string]Checkpoint{
		specA.SHA256: {Projector: projSum},
		specB.SHA256: {Projector: projSum},
	})

	a, err := Resolve(modelA, true)
	if err != nil {
		t.Fatal(err)
	}
	if a, err = WithProjector(a, projA, true); err != nil {
		t.Fatal(err)
	}
	b, err := Resolve(modelB, true)
	if err != nil {
		t.Fatal(err)
	}
	if b, err = WithProjector(b, projA, true); err != nil {
		t.Fatal(err)
	}
	if a.ID != specA.ID || b.ID != specB.ID || !a.Pinned || !b.Pinned || !a.Audio || !b.Audio || a.Vision || b.Vision {
		t.Fatalf("admission: %+v %+v", a.Info, b.Info)
	}
	if a.Projector.Role != RoleAudioProjector || a.Projector.SHA256 != projSum || a.Projector.Size != int64(len(projectorAudioFixture(t, false, true, 1))) {
		t.Fatalf("component: %+v", a.Projector)
	}
	if a.Projector != b.Projector {
		t.Fatalf("shared audio projector differs: %+v %+v", a.Projector, b.Projector)
	}
	if a.Identity == b.Identity || a.Identity == identityOf(specA.SHA256, Component{}) || a.Identity != identityOf(specA.SHA256, a.Projector) {
		t.Fatalf("identity does not cover the audio projector: %q %q", a.Identity, b.Identity)
	}

	// A renamed audio projector with the same content keeps identity.
	renamed := filepath.Join(projects, "renamed.gguf")
	if err := os.Rename(projA, renamed); err != nil {
		t.Fatal(err)
	}
	again, err := WithProjector(a, renamed, true)
	if err != nil || again.Identity != a.Identity || again.ID != a.ID {
		t.Fatalf("rename changed identity: %+v %v", again.Info, err)
	}

	// An unknown audio projector is refused under strict admission, naming
	// the file and the digest.
	if _, err := WithProjector(a, projB, true); err == nil || !strings.Contains(err.Error(), projB) || !strings.Contains(err.Error(), otherSum) {
		t.Fatalf("unknown audio projector accepted: %v", err)
	}
	// A vision projector is a digest mismatch, not an audio projector.
	if _, err := WithProjector(a, visionPath, true); err == nil || !strings.Contains(err.Error(), visionPath) || !strings.Contains(err.Error(), "unrecognized SHA-256") {
		t.Fatalf("vision projector accepted for an audio entry: %v", err)
	}

	// An unpinned deployment trusts any audio projector.
	unpinned, err := Resolve(modelA, false)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := WithProjector(unpinned, projB, false); err != nil {
		t.Fatal(err)
	}

	// A pinned audio checkpoint that declares no projector still refuses one.
	plain, err := Resolve(modelA, false)
	if err != nil {
		t.Fatal(err)
	}
	pinCheckpoints(t, map[string]Checkpoint{plain.SHA256: {}})
	if _, err := WithProjector(plain, projB, true); err == nil || !strings.Contains(err.Error(), projB) {
		t.Fatalf("projector for an entry without one accepted: %v", err)
	}
}

func mustResolve(t *testing.T, path string) Spec {
	t.Helper()
	spec, err := Resolve(path, false)
	if err != nil {
		t.Fatal(err)
	}
	return spec
}

// TestIdentityCoversDeclaredRole proves a declared role is hashed even before
// its digest is populated, so a partial declaration cannot alias text-only.
func TestIdentityCoversDeclaredRole(t *testing.T) {
	plain := identityOf("weights", Component{})
	audio := identityOf("weights", Component{Role: RoleAudioProjector})
	projector := identityOf("weights", Component{Role: RoleProjector})
	if audio == plain || projector != plain {
		t.Fatalf("plain %q audio %q projector %q", plain, audio, projector)
	}
}
