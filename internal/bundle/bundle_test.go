package bundle

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/llamapack"
	"github.com/tingly-dev/tingly-infer/internal/mlxpack"
	"github.com/tingly-dev/tingly-infer/internal/sdcpppack"
)

// ---------------------------------------------------------------------------
// fixtures

func mustWrite(t *testing.T, path string, data []byte) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
}

func digest(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func mainLib() string {
	switch runtime.GOOS {
	case "darwin":
		return "libllama.dylib"
	case "windows":
		return "llama.dll"
	default:
		return "libllama.so"
	}
}

func hostTarget() string { return runtime.GOOS + "-" + runtime.GOARCH + "-cpu" }

// samplePlan builds a bundle with a config, one model, a fake llama.cpp
// runtime, a stable-diffusion.cpp runtime with a symlink chain and a fake MLX
// runtime. It returns the source root and the expected payload map.
func samplePlan(t *testing.T) (Plan, map[string][]byte) {
	t.Helper()
	root := t.TempDir()
	cfg := []byte("apiVersion: infer.tingly.dev/v1alpha1\nkind: InferenceService\nmetadata:\n  name: demo\nspec:\n  models:\n    - id: tiny\n      path: models/tiny.gguf\n")
	model := []byte("tiny-model-bytes")
	mustWrite(t, filepath.Join(root, "service.yaml"), cfg)
	mustWrite(t, filepath.Join(root, "models", "tiny.gguf"), model)

	target := hostTarget()
	llamaDir := filepath.Join(root, filepath.FromSlash(llamapack.Dir(target)))
	mustWrite(t, filepath.Join(llamaDir, mainLib()), []byte("llama-library"))
	mustWrite(t, filepath.Join(llamaDir, "LICENSE"), []byte("license"))

	sdDir := filepath.Join(root, filepath.FromSlash(sdcpppack.Dir(target)))
	mustWrite(t, filepath.Join(sdDir, sdcpppack.LibraryName(target)), []byte("sd-library"))
	mustWrite(t, filepath.Join(sdDir, "libggml.so.1"), []byte("ggml-library"))
	if err := os.Symlink("libggml.so.1", filepath.Join(sdDir, "libggml.so")); err != nil {
		t.Fatal(err)
	}

	mlxTarget := "darwin-arm64"
	mlxDir := filepath.Join(root, filepath.FromSlash(mlxpack.Dir(mlxTarget)))
	for _, name := range mlxpack.Files {
		mustWrite(t, filepath.Join(mlxDir, name), []byte("mlx-"+name))
	}
	mustWrite(t, filepath.Join(mlxDir, "install.json"), []byte(`{"mlx":"0.32.5","mlxc_commit":"abc123","mlxc_source":"test","mlxc_sha256":"`+digest([]byte("libmlxc"))+`"}`))

	plan := Plan{
		Config: File{Local: filepath.Join(root, "service.yaml"), Dest: "service.yaml", Role: "config", Component: "config"},
		Files: []File{
			{Local: filepath.Join(root, "models", "tiny.gguf"), Dest: "models/tiny.gguf", Role: "weights", Component: "model:tiny"},
		},
		Packs: []Pack{
			{Kind: "llama", Version: llamapack.Version, Target: target, Dir: filepath.ToSlash(llamapack.Dir(target))},
			{Kind: "sdcpp", Version: sdcpppack.Version, Target: target, Dir: filepath.ToSlash(sdcpppack.Dir(target))},
			{Kind: "mlx", Version: mlxpack.Version, Target: mlxTarget, Dir: filepath.ToSlash(mlxpack.Dir(mlxTarget))},
		},
		Platform: target,
	}
	files := flatFiles(t, llamaDir)
	for _, name := range files {
		plan.Files = append(plan.Files, File{Local: filepath.Join(llamaDir, name), Dest: filepath.ToSlash(llamapack.Dir(target)) + "/" + name, Role: "runtime", Component: "llama:" + llamapack.Version + ":" + target})
	}
	sdFiles, sdLinks, err := sdcppFixture(sdDir)
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range sdFiles {
		plan.Files = append(plan.Files, File{Local: filepath.Join(sdDir, name), Dest: filepath.ToSlash(sdcpppack.Dir(target)) + "/" + name, Role: "runtime", Component: "sdcpp:" + sdcpppack.Version + ":" + target})
	}
	for name, link := range sdLinks {
		plan.Links = append(plan.Links, Link{Dest: filepath.ToSlash(sdcpppack.Dir(target)) + "/" + name, Target: link, Role: "runtime", Component: "sdcpp:" + sdcpppack.Version + ":" + target})
	}
	for _, name := range mlxpack.Files {
		plan.Files = append(plan.Files, File{Local: filepath.Join(mlxDir, name), Dest: filepath.ToSlash(mlxpack.Dir(mlxTarget)) + "/" + name, Role: "runtime", Component: "mlx:" + mlxpack.Version + ":" + mlxTarget})
	}
	meta, err := mlxpack.ReadMeta(mlxDir)
	if err != nil {
		t.Fatal(err)
	}
	plan.Packs[2].MLX = &MLXMeta{MLX: meta.MLX, MlxCCommit: meta.MlxCCommit, MlxCSource: meta.MlxCSource, MlxCSHA256: meta.MlxCSHA256}

	want := map[string][]byte{
		"service.yaml":     cfg,
		"models/tiny.gguf": model,
		filepath.ToSlash(filepath.Join(llamapack.Dir(target), mainLib())):                     []byte("llama-library"),
		filepath.ToSlash(filepath.Join(llamapack.Dir(target), "LICENSE")):                     []byte("license"),
		filepath.ToSlash(filepath.Join(sdcpppack.Dir(target), sdcpppack.LibraryName(target))): []byte("sd-library"),
		filepath.ToSlash(filepath.Join(sdcpppack.Dir(target), "libggml.so.1")):                []byte("ggml-library"),
		filepath.ToSlash(filepath.Join(sdcpppack.Dir(target), "libggml.so")):                  []byte("ggml-library"),
	}
	for _, name := range mlxpack.Files {
		want[filepath.ToSlash(filepath.Join(mlxpack.Dir(mlxTarget), name))] = []byte("mlx-" + name)
	}
	return plan, want
}

// flatFiles lists the regular files of a flat runtime directory.
func flatFiles(t *testing.T, dir string) []string {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	var files []string
	for _, e := range entries {
		if e.Type().IsRegular() {
			files = append(files, e.Name())
		}
	}
	sort.Strings(files)
	return files
}

func sdcppFixture(dir string) ([]string, map[string]string, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, nil, err
	}
	regular := map[string]bool{}
	raw := map[string]string{}
	var files []string
	for _, e := range entries {
		name := e.Name()
		if e.Type().IsRegular() {
			regular[name] = true
			files = append(files, name)
		} else if e.Type()&os.ModeSymlink != 0 {
			target, err := os.Readlink(filepath.Join(dir, name))
			if err != nil {
				return nil, nil, err
			}
			raw[name] = target
		}
	}
	links := map[string]string{}
	for name, target := range raw {
		cur := target
		for raw[cur] != "" {
			cur = raw[cur]
		}
		if !regular[cur] {
			return nil, nil, os.ErrInvalid
		}
		links[name] = cur
	}
	sort.Strings(files)
	return files, links, nil
}

// exportPlan writes plan to a temporary archive and returns its path and
// bytes.
func exportPlan(t *testing.T, plan Plan) (string, []byte) {
	t.Helper()
	var buf bytes.Buffer
	if _, err := Export(&buf, plan); err != nil {
		t.Fatalf("Export: %v", err)
	}
	path := filepath.Join(t.TempDir(), "bundle.tar.gz")
	if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	return path, buf.Bytes()
}

// readArchive returns every entry, including the manifest.
func readArchive(t *testing.T, path string) map[string][]byte {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		t.Fatal(err)
	}
	defer gz.Close()
	tr := tar.NewReader(gz)
	out := map[string][]byte{}
	for {
		hdr, err := tr.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			t.Fatal(err)
		}
		data, err := io.ReadAll(tr)
		if err != nil {
			t.Fatal(err)
		}
		out[hdr.Name] = data
	}
	return out
}

// writeArchive rebuilds an archive from in-memory entries. Tests use it to
// tamper with an otherwise valid bundle.
func writeArchive(t *testing.T, entries map[string][]byte, path string) {
	t.Helper()
	var buf bytes.Buffer
	gz := gzip.NewWriter(&buf)
	gz.Header.ModTime = time.Unix(0, 0).UTC()
	gz.Header.OS = 255
	tw := tar.NewWriter(gz)
	names := make([]string, 0, len(entries))
	for name := range entries {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		data := entries[name]
		if err := tw.WriteHeader(&tar.Header{Name: name, Mode: 0o644, Size: int64(len(data)), Typeflag: tar.TypeReg, ModTime: time.Unix(0, 0).UTC()}); err != nil {
			t.Fatal(err)
		}
		if _, err := tw.Write(data); err != nil {
			t.Fatal(err)
		}
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := gz.Close(); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
}

func readManifest(t *testing.T, entries map[string][]byte) *Manifest {
	t.Helper()
	data, ok := entries[ManifestName]
	if !ok {
		t.Fatal("no manifest")
	}
	var m Manifest
	if err := json.Unmarshal(data, &m); err != nil {
		t.Fatal(err)
	}
	return &m
}

func marshal(t *testing.T, m *Manifest) []byte {
	t.Helper()
	data, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	return append(data, '\n')
}

// ---------------------------------------------------------------------------
// tests

func TestExportListAndDeterminism(t *testing.T) {
	plan, _ := samplePlan(t)
	first, err := Export(io.Discard, plan)
	if err != nil {
		t.Fatalf("Export: %v", err)
	}
	if err := Validate(first); err != nil {
		t.Fatalf("Validate: %v", err)
	}
	if first.TotalBytes == 0 || len(first.Components) != 5 {
		t.Fatalf("unexpected manifest: %+v", first)
	}
	for _, c := range first.Components {
		if c.Name == "model:tiny" && c.Bytes != int64(len("tiny-model-bytes")) {
			t.Fatalf("model component bytes = %d", c.Bytes)
		}
	}

	var a, b bytes.Buffer
	if _, err := Export(&a, plan); err != nil {
		t.Fatal(err)
	}
	if _, err := Export(&b, plan); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(a.Bytes(), b.Bytes()) {
		t.Fatal("export is not deterministic")
	}

	listed, err := List(plan)
	if err != nil {
		t.Fatalf("List: %v", err)
	}
	if listed.TotalBytes != first.TotalBytes || len(listed.Entries) != len(first.Entries) {
		t.Fatalf("List disagrees with Export: %+v vs %+v", listed, first)
	}
}

func TestRoundTrip(t *testing.T) {
	plan, want := samplePlan(t)
	archive, _ := exportPlan(t, plan)
	dest := filepath.Join(t.TempDir(), "dest")

	report, err := Import(archive, Options{Dest: dest})
	if err != nil {
		t.Fatalf("Import: %v", err)
	}
	if report.Installed != len(report.Manifest.Entries) || report.Skipped != 0 {
		t.Fatalf("unexpected report: %+v", report)
	}
	for destRel, data := range want {
		got, err := os.ReadFile(filepath.Join(dest, filepath.FromSlash(destRel)))
		if err != nil {
			t.Fatalf("%s: %v", destRel, err)
		}
		if !bytes.Equal(got, data) {
			t.Errorf("%s: content differs", destRel)
		}
	}
	// Links become regular files (hard links) with the target's bytes.
	for _, e := range report.Manifest.Entries {
		if e.Type != TypeLink {
			continue
		}
		info, err := os.Lstat(filepath.Join(dest, filepath.FromSlash(e.Dest)))
		if err != nil {
			t.Fatal(err)
		}
		if !info.Mode().IsRegular() {
			t.Errorf("%s: link mode = %v", e.Dest, info.Mode())
		}
	}
	// Import re-seals every managed runtime from the verified bytes.
	target := hostTarget()
	if err := llamapack.Verify(filepath.Join(dest, filepath.FromSlash(llamapack.Dir(target))), target); err != nil {
		t.Errorf("llama.cpp receipt: %v", err)
	}
	if err := sdcpppack.Verify(filepath.Join(dest, filepath.FromSlash(sdcpppack.Dir(target))), target); err != nil {
		t.Errorf("stable-diffusion.cpp receipt: %v", err)
	}
	if err := mlxpack.Verify(filepath.Join(dest, filepath.FromSlash(mlxpack.Dir("darwin-arm64")))); err != nil {
		t.Errorf("MLX receipt: %v", err)
	}
	if !bytes.Contains([]byte(report.Next), []byte("validate --config service.yaml")) {
		t.Errorf("next = %q", report.Next)
	}

	// A second import is a no-op.
	again, err := Import(archive, Options{Dest: dest})
	if err != nil {
		t.Fatalf("second Import: %v", err)
	}
	if again.Installed != 0 || again.Skipped != len(again.Manifest.Entries) {
		t.Fatalf("second import: %+v", again)
	}
}

func TestImportDryRunWritesNothing(t *testing.T) {
	plan, _ := samplePlan(t)
	archive, _ := exportPlan(t, plan)
	dest := filepath.Join(t.TempDir(), "dest")
	report, err := Import(archive, Options{Dest: dest, DryRun: true})
	if err != nil {
		t.Fatalf("Import: %v", err)
	}
	if report.Installed != len(report.Manifest.Entries) {
		t.Fatalf("dry run actions: %+v", report)
	}
	if _, err := os.Stat(dest); !os.IsNotExist(err) {
		t.Fatalf("dry run created %s", dest)
	}
}

func TestCorruptedArchive(t *testing.T) {
	plan, _ := samplePlan(t)
	archive, data := exportPlan(t, plan)
	corrupt := append([]byte(nil), data...)
	corrupt[len(corrupt)/2] ^= 0xff
	if err := os.WriteFile(archive, corrupt, 0o644); err != nil {
		t.Fatal(err)
	}
	dest := filepath.Join(t.TempDir(), "dest")
	if _, err := Import(archive, Options{Dest: dest}); err == nil {
		t.Fatal("corrupt archive was accepted")
	}
	if _, err := os.Stat(dest); !os.IsNotExist(err) {
		t.Fatalf("import wrote to %s", dest)
	}
}

func TestDigestMismatch(t *testing.T) {
	plan, _ := samplePlan(t)
	archive, _ := exportPlan(t, plan)
	entries := readArchive(t, archive)
	m := readManifest(t, entries)
	for i := range m.Entries {
		if m.Entries[i].Type == TypeFile && m.Entries[i].Role == "weights" {
			m.Entries[i].SHA256 = digest([]byte("not the model"))
		}
	}
	entries[ManifestName] = marshal(t, m)
	writeArchive(t, entries, archive)
	if _, err := Import(archive, Options{Dest: filepath.Join(t.TempDir(), "dest")}); err == nil || !bytes.Contains([]byte(err.Error()), []byte("mismatch")) {
		t.Fatalf("digest mismatch: %v", err)
	}
}

func TestExtraArchiveFile(t *testing.T) {
	plan, _ := samplePlan(t)
	archive, _ := exportPlan(t, plan)
	entries := readArchive(t, archive)
	entries[payloadPrefix+"models/extra.gguf"] = []byte("surprise")
	writeArchive(t, entries, archive)
	if _, err := Import(archive, Options{Dest: filepath.Join(t.TempDir(), "dest")}); err == nil || !bytes.Contains([]byte(err.Error()), []byte("does not list")) {
		t.Fatalf("extra file: %v", err)
	}
}

func TestMissingArchiveFile(t *testing.T) {
	plan, _ := samplePlan(t)
	archive, _ := exportPlan(t, plan)
	entries := readArchive(t, archive)
	delete(entries, payloadPrefix+"models/tiny.gguf")
	writeArchive(t, entries, archive)
	if _, err := Import(archive, Options{Dest: filepath.Join(t.TempDir(), "dest")}); err == nil || !bytes.Contains([]byte(err.Error()), []byte("does not contain")) {
		t.Fatalf("missing file: %v", err)
	}
}

func TestTraversalEntry(t *testing.T) {
	plan, _ := samplePlan(t)
	archive, _ := exportPlan(t, plan)
	entries := readArchive(t, archive)
	m := readManifest(t, entries)
	m.Entries[0].Dest = "../evil"
	m.Entries[0].Path = payloadPrefix + "../evil"
	m.Config = m.Entries[0].Dest
	entries[ManifestName] = marshal(t, m)
	writeArchive(t, entries, archive)
	dest := filepath.Join(t.TempDir(), "dest")
	if _, err := Import(archive, Options{Dest: dest}); err == nil || !bytes.Contains([]byte(err.Error()), []byte("not clean")) {
		t.Fatalf("traversal dest: %v", err)
	}

	// A traversal name in the tar itself is rejected even if the manifest is
	// clean.
	plan, _ = samplePlan(t)
	archive, _ = exportPlan(t, plan)
	entries = readArchive(t, archive)
	entries["payload/../../evil"] = []byte("evil")
	writeArchive(t, entries, archive)
	if _, err := Import(archive, Options{Dest: dest}); err == nil || !bytes.Contains([]byte(err.Error()), []byte("unsafe")) {
		t.Fatalf("traversal entry: %v", err)
	}
}

func TestOverwriteRefusalAndForce(t *testing.T) {
	plan, want := samplePlan(t)
	archive, _ := exportPlan(t, plan)
	dest := filepath.Join(t.TempDir(), "dest")
	mustWrite(t, filepath.Join(dest, "models", "tiny.gguf"), []byte("old"))

	if _, err := Import(archive, Options{Dest: dest}); err == nil || !bytes.Contains([]byte(err.Error()), []byte("--force")) {
		t.Fatalf("overwrite refusal: %v", err)
	}
	// Nothing else was written before the refusal.
	if _, err := os.Stat(filepath.Join(dest, "service.yaml")); !os.IsNotExist(err) {
		t.Fatalf("config was installed despite the refusal")
	}

	report, err := Import(archive, Options{Dest: dest, Force: true})
	if err != nil {
		t.Fatalf("forced import: %v", err)
	}
	if report.Replaced != 1 {
		t.Fatalf("replaced = %d", report.Replaced)
	}
	got, err := os.ReadFile(filepath.Join(dest, "models", "tiny.gguf"))
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, want["models/tiny.gguf"]) {
		t.Fatal("forced import did not replace the file")
	}
}

func TestSymlinkRefusal(t *testing.T) {
	plan, _ := samplePlan(t)
	archive, _ := exportPlan(t, plan)
	base := t.TempDir()
	dest := filepath.Join(base, "dest")
	outside := filepath.Join(base, "outside")
	if err := os.MkdirAll(outside, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(dest, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(dest, "models")); err != nil {
		t.Fatal(err)
	}
	if _, err := Import(archive, Options{Dest: dest}); err == nil || !bytes.Contains([]byte(err.Error()), []byte("symlink")) {
		t.Fatalf("symlink refusal: %v", err)
	}
	if entries, _ := os.ReadDir(outside); len(entries) != 0 {
		t.Fatalf("import wrote through the symlink: %v", entries)
	}
}

func TestReservedWindowsName(t *testing.T) {
	plan, _ := samplePlan(t)
	archive, _ := exportPlan(t, plan)
	entries := readArchive(t, archive)
	m := readManifest(t, entries)
	for i := range m.Entries {
		if m.Entries[i].Role == "weights" {
			m.Entries[i].Dest = "models/NUL"
			m.Entries[i].Path = payloadPrefix + "models/NUL"
		}
	}
	entries[ManifestName] = marshal(t, m)
	writeArchive(t, entries, archive)
	if _, err := Import(archive, Options{Dest: filepath.Join(t.TempDir(), "dest")}); err == nil || !bytes.Contains([]byte(err.Error()), []byte("reserved")) {
		t.Fatalf("reserved name: %v", err)
	}
}

func TestCheckRelRejectsUnsafePaths(t *testing.T) {
	for _, bad := range []string{"", "../x", "/x", "a/../b", "a\\b", "a:b", "a*b", "a?b", "a<b", "a>b", "a|b", "a\x01b", "a\x7fb", "NUL", "con.gguf", "models/COM1.gguf", "a.", "a "} {
		if err := checkRel(bad); err == nil {
			t.Errorf("checkRel(%q) accepted an unsafe path", bad)
		}
	}
	for _, good := range []string{"service.yaml", "models/tiny.gguf", "lib/b13171/linux-amd64-cpu/libllama.so", "中文/权重.gguf"} {
		if err := checkRel(good); err != nil {
			t.Errorf("checkRel(%q): %v", good, err)
		}
	}
}

func TestDuplicateComponentRejected(t *testing.T) {
	one := digest([]byte("1"))
	m := &Manifest{
		Schema: 1, Tool: "tingly-infer", ToolVersion: "test", Config: "service.yaml",
		Entries: []Entry{
			{Path: "payload/service.yaml", Dest: "service.yaml", Role: "config", Component: "config", Type: TypeFile, SHA256: one, Size: 1},
			{Path: "payload/a", Dest: "a", Role: "weights", Component: "A", Type: TypeFile, SHA256: one, Size: 1},
			{Path: "payload/b", Dest: "b", Role: "weights", Component: "B", Type: TypeFile, SHA256: one, Size: 1},
		},
		Components: []Component{{Name: "config", Files: 1, Bytes: 1}, {Name: "A", Files: 1, Bytes: 1}, {Name: "A", Files: 1, Bytes: 1}},
		TotalBytes: 3,
	}
	if err := Validate(m); err == nil || !bytes.Contains([]byte(err.Error()), []byte("twice")) {
		t.Fatalf("duplicate component: %v", err)
	}
}

func TestCaseOnlyDestinationRejected(t *testing.T) {
	one := digest([]byte("1"))
	m := &Manifest{
		Schema: 1, Tool: "tingly-infer", ToolVersion: "test", Config: "service.yaml",
		Entries: []Entry{
			{Path: "payload/service.yaml", Dest: "service.yaml", Role: "config", Component: "config", Type: TypeFile, SHA256: one, Size: 1},
			{Path: "payload/A", Dest: "A", Role: "weights", Component: "A", Type: TypeFile, SHA256: one, Size: 1},
			{Path: "payload/a", Dest: "a", Role: "weights", Component: "A", Type: TypeFile, SHA256: one, Size: 1},
		},
		Components: []Component{{Name: "config", Files: 1, Bytes: 1}, {Name: "A", Files: 2, Bytes: 2}},
		TotalBytes: 3,
	}
	if err := Validate(m); err == nil || !bytes.Contains([]byte(err.Error()), []byte("differ only in case")) {
		t.Fatalf("case-only destination: %v", err)
	}
}

func TestListDoesNotHash(t *testing.T) {
	plan, _ := samplePlan(t)
	m, err := List(plan)
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range m.Entries {
		if e.Type == TypeFile && e.SHA256 != "" {
			t.Fatalf("List hashed %s", e.Dest)
		}
	}
}
