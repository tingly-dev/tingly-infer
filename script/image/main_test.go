package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/tingly-dev/tingly-infer/hfcache"
)

func TestManifest(t *testing.T) {
	if err := validateModels(models); err != nil {
		t.Fatal(err)
	}
	def, ok := findModel("sd-turbo")
	if !ok || !def.Default || def.GPU {
		t.Fatalf("sd-turbo = %+v, %v; want the CPU default", def, ok)
	}
	if len(def.Files) != 1 || def.Files[0].Role != roleDiffusion {
		t.Fatalf("sd-turbo files = %+v; want one diffusion checkpoint", def.Files)
	}
	for _, name := range []string{"qwen-image-q2-k", "qwen-image-q4-k-m", "qwen-image-edit-q4-k-m"} {
		m, ok := findModel(name)
		if !ok {
			t.Fatalf("missing model %s", name)
		}
		if !m.GPU || m.Default {
			t.Errorf("%s: GPU=%v Default=%v; want an opt-in GPU entry", name, m.GPU, m.Default)
		}
		roles := map[string]bool{}
		for _, p := range m.Files {
			roles[p.Role] = true
		}
		for _, role := range []string{roleDiffusion, roleTextEncoder, roleVAE} {
			if !roles[role] {
				t.Errorf("%s: missing role %s", name, role)
			}
		}
	}
	for _, m := range models {
		for _, p := range m.Files {
			if p.Revision == "main" || p.Revision == "" {
				t.Errorf("%s: %s is not pinned to a commit", m.Name, p.Name)
			}
		}
	}
}

func TestFetchFromLocalSource(t *testing.T) {
	src := t.TempDir()
	spec, p := tinySpec(t, src, "tiny weights")
	root := t.TempDir()
	var out bytes.Buffer

	if err := fetchModel(context.Background(), spec, root, fetchOptions{Offline: true, Sources: []string{src}}, &out); err != nil {
		t.Fatalf("fetch: %v\n%s", err, out.String())
	}
	if !strings.Contains(out.String(), "cache hit (local source)") {
		t.Errorf("output did not report the local source:\n%s", out.String())
	}
	dest := filepath.Join(root, spec.Name, p.Name)
	if b, err := os.ReadFile(dest); err != nil || string(b) != "tiny weights" {
		t.Fatalf("dest = %q, %v", b, err)
	}
	rec, err := readRecord(filepath.Join(root, spec.Name))
	if err != nil || rec.Model != spec.Name || len(rec.Files) != 1 || rec.Files[0].SHA256 != p.SHA256 {
		t.Fatalf("record = %+v, %v", rec, err)
	}

	if err := checkModel(context.Background(), spec, root, io.Discard); err != nil {
		t.Fatalf("check: %v", err)
	}

	// A second fetch is satisfied by the local layout, without the source.
	out.Reset()
	if err := fetchModel(context.Background(), spec, root, fetchOptions{Offline: true}, &out); err != nil {
		t.Fatalf("second fetch: %v\n%s", err, out.String())
	}
	if !strings.Contains(out.String(), "cache hit (local layout)") {
		t.Errorf("second fetch did not hit the layout:\n%s", out.String())
	}
}

func TestFetchReplacesCorruptFile(t *testing.T) {
	src := t.TempDir()
	spec, p := tinySpec(t, src, "tiny weights")
	root := t.TempDir()
	if err := fetchModel(context.Background(), spec, root, fetchOptions{Offline: true, Sources: []string{src}}, io.Discard); err != nil {
		t.Fatal(err)
	}
	dest := filepath.Join(root, spec.Name, p.Name)

	// Truncation must fail the check (the fetch install hard-links the source,
	// so break the link before writing the corrupt copy).
	corrupt(t, dest, []byte("tiny"))
	if err := checkModel(context.Background(), spec, root, io.Discard); err == nil {
		t.Fatal("check accepted a truncated file")
	}
	if err := fetchModel(context.Background(), spec, root, fetchOptions{Offline: true, Sources: []string{src}}, io.Discard); err != nil {
		t.Fatalf("refetch: %v", err)
	}
	if err := checkModel(context.Background(), spec, root, io.Discard); err != nil {
		t.Fatalf("check after refetch: %v", err)
	}

	// A same-size change is caught by the digest, not the size.
	corrupt(t, dest, []byte("TINY WEIGHTS"))
	if err := checkModel(context.Background(), spec, root, io.Discard); err == nil {
		t.Fatal("check accepted a same-size corruption")
	}
}

func TestCheckProvenance(t *testing.T) {
	src := t.TempDir()
	spec, _ := tinySpec(t, src, "tiny weights")
	root := t.TempDir()
	dir := filepath.Join(root, spec.Name)
	if err := fetchModel(context.Background(), spec, root, fetchOptions{Sources: []string{src}}, io.Discard); err != nil {
		t.Fatal(err)
	}

	// A record from different pins means the layout was not produced by this
	// manifest version.
	rec, err := readRecord(dir)
	if err != nil {
		t.Fatal(err)
	}
	rec.Files[0].Revision = strings.Repeat("b", 40)
	b, _ := json.Marshal(rec)
	if err := os.WriteFile(filepath.Join(dir, recordName), b, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := checkModel(context.Background(), spec, root, io.Discard); err == nil {
		t.Fatal("check accepted a stale manifest")
	}

	if err := os.Remove(filepath.Join(dir, recordName)); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := checkModel(context.Background(), spec, root, &out); err == nil || !strings.Contains(out.String(), "missing") {
		t.Fatalf("missing manifest check = %v\n%s", err, out.String())
	}
}

func TestFetchOfflineMissing(t *testing.T) {
	t.Setenv("HF_HUB_CACHE", t.TempDir())
	t.Setenv("HF_HOME", t.TempDir())
	spec := model{Name: "absent", Title: "Absent", Files: []pin{{
		Role: roleDiffusion, Repo: "org/name", Revision: strings.Repeat("a", 40),
		File: "x.gguf", Name: "model.gguf", Size: 123, SHA256: strings.Repeat("0", 64),
	}}}
	var out bytes.Buffer
	err := fetchModel(context.Background(), spec, t.TempDir(), fetchOptions{Offline: true}, &out)
	if !errors.Is(err, hfcache.ErrOffline) {
		t.Fatalf("offline error = %v\n%s", err, out.String())
	}
	if !strings.Contains(out.String(), "absent") || !strings.Contains(err.Error(), "-source") {
		t.Fatalf("offline hint missing from %q / %q", out.String(), err)
	}
}

func TestFindSource(t *testing.T) {
	dir := t.TempDir()
	content := "the pinned bytes"
	sha := sha256.Sum256([]byte(content))
	p := pin{Name: "model.gguf", File: "weights.gguf", Size: int64(len(content)), SHA256: hex.EncodeToString(sha[:])}

	// A same-size but wrong file is not accepted; the right one is found
	// under an unrelated name.
	if err := os.WriteFile(filepath.Join(dir, "model.gguf"), []byte(strings.Repeat("x", len(content))), 0o644); err != nil {
		t.Fatal(err)
	}
	if got, err := findSource(context.Background(), p, []string{dir}); err != nil || got != "" {
		t.Fatalf("findSource(wrong) = %q, %v", got, err)
	}
	right := filepath.Join(dir, "copy.bin")
	if err := os.WriteFile(right, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	if got, err := findSource(context.Background(), p, []string{t.TempDir(), dir}); err != nil || got != right {
		t.Fatalf("findSource = %q, %v; want %s", got, err, right)
	}
	if got, err := findSource(context.Background(), p, []string{right}); err != nil || got != right {
		t.Fatalf("findSource(file) = %q, %v", got, err)
	}
	if got, err := findSource(context.Background(), p, []string{filepath.Join(dir, "nope"), dir}); err != nil || got != right {
		t.Fatalf("findSource(skip missing) = %q, %v; want %s", got, err, right)
	}
}

func TestFetchThroughHub(t *testing.T) {
	t.Setenv("HF_HUB_CACHE", t.TempDir())
	t.Setenv("HF_HOME", t.TempDir())
	t.Setenv("HOME", t.TempDir())
	t.Setenv("HF_HUB_OFFLINE", "")
	t.Setenv("HF_ENDPOINT", "")
	t.Setenv("HF_TOKEN", "")
	const rev = "89abcdef0123456789abcdef0123456789abcdef"
	content := "hub weights"
	sum := sha256.Sum256([]byte(content))
	sha := hex.EncodeToString(sum[:])
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasPrefix(r.URL.Path, "/api/models/org/name/revision/"):
			fmt.Fprintf(w, `{"sha":%q}`, rev)
		case strings.HasPrefix(r.URL.Path, "/api/models/org/name/tree/"):
			fmt.Fprintf(w, `[{"type":"file","path":"vae/weights.gguf","size":%d,"lfs":{"oid":%q,"size":%d}}]`,
				len(content), sha, len(content))
		case strings.HasPrefix(r.URL.Path, "/org/name/resolve/"+rev+"/vae/weights.gguf"):
			io.WriteString(w, content)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()
	spec := model{Name: "tiny", Title: "Tiny", Files: []pin{{
		Role: roleDiffusion, Repo: "org/name", Revision: rev,
		File: "vae/weights.gguf", Name: "model.gguf", Size: int64(len(content)), SHA256: sha,
	}}}

	var out bytes.Buffer
	if err := fetchModel(context.Background(), spec, t.TempDir(), fetchOptions{Endpoint: srv.URL}, &out); err != nil {
		t.Fatalf("fetch: %v\n%s", err, out.String())
	}
	if !strings.Contains(out.String(), "downloaded") {
		t.Errorf("fetch did not report a download:\n%s", out.String())
	}

	// A fresh layout must resolve from the warm HF cache while offline and
	// install the snapshot's symlink target as a regular file.
	root := t.TempDir()
	out.Reset()
	if err := fetchModel(context.Background(), spec, root, fetchOptions{Offline: true}, &out); err != nil {
		t.Fatalf("offline fetch: %v\n%s", err, out.String())
	}
	if !strings.Contains(out.String(), "cache hit") {
		t.Errorf("offline fetch did not hit the HF cache:\n%s", out.String())
	}
	dest := filepath.Join(root, spec.Name, "model.gguf")
	if b, err := os.ReadFile(dest); err != nil || string(b) != content {
		t.Fatalf("dest = %q, %v", b, err)
	}
	if fi, err := os.Lstat(dest); err != nil || fi.Mode()&os.ModeSymlink != 0 {
		t.Fatalf("dest is not a regular file: %v, %v", fi, err)
	}
	if err := checkModel(context.Background(), spec, root, io.Discard); err != nil {
		t.Fatal(err)
	}
}

func TestFetchGroupsFilesByRepo(t *testing.T) {
	t.Setenv("HF_HUB_CACHE", t.TempDir())
	t.Setenv("HF_HOME", t.TempDir())
	t.Setenv("HOME", t.TempDir())
	t.Setenv("HF_HUB_OFFLINE", "")
	t.Setenv("HF_ENDPOINT", "")
	t.Setenv("HF_TOKEN", "")

	const rev = "89abcdef0123456789abcdef0123456789abcdef"
	type repoFile struct{ name, content string }
	repos := map[string][]repoFile{
		"org/a": {{"dit.gguf", "dit weights"}, {"vae/model.safetensors", "vae weights"}},
		"org/b": {{"encoder.gguf", "encoder weights"}},
	}
	pinFor := func(repo, file, local string, body string) pin {
		sum := sha256.Sum256([]byte(body))
		return pin{Role: roleDiffusion, Repo: repo, Revision: rev, File: file, Name: local,
			Size: int64(len(body)), SHA256: hex.EncodeToString(sum[:])}
	}
	spec := model{Name: "multi", Title: "Multi"}
	for repo, files := range repos {
		for _, f := range files {
			spec.Files = append(spec.Files, pinFor(repo, f.name, filepath.Base(f.name), f.content))
		}
	}

	var mu sync.Mutex
	hits := map[string]int{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		hits[r.URL.Path]++
		mu.Unlock()
		for repo, files := range repos {
			if strings.HasPrefix(r.URL.Path, "/api/models/"+repo+"/revision/") {
				fmt.Fprintf(w, `{"sha":%q}`, rev)
				return
			}
			if strings.HasPrefix(r.URL.Path, "/api/models/"+repo+"/tree/") {
				var out []map[string]any
				for _, f := range files {
					sum := sha256.Sum256([]byte(f.content))
					out = append(out, map[string]any{"type": "file", "path": f.name, "size": len(f.content),
						"lfs": map[string]any{"oid": hex.EncodeToString(sum[:]), "size": len(f.content)}})
				}
				json.NewEncoder(w).Encode(out)
				return
			}
			prefix := "/" + repo + "/resolve/" + rev + "/"
			if strings.HasPrefix(r.URL.Path, prefix) {
				name := strings.TrimPrefix(r.URL.Path, prefix)
				for _, f := range files {
					if f.name == name {
						io.WriteString(w, f.content)
						return
					}
				}
			}
		}
		http.NotFound(w, r)
	}))
	defer srv.Close()

	var out bytes.Buffer
	if err := fetchModel(context.Background(), spec, t.TempDir(), fetchOptions{Endpoint: srv.URL}, &out); err != nil {
		t.Fatalf("fetch: %v\n%s", err, out.String())
	}
	// Each repository is resolved once, even though one of them holds two
	// files; the two files are downloaded together.
	mu.Lock()
	defer mu.Unlock()
	for repo := range repos {
		tree := 0
		for path, n := range hits {
			if strings.HasPrefix(path, "/api/models/"+repo+"/tree/") {
				tree += n
			}
		}
		if tree != 1 {
			t.Errorf("%s tree requests = %d, want 1", repo, tree)
		}
	}
	total := 0
	for _, n := range hits {
		total += n
	}
	// 3 files + 2 revision lookups + 2 tree listings; per-file calls would
	// have made 3 of each.
	if total != 7 {
		t.Errorf("total requests = %d, want 7: %v", total, hits)
	}
}

func TestInstallFromSymlink(t *testing.T) {
	dir := t.TempDir()
	content := "blob bytes"
	blob := filepath.Join(dir, "blob")
	if err := os.WriteFile(blob, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	// hfcache snapshots use relative symlinks; installing the link itself
	// would resolve against the destination directory instead.
	snap := filepath.Join(dir, "snapshot")
	if err := os.Symlink("blob", snap); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}
	sum := sha256.Sum256([]byte(content))
	p := pin{Name: "model.gguf", Size: int64(len(content)), SHA256: hex.EncodeToString(sum[:])}
	dest := filepath.Join(t.TempDir(), "model.gguf")
	if err := install(context.Background(), snap, dest, p); err != nil {
		t.Fatal(err)
	}
	if b, err := os.ReadFile(dest); err != nil || string(b) != content {
		t.Fatalf("dest = %q, %v", b, err)
	}
	if fi, err := os.Lstat(dest); err != nil || fi.Mode()&os.ModeSymlink != 0 {
		t.Fatalf("dest is not a regular file: %v, %v", fi, err)
	}
}

func TestFindSourceSymlink(t *testing.T) {
	real := t.TempDir()
	content := "linked bytes"
	if err := os.WriteFile(filepath.Join(real, "actual.gguf"), []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256([]byte(content))
	p := pin{Name: "model.gguf", File: "weights.gguf", Size: int64(len(content)), SHA256: hex.EncodeToString(sum[:])}
	src := t.TempDir()
	link := filepath.Join(src, "link.gguf")
	if err := os.Symlink(filepath.Join(real, "actual.gguf"), link); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}
	// The directory scan must measure the target, not the link itself.
	if got, err := findSource(context.Background(), p, []string{src}); err != nil || got != link {
		t.Fatalf("findSource(symlink) = %q, %v; want %s", got, err, link)
	}
	spec := model{Name: "tiny", Title: "Tiny", Files: []pin{p}}
	root := t.TempDir()
	if err := fetchModel(context.Background(), spec, root, fetchOptions{Offline: true, Sources: []string{src}}, io.Discard); err != nil {
		t.Fatal(err)
	}
	if b, err := os.ReadFile(filepath.Join(root, "tiny", "model.gguf")); err != nil || string(b) != content {
		t.Fatalf("dest = %q, %v", b, err)
	}
}

func TestValidateModelsRejects(t *testing.T) {
	pinFile := func(role, name string) pin {
		return pin{Role: role, Repo: "org/name", Revision: strings.Repeat("a", 40),
			File: "w.gguf", Name: name, Size: 1, SHA256: strings.Repeat("0", 64)}
	}
	one := func(files ...pin) []model {
		return []model{{Name: "tiny", Default: true, Files: files}}
	}
	bad := map[string][]model{
		"reserved local name":  one(pinFile(roleDiffusion, recordName)),
		"duplicate local name": one(pinFile(roleDiffusion, "model.gguf"), pinFile(roleVAE, "model.gguf")),
		"invalid digest":       one(pin{Role: roleDiffusion, Repo: "org/name", Revision: strings.Repeat("a", 40), File: "w", Name: "m", Size: 1, SHA256: "xyz"}),
		"uppercase digest":     one(pin{Role: roleDiffusion, Repo: "org/name", Revision: strings.Repeat("a", 40), File: "w", Name: "m", Size: 1, SHA256: strings.Repeat("A", 64)}),
		"dotdot model":         {{Name: "..", Default: true, Files: []pin{pinFile(roleDiffusion, "m")}}},
		"traversal repo file":  one(pin{Role: roleDiffusion, Repo: "org/name", Revision: strings.Repeat("a", 40), File: "../w", Name: "m", Size: 1, SHA256: strings.Repeat("0", 64)}),
		"gpu default":          {{Name: "tiny", GPU: true, Default: true, Files: []pin{pinFile(roleDiffusion, "m")}}},
		"no default":           {{Name: "tiny", Files: []pin{pinFile(roleDiffusion, "m")}}},
		"unpinned revision":    one(pin{Role: roleDiffusion, Repo: "org/name", Revision: "main", File: "w", Name: "m", Size: 1, SHA256: strings.Repeat("0", 64)}),
	}
	for name, list := range bad {
		if err := validateModels(list); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

// tinySpec writes content into src as a pinned one-file model.
func tinySpec(t *testing.T, src, content string) (model, pin) {
	t.Helper()
	name := "model.gguf"
	if err := os.WriteFile(filepath.Join(src, name), []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256([]byte(content))
	p := pin{
		Role: roleDiffusion, Repo: "org/name", Revision: strings.Repeat("a", 40),
		File: "weights.gguf", Name: name, Size: int64(len(content)), SHA256: hex.EncodeToString(sum[:]),
	}
	return model{Name: "tiny", Title: "Tiny test model", Files: []pin{p}}, p
}

// corrupt replaces dest with data on a fresh inode, so a hard link to the
// source is not modified too.
func corrupt(t *testing.T, dest string, data []byte) {
	t.Helper()
	if err := os.Remove(dest); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(dest, data, 0o644); err != nil {
		t.Fatal(err)
	}
}
