package testassets

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// isolate points every searched location at empty temp directories.
func isolate(t *testing.T) string {
	t.Helper()
	tmp := t.TempDir()
	t.Chdir(tmp) // no repository lib/ tree
	t.Setenv("HOME", tmp)
	t.Setenv("XDG_CACHE_HOME", filepath.Join(tmp, "xdg"))
	t.Setenv("HF_HOME", "")
	t.Setenv("HF_HUB_CACHE", filepath.Join(tmp, "hub"))
	t.Setenv("TINGLY_INFER_DIR", filepath.Join(tmp, "infer"))
	t.Setenv(ModeEnv, "")
	for _, m := range Models {
		t.Setenv(m.Env, "")
	}
	return tmp
}

func sparse(t *testing.T, path string, size int64) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := f.Truncate(size); err != nil {
		t.Fatal(err)
	}
	f.Close()
}

func TestModelResolution(t *testing.T) {
	tmp := isolate(t)
	if got := Getenv("TINGLY_EMBED"); got != "" {
		t.Fatalf("empty caches resolved %q", got)
	}
	f, ok := catalogFile("bge-small", "weights")
	if !ok {
		t.Fatal("bge-small missing from catalog")
	}
	snap := filepath.Join(tmp, "hub", "models--"+strings.ReplaceAll(f.Repo, "/", "--"), "snapshots", f.Revision, f.Path)
	sparse(t, snap, f.Size-1)
	if got := Getenv("TINGLY_EMBED"); got != "" {
		t.Fatalf("wrong-size cache file resolved %q", got)
	}
	sparse(t, snap, f.Size)
	if got := Getenv("TINGLY_EMBED"); got != snap {
		t.Fatalf("hub cache: got %q want %q", got, snap)
	}
	installed := filepath.Join(tmp, "infer", "models", "bge-small", f.Dest)
	sparse(t, installed, f.Size)
	if got := Getenv("TINGLY_EMBED"); got != installed {
		t.Fatalf("installed copy: got %q want %q", got, installed)
	}
	t.Setenv("TINGLY_EMBED", "/explicit.gguf")
	if got := Getenv("TINGLY_EMBED"); got != "/explicit.gguf" {
		t.Fatalf("env override: got %q", got)
	}
	t.Setenv("TINGLY_EMBED", "")
	t.Setenv(ModeEnv, "env")
	if got := Getenv("TINGLY_EMBED"); got != "" {
		t.Fatalf("env-only mode resolved %q", got)
	}
}

func TestEveryModelIsPinned(t *testing.T) {
	for _, m := range Models {
		if _, ok := catalogFile(m.Catalog, m.Role); !ok {
			t.Errorf("%s: catalog %s has no %s file", m.Env, m.Catalog, m.Role)
		}
	}
}

func TestHints(t *testing.T) {
	isolate(t)
	t.Setenv("YZMA_LIB", "")
	msg := withHints("set YZMA_LIB and TINGLY_QWEN3")
	for _, want := range []string{"tingly-infer setup --model qwen3-0.6b", "task llama:fetch"} {
		if !strings.Contains(msg, want) {
			t.Errorf("hint %q missing from %q", want, msg)
		}
	}
	if strings.Contains(msg, "qwen2.5-0.5b") {
		t.Errorf("TINGLY_QWEN3 also matched TINGLY_QWEN: %q", msg)
	}
	if got := withHints("set TINGLY_QWEN_Q4"); got != "set TINGLY_QWEN_Q4" {
		t.Errorf("env-only key got a hint: %q", got)
	}
	t.Setenv(ModeEnv, "env")
	if got := withHints("set TINGLY_QWEN"); !strings.Contains(got, ModeEnv+"=env") {
		t.Errorf("env-only mode not explained: %q", got)
	}
}

func TestRepoRoot(t *testing.T) {
	root := RepoRoot()
	if _, err := os.Stat(filepath.Join(root, "catalog", "models.yaml")); err != nil {
		t.Fatalf("RepoRoot() = %q: %v", root, err)
	}
}

// TestLiveFetchMatchesTaskfile keeps the skip hints honest about what
// `task live:fetch` installs.
func TestLiveFetchMatchesTaskfile(t *testing.T) {
	data, err := os.ReadFile(filepath.Join(RepoRoot(), "Taskfile.yml"))
	if err != nil {
		t.Fatal(err)
	}
	want := `LIVE_MODELS: '{{.MODELS | default "` + strings.Join(LiveFetch, " ") + `"}}'`
	if !strings.Contains(string(data), want) {
		t.Fatalf("Taskfile.yml live:fetch does not contain %s", want)
	}
}
