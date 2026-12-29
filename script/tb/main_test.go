package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"testing"
)

// The legacy workspace points at a nonexistent infer/ snapshot. The build
// must use the sibling checkout without rewriting any gateway files.
func TestStandaloneBridge(t *testing.T) {
	if testing.Short() {
		t.Skip("runs the host toolchain")
	}
	standaloneBridge(t, t.TempDir())
}

// TestStandaloneBridgeSymlinkedDir builds from a directory reached through a
// symlink, as every macOS temp dir is (/var -> /private/var). The go command
// resolves its working directory to the real path, so unresolved go.work and
// overlay paths failed there with "not one of the workspace modules".
func TestStandaloneBridgeSymlinkedDir(t *testing.T) {
	if testing.Short() {
		t.Skip("runs the host toolchain")
	}
	alias := filepath.Join(t.TempDir(), "alias")
	if err := os.Symlink(t.TempDir(), alias); err != nil {
		t.Skipf("no symlinks here: %v", err)
	}
	standaloneBridge(t, alias)
}

func standaloneBridge(t *testing.T, dir string) {
	t.Helper()
	gateway := filepath.Join(dir, "box checkout")
	root := filepath.Join(dir, "infer checkout")
	files := map[string]string{
		filepath.Join(root, "go.mod"):                       "module " + current + "\ngo 1.26.0\n",
		filepath.Join(root, "infer.go"):                     "package infer\nconst Name = \"standalone\"\n",
		filepath.Join(gateway, "go.mod"):                    "module example.org/box\ngo 1.26.0\n",
		filepath.Join(gateway, "native.work"):               "go 1.26.0\nuse (\n.\n./infer\n)\n",
		filepath.Join(gateway, "native.work.sum"):           "",
		filepath.Join(gateway, "internal/client/native.go"): "//go:build infer\n\npackage client\nimport \"" + legacy + "\"\nconst Name = infer.Name\n",
		filepath.Join(gateway, "cli/tingly-box/main.go"):    "package main\nimport \"example.org/box/internal/client\"\nfunc main(){print(client.Name)}\n",
	}
	for path, body := range files {
		if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(body), 0600); err != nil {
			t.Fatal(err)
		}
	}
	t.Chdir(root)
	t.Setenv("GOFLAGS", "-buildvcs=false") // Temporary directories have no VCS metadata.
	t.Setenv("GOOS", runtime.GOOS)
	t.Setenv("GOARCH", runtime.GOARCH)
	if err := build(gateway, "box.exe"); err != nil {
		t.Fatal(err)
	}
	got, err := exec.Command(filepath.Join(root, "box.exe")).CombinedOutput()
	if err != nil || string(got) != "standalone" {
		t.Fatal(string(got), err)
	}
	for path, want := range files {
		b, err := os.ReadFile(path)
		if err != nil || string(b) != want {
			t.Fatalf("unexpected change to %s: %v", path, err)
		}
	}
}
