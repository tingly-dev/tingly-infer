package llamapack

import (
	"archive/tar"
	"compress/gzip"
	"os"
	"path/filepath"
	"testing"
)

func TestExtractRejectsTraversal(t *testing.T) {
	if err := WriteFile(t.TempDir(), "../outside.so", nil); err == nil {
		t.Fatal("accepted traversal")
	}
	if err := WriteFile(t.TempDir(), "nested/lib.so", nil); err == nil {
		t.Fatal("accepted nested name")
	}
}

func TestExtractFlatRuntimeFiles(t *testing.T) {
	path := filepath.Join(t.TempDir(), "pack.tar.gz")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	gz := gzip.NewWriter(f)
	w := tar.NewWriter(gz)
	for _, h := range []tar.Header{
		{Name: "pack/libllama.so", Typeflag: tar.TypeSymlink, Linkname: "libllama.so.1"},
		{Name: "pack/libllama.so.1", Typeflag: tar.TypeReg, Size: 1},
		{Name: "pack/llama-cli", Typeflag: tar.TypeReg, Size: 1},
		{Name: "pack/LICENSE", Typeflag: tar.TypeReg, Size: 1},
	} {
		if err := w.WriteHeader(&h); err != nil {
			t.Fatal(err)
		}
		if h.Typeflag == tar.TypeReg {
			if _, err := w.Write([]byte("x")); err != nil {
				t.Fatal(err)
			}
		}
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	if err := gz.Close(); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	if err := Extract(path, dir); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"libllama.so", "libllama.so.1", "LICENSE"} {
		if _, err := os.Stat(filepath.Join(dir, name)); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
	}
	if _, err := os.Stat(filepath.Join(dir, "llama-cli")); !os.IsNotExist(err) {
		t.Fatal("kept an executable")
	}
}
