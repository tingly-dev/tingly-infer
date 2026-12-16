package main

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
)

func TestDigestCachePolicy(t *testing.T) {
	dir := t.TempDir()
	cache, err := digestCachePolicy(false, "", false, "")
	if err != nil {
		t.Fatal(err)
	}
	if cache == nil || cache.Len() != 0 || !cache.TrustsAll() {
		t.Fatalf("default policy: %v", cache)
	}
	if cache, err = digestCachePolicy(true, "", false, ""); err != nil || cache != nil {
		t.Fatalf("strict policy: %v %v", cache, err)
	}
	// An explicitly empty list keeps its old meaning: no reuse.
	if cache, err = digestCachePolicy(false, "", true, ""); err != nil || cache != nil {
		t.Fatalf("empty directory policy: %v %v", cache, err)
	}
	if cache, err = digestCachePolicy(false, dir, true, ""); err != nil || cache == nil || cache.TrustsAll() {
		t.Fatalf("directory policy: %v %v", cache, err)
	}
	if _, err := digestCachePolicy(true, dir, true, ""); err == nil {
		t.Fatal("strict and directory policy were accepted together")
	}
	if _, err := digestCachePolicy(false, dir+"/missing", true, ""); err == nil {
		t.Fatal("missing trusted directory was accepted")
	}
}

func TestDigestCacheFilePolicy(t *testing.T) {
	dir := t.TempDir()
	file := filepath.Join(dir, "digests.json")
	cache, err := digestCachePolicy(false, "", false, file)
	if err != nil || cache == nil || !cache.PersistentEnabled() {
		t.Fatalf("persistent policy: %v %v", cache, err)
	}
	// Strict mode ignores the file: it must not be created or populated.
	cache, err = digestCachePolicy(true, "", false, file)
	if err != nil || cache != nil {
		t.Fatalf("strict policy accepted a cache file: %v %v", cache, err)
	}
	if _, err := os.Stat(file); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("strict policy wrote %s", file)
	}
	// A missing parent or symlink is refused at startup.
	if _, err := digestCachePolicy(false, "", false, filepath.Join(dir, "missing", "cache.json")); err == nil {
		t.Fatal("missing parent was accepted")
	}
	link := filepath.Join(dir, "link.json")
	if err := os.Symlink(file, link); err != nil {
		t.Fatal(err)
	}
	if _, err := digestCachePolicy(false, "", false, link); err == nil {
		t.Fatal("symlinked cache file was accepted")
	}
}
