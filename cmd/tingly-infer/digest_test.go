package main

import "testing"

func TestDigestCachePolicy(t *testing.T) {
	dir := t.TempDir()
	cache, err := digestCachePolicy(false, "", false)
	if err != nil {
		t.Fatal(err)
	}
	if cache == nil || cache.Len() != 0 || !cache.TrustsAll() {
		t.Fatalf("default policy: %v", cache)
	}
	if cache, err = digestCachePolicy(true, "", false); err != nil || cache != nil {
		t.Fatalf("strict policy: %v %v", cache, err)
	}
	// An explicitly empty list keeps its old meaning: no reuse.
	if cache, err = digestCachePolicy(false, "", true); err != nil || cache != nil {
		t.Fatalf("empty directory policy: %v %v", cache, err)
	}
	if cache, err = digestCachePolicy(false, dir, true); err != nil || cache == nil || cache.TrustsAll() {
		t.Fatalf("directory policy: %v %v", cache, err)
	}
	if _, err := digestCachePolicy(true, dir, true); err == nil {
		t.Fatal("strict and directory policy were accepted together")
	}
	if _, err := digestCachePolicy(false, dir+"/missing", true); err == nil {
		t.Fatal("missing trusted directory was accepted")
	}
}
