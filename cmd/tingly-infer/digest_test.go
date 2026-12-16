package main

import "testing"

func TestDigestCachePolicy(t *testing.T) {
	dir := t.TempDir()
	cache, err := digestCachePolicy(false, "")
	if err != nil {
		t.Fatal(err)
	}
	if cache == nil || cache.Len() != 0 {
		t.Fatalf("default policy: %v", cache)
	}
	if cache, err = digestCachePolicy(true, ""); err != nil || cache != nil {
		t.Fatalf("strict policy: %v %v", cache, err)
	}
	if cache, err = digestCachePolicy(false, dir); err != nil || cache == nil {
		t.Fatalf("directory policy: %v %v", cache, err)
	}
	if _, err := digestCachePolicy(true, dir); err == nil {
		t.Fatal("strict and directory policy were accepted together")
	}
	if _, err := digestCachePolicy(false, dir+"/missing"); err == nil {
		t.Fatal("missing trusted directory was accepted")
	}
}
