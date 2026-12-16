package main

import (
	"path/filepath"
	"reflect"
	"testing"
)

func TestWriteAndLoadManifest(t *testing.T) {
	m := &symManifest{Pin: "b1", Libraries: map[string]symSet{
		"llama": {Required: []string{"a"}, Optional: []string{}},
	}}
	path := filepath.Join(t.TempDir(), "nested", "symbols.json")
	if err := writeManifest(path, m); err != nil {
		t.Fatal(err)
	}
	got, err := loadManifest(path)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(m, got) {
		t.Fatalf("roundtrip %+v != %+v", m, got)
	}
}

func TestUninspectedLibraryIsABlocker(t *testing.T) {
	blockers, caveats := symbolVerdict([]symbolDiff{{Library: "mtmd", LoadError: "libmtmd.so: no such file"}})
	if len(blockers) != 1 || len(caveats) != 0 {
		t.Fatalf("blockers=%v caveats=%v", blockers, caveats)
	}
}
