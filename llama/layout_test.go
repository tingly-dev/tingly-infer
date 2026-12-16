package llama

import (
	"reflect"
	"testing"
)

// TestGeneratedLayouts verifies that the Go compiler lays out each generated
// mirror exactly like the manifest layout engine computed from the C headers.
// The C side cannot be checked at run time, so this is the closest guard.
func TestGeneratedLayouts(t *testing.T) {
	if len(layoutChecks) == 0 {
		t.Fatal("no generated layout checks")
	}
	for _, lc := range layoutChecks {
		t.Run(lc.CName, func(t *testing.T) {
			rt := reflect.TypeOf(lc.GoValue)
			if got := uintptr(rt.Size()); got != lc.Size {
				t.Fatalf("size = %d, manifest says %d", got, lc.Size)
			}
			for _, f := range lc.Fields {
				sf, ok := rt.FieldByName(f.GoName)
				if !ok {
					t.Fatalf("field %q missing from %s", f.GoName, rt.Name())
				}
				if uintptr(sf.Offset) != f.Offset {
					t.Errorf("field %s offset = %d, manifest says %d", f.GoName, sf.Offset, f.Offset)
				}
				if got := uintptr(sf.Type.Size()); got != f.Size {
					t.Errorf("field %s size = %d, manifest says %d", f.GoName, got, f.Size)
				}
			}
		})
	}
}

func TestSurfaceTables(t *testing.T) {
	if len(symbolNames) == 0 {
		t.Fatal("empty symbol table")
	}
	names := append(append([]string(nil), symbolNames...), mtmdSymbolNames...)
	if len(symbolSignatures) != len(names) {
		t.Fatalf("%d signatures for %d symbols", len(symbolSignatures), len(names))
	}
	for _, name := range names {
		if symbolSignatures[name] == "" {
			t.Errorf("symbol %s has no recorded signature", name)
		}
	}
	if LlamaCPPVersion == "" || LibraryVersion == "" {
		t.Fatal("missing pinned version constants")
	}
}
