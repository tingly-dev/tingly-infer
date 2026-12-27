package gguf

// Equivalence with the aikit GGUF reader this package replaces. Delete this
// file together with the aikit module requirement (workstream G).

import (
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	aikit "github.com/townsendmerino/aikit/v2/gguf"
)

// TestAikitEquivalenceSynthetic compares both readers on the synthetic
// header covering every value type, nested arrays and the tensor table.
func TestAikitEquivalenceSynthetic(t *testing.T) {
	ts := sampleTensors()[:4] // aikit cannot size the unknown type
	raw := build(sampleKVs(), ts, 4096)
	compareAikit(t, "synthetic", raw, nil)
}

// TestAikitEquivalenceFiles compares both readers on real checkpoints named
// by TINGLY_GGUF_FILES (a list of .gguf files or directories, separated by
// the OS path-list separator).
func TestAikitEquivalenceFiles(t *testing.T) {
	list := os.Getenv("TINGLY_GGUF_FILES")
	if list == "" {
		t.Skip("set TINGLY_GGUF_FILES to compare real checkpoints")
	}
	var files []string
	for _, p := range filepath.SplitList(list) {
		st, err := os.Stat(p)
		if err != nil {
			t.Fatal(err)
		}
		if !st.IsDir() {
			files = append(files, p)
			continue
		}
		_ = filepath.WalkDir(p, func(path string, d os.DirEntry, err error) error {
			if err == nil && !d.IsDir() && strings.HasSuffix(path, ".gguf") {
				files = append(files, path)
			}
			return nil
		})
	}
	for _, path := range files {
		t.Run(filepath.Base(path), func(t *testing.T) {
			ours, err := Open(path, Options{})
			if err != nil {
				t.Fatalf("ours: %v", err)
			}
			theirs, err := aikit.OpenGGUFMmap(path)
			if err != nil {
				t.Fatalf("aikit: %v", err)
			}
			defer theirs.Close()
			compareFiles(t, ours, theirs)
			// Independent of aikit: llama.cpp lays tensors out back to back,
			// each padded to the alignment, ending at the end of the file.
			st, _ := os.Stat(path)
			end := ours.DataOffset
			types := map[string]int{}
			for _, ti := range ours.Tensors {
				n, ok := ti.Bytes()
				if !ok || ours.DataOffset+ti.Offset != end {
					t.Fatalf("%q (%s): offset %d, expected %d (size %d, %v)", ti.Name, ti.Type, ti.Offset, end-ours.DataOffset, n, ok)
				}
				end += (n + ours.Alignment - 1) / ours.Alignment * ours.Alignment
				types[ti.Type.String()]++
			}
			if end < uint64(st.Size()) || end-uint64(st.Size()) >= ours.Alignment {
				t.Errorf("tensor data ends at %d, file is %d bytes", end, st.Size())
			}
			t.Logf("%d keys, %d tensors %v, header %d B", len(ours.Keys), len(ours.Tensors), types, ours.HeaderSize)
		})
	}
}

func compareAikit(t *testing.T, name string, raw []byte, _ any) {
	t.Helper()
	ours, err := Parse(raw)
	if err != nil {
		t.Fatalf("%s: ours: %v", name, err)
	}
	theirs, err := aikit.OpenGGUFBytes(raw)
	if err != nil {
		t.Fatalf("%s: aikit: %v", name, err)
	}
	compareFiles(t, ours, theirs)
}

func compareFiles(t *testing.T, ours *File, theirs *aikit.GGUFFile) {
	t.Helper()
	if len(ours.Metadata) != len(theirs.Metadata) {
		t.Errorf("metadata keys: %d vs aikit %d", len(ours.Metadata), len(theirs.Metadata))
	}
	for k, v := range theirs.Metadata {
		got, ok := ours.Metadata[k]
		if !ok {
			t.Errorf("missing key %q", k)
			continue
		}
		if !sameValue(got, v) {
			t.Errorf("%q: %#v vs aikit %#v", k, short(got), short(v))
		}
		if s, ok := theirs.Str(k); ok {
			if g, _ := ours.String(k); g != s {
				t.Errorf("String(%q) differs", k)
			}
		}
		if u, ok := theirs.Uint(k); ok {
			g, gok := ours.Uint(k)
			// aikit wraps negative signed values; ours rejects them.
			if neg, _ := ours.Int(k); (gok || neg >= 0) && g != u {
				t.Errorf("Uint(%q) = %d, %v vs aikit %d", k, g, gok, u)
			}
		}
	}
	names := theirs.Names()
	if len(names) != len(ours.Tensors) {
		t.Errorf("tensors: %d vs aikit %d", len(ours.Tensors), len(names))
	}
	sized := 0
	for _, n := range names {
		ti, ok := ours.Tensor(n)
		if !ok || !theirs.Has(n) {
			t.Errorf("missing tensor %q", n)
			continue
		}
		dims, _ := theirs.Dims(n)
		want := make([]uint64, len(dims))
		for i, d := range dims {
			want[i] = uint64(d)
		}
		if !slices.Equal(ti.Dims, want) {
			t.Errorf("%q dims %v vs aikit %v", n, ti.Dims, want)
		}
		if size, ok := theirs.TensorBytes(n); ok {
			sized++
			if got, gok := ti.Bytes(); !gok || got != uint64(size) {
				t.Errorf("%q (%s) bytes %d, %v vs aikit %d", n, ti.Type, got, gok, size)
			}
		} else if got, gok := ti.Bytes(); gok {
			t.Logf("%q (%s): ours sizes %d B, aikit cannot", n, ti.Type, got)
		}
	}
	if sized == 0 && len(names) > 0 {
		t.Error("aikit sized no tensor; comparison is empty")
	}
}

// sameValue compares our typed value with aikit's ([]any for every array).
func sameValue(ours, theirs any) bool {
	arr, isArr := theirs.([]any)
	if !isArr {
		return reflect.DeepEqual(ours, theirs) || ours != ours && theirs != theirs // NaN
	}
	rv := reflect.ValueOf(ours)
	if rv.Kind() != reflect.Slice || rv.Len() != len(arr) {
		return false
	}
	for i := range arr {
		if !sameValue(rv.Index(i).Interface(), arr[i]) {
			return false
		}
	}
	return true
}

func short(v any) any {
	if rv := reflect.ValueOf(v); rv.Kind() == reflect.Slice && rv.Len() > 8 {
		return rv.Slice(0, 8).Interface()
	}
	return v
}
