package gguf

// Real checkpoints. (The equivalence tests against aikit's reader, which this
// package replaced, were removed with the aikit requirement.)

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/testassets"
)

// TestRealFiles parses real checkpoints named by TINGLY_GGUF_FILES (a list of .gguf files or directories, separated by
// the OS path-list separator).
func TestRealFiles(t *testing.T) {
	list := testassets.Getenv("TINGLY_GGUF_FILES")
	if list == "" {
		testassets.Skip(t, "set TINGLY_GGUF_FILES to parse real checkpoints")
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
			// llama.cpp lays tensors out back to back,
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
