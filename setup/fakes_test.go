package setup

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/tingly-dev/tingly-infer/catalog"
)

const testRevision = "0123456789abcdef0123456789abcdef01234567"

// fakeHF serves the minimal Hugging Face Hub API hfcache uses. It supports
// LFS metadata, Range resume and an optional pause on the first resolve of a
// path so a test can cancel mid-download and resume.
type fakeHF struct {
	repo, sha string
	files     map[string][]byte
	wrong     map[string][]byte // bytes served instead of files[name]
	hits      atomic.Int64

	mu     sync.Mutex
	calls  map[string]int
	pause  map[string]chan struct{}
	ranges []string
}

func newFakeHF(t *testing.T, files map[string][]byte) *fakeHF {
	t.Helper()
	h := &fakeHF{
		repo: "org/tiny", sha: testRevision, files: files,
		calls: map[string]int{}, pause: map[string]chan struct{}{},
	}
	return h
}

func (h *fakeHF) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	h.hits.Add(1)
	prefix := "/" + h.repo + "/"
	switch {
	case strings.HasPrefix(r.URL.Path, "/api/models/"+h.repo+"/revision/"):
		_ = json.NewEncoder(w).Encode(map[string]string{"sha": h.sha})
	case strings.HasPrefix(r.URL.Path, "/api/models/"+h.repo+"/tree/"):
		out := make([]map[string]any, 0, len(h.files))
		for name, body := range h.files {
			sum := sha256.Sum256(body)
			out = append(out, map[string]any{
				"type": "file", "path": name, "size": len(body),
				"lfs": map[string]any{"oid": hex.EncodeToString(sum[:]), "size": len(body)},
			})
		}
		_ = json.NewEncoder(w).Encode(out)
	case strings.HasPrefix(r.URL.Path, prefix+"resolve/"+h.sha+"/"):
		name := strings.TrimPrefix(r.URL.Path, prefix+"resolve/"+h.sha+"/")
		body, ok := h.files[name]
		if !ok {
			http.NotFound(w, r)
			return
		}
		if wb, ok := h.wrong[name]; ok {
			body = wb
		}
		rng := r.Header.Get("Range")
		h.mu.Lock()
		if rng != "" {
			h.ranges = append(h.ranges, rng)
		}
		h.calls[name]++
		call := h.calls[name]
		ch := h.pause[name]
		h.mu.Unlock()

		start := 0
		if strings.HasPrefix(rng, "bytes=") {
			start, _ = strconv.Atoi(strings.TrimSuffix(strings.TrimPrefix(rng, "bytes="), "-"))
			if start > len(body) {
				http.Error(w, "range", http.StatusRequestedRangeNotSatisfiable)
				return
			}
		}
		out := body[start:]
		w.Header().Set("Content-Length", strconv.Itoa(len(out)))
		if start > 0 {
			w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", start, len(body)-1, len(body)))
			w.WriteHeader(http.StatusPartialContent)
		} else {
			w.WriteHeader(http.StatusOK)
		}
		if ch != nil && call == 1 && start == 0 {
			half := len(out) / 2
			_, _ = w.Write(out[:half])
			if f, ok := w.(http.Flusher); ok {
				f.Flush()
			}
			select {
			case <-r.Context().Done():
				return
			case <-ch:
				_, _ = w.Write(out[half:])
			}
			return
		}
		_, _ = w.Write(out)
	}
}

func oneFileCatalog(name string, hw catalog.Hardware, body []byte) *catalog.Catalog {
	sum := fmt.Sprintf("%x", sha256.Sum256(body))
	role := catalog.RoleWeights
	if hw == catalog.HardwareImage {
		role = catalog.RoleDiffusion
	}
	return &catalog.Catalog{
		Version: 1, Default: name,
		Models: []catalog.Model{{
			Name: name, Title: "Test model", License: "MIT", Hardware: hw,
			MinRAMGiB: 1, RecommendedRAMGiB: 2,
			Files: []catalog.File{{
				Role: role, Repo: "org/tiny", Revision: testRevision,
				Path: "tiny.gguf", Size: int64(len(body)), SHA256: sum, Dest: "model.gguf",
			}},
		}},
	}
}

func hostLinuxCPU() Host {
	return Host{GOOS: "linux", GOARCH: "amd64", Profile: "cpu", TotalRAM: 16 << 30, AvailableRAM: 8 << 30, RAMKnown: true}
}

func shaHex(b []byte) string { return fmt.Sprintf("%x", sha256.Sum256(b)) }

// llamaArchive builds a tiny tar.gz accepted by llamapack.Extract.
func llamaArchive(t *testing.T, files map[string]string) []byte {
	t.Helper()
	var buf bytes.Buffer
	gz := gzip.NewWriter(&buf)
	tw := tar.NewWriter(gz)
	for name, body := range files {
		if err := tw.WriteHeader(&tar.Header{Name: "pack/" + name, Mode: 0o644, Size: int64(len(body)), Typeflag: tar.TypeReg}); err != nil {
			t.Fatal(err)
		}
		if _, err := tw.Write([]byte(body)); err != nil {
			t.Fatal(err)
		}
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := gz.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

// hfCacheDir returns a fresh isolated hub cache path.
func hfCacheDir(t *testing.T) string {
	t.Helper()
	return t.TempDir()
}
