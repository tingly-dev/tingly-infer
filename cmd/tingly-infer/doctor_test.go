package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/catalog"
)

const doctorRevision = "0123456789abcdef0123456789abcdef01234567"

type fakeListener struct{}

func (fakeListener) Accept() (net.Conn, error) { return nil, errors.New("closed") }
func (fakeListener) Close() error              { return nil }
func (fakeListener) Addr() net.Addr            { return fakeAddr{} }

type fakeAddr struct{}

func (fakeAddr) Network() string { return "tcp" }
func (fakeAddr) String() string  { return "127.0.0.1:18199" }

type doctorHarness struct {
	dir       string
	deps      doctorDeps
	out       bytes.Buffer
	listenErr error
}

func newDoctorHarness(t *testing.T, cat *catalog.Catalog) *doctorHarness {
	t.Helper()
	h := &doctorHarness{dir: t.TempDir()}
	h.deps = doctorDeps{
		catalog:    cat,
		diskFree:   func(string) (uint64, uint64, bool) { return 100 << 30, 200 << 30, true },
		hostMemory: func() (uint64, uint64, bool) { return 16 << 30, 8 << 30, true },
		checkLib: func(string) (libCheck, error) {
			return libCheck{ReportedVersion: "1.2.0-dev", ExpectedVersion: "1.2.0-dev", LlamaCPPVersion: "b13368"}, nil
		},
		listen: func(network, addr string) (net.Listener, error) {
			if h.listenErr != nil {
				return nil, h.listenErr
			}
			return fakeListener{}, nil
		},
		goos: "linux", goarch: "amd64", profile: "cpu",
		stdout: &h.out,
	}
	return h
}

func (h *doctorHarness) run(t *testing.T, args ...string) error {
	t.Helper()
	return runDoctorWith(append([]string{"--dir", h.dir}, args...), h.deps)
}

// writeModelConfig writes one model file plus a service.yaml that references it.
func (h *doctorHarness) writeModelConfig(t *testing.T, id string, body []byte, library, port string, image bool) string {
	t.Helper()
	dest := filepath.Join(h.dir, "models", id, "model.gguf")
	if err := os.MkdirAll(filepath.Dir(dest), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(dest, body, 0o644); err != nil {
		t.Fatal(err)
	}
	return h.writeConfig(t, id, body, library, port, image)
}

func (h *doctorHarness) writeConfig(t *testing.T, id string, body []byte, library, port string, image bool) string {
	t.Helper()
	sum := fmt.Sprintf("%x", sha256.Sum256(body))
	var b strings.Builder
	fmt.Fprintf(&b, `apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata:
  name: doctor-test
spec:
  server:
    port: %s
  runtime:
    library: %s
    context: 256
  models:
    - id: %s
`, port, library, id)
	if image {
		fmt.Fprintf(&b, `      image:
        diffusion: models/%s/model.gguf
        source:
          diffusion:
            repo: org/tiny
            revision: %s
            file: tiny.gguf
            sha256: %s
            size: %d
`, id, doctorRevision, sum, len(body))
	} else {
		fmt.Fprintf(&b, `      path: models/%s/model.gguf
      source:
        repo: org/tiny
        revision: %s
        file: tiny.gguf
        sha256: %s
        size: %d
`, id, doctorRevision, sum, len(body))
	}
	path := filepath.Join(h.dir, "service.yaml")
	if err := os.WriteFile(path, []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestDoctorOK(t *testing.T) {
	body := []byte("model")
	cat := testCatalog("tiny", catalog.HardwareCPU, body)
	h := newDoctorHarness(t, cat)
	h.writeModelConfig(t, "tiny", body, "none", "18199", false)
	if err := h.run(t); err != nil {
		t.Fatalf("doctor returned %v:\n%s", err, h.out.String())
	}
	if !strings.Contains(h.out.String(), "doctor: ok") {
		t.Fatalf("unexpected report:\n%s", h.out.String())
	}
}

func TestDoctorDigestWithoutSourceSize(t *testing.T) {
	body := []byte("model")
	cat := testCatalog("tiny", catalog.HardwareCPU, body)
	h := newDoctorHarness(t, cat)
	cfg := h.writeModelConfig(t, "tiny", body, "none", "18199", false)
	// source.size is optional; without it doctor must hash the whole file
	// instead of demanding a zero-byte file.
	data, err := os.ReadFile(cfg)
	if err != nil {
		t.Fatal(err)
	}
	withoutSize := strings.Replace(string(data), fmt.Sprintf("        size: %d\n", len(body)), "", 1)
	if withoutSize == string(data) {
		t.Fatal("test config did not contain source.size")
	}
	if err := os.WriteFile(cfg, []byte(withoutSize), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := h.run(t); err != nil {
		t.Fatalf("doctor rejected a valid config without source.size: %v\n%s", err, h.out.String())
	}
	if !strings.Contains(h.out.String(), "sha256 verified") {
		t.Fatalf("digest was not verified:\n%s", h.out.String())
	}
}

func TestDoctorMissingModelIsError(t *testing.T) {
	body := []byte("model")
	cat := testCatalog("tiny", catalog.HardwareCPU, body)
	h := newDoctorHarness(t, cat)
	// Write the config but not the model file.
	h.writeConfig(t, "tiny", body, "none", "18199", false)
	err := h.run(t)
	var status exitStatus
	if err == nil || !asExitStatus(err, &status) {
		t.Fatalf("expected exitStatus, got %v", err)
	}
	out := h.out.String()
	if !strings.Contains(out, "ERROR") || !strings.Contains(out, "doctor: FAILED") {
		t.Fatalf("unexpected report:\n%s", out)
	}
	if !strings.Contains(out, "setup") && !strings.Contains(out, "pull") {
		t.Fatalf("missing remedy:\n%s", out)
	}
}

func TestDoctorDigestMismatchIsError(t *testing.T) {
	body := []byte("expected")
	cat := testCatalog("tiny", catalog.HardwareCPU, body)
	h := newDoctorHarness(t, cat)
	cfg := h.writeModelConfig(t, "tiny", body, "none", "18199", false)
	if err := os.WriteFile(filepath.Join(filepath.Dir(cfg), "models", "tiny", "model.gguf"), []byte("tampered"), 0o644); err != nil {
		t.Fatal(err)
	}
	err := h.run(t)
	var status exitStatus
	if err == nil || !asExitStatus(err, &status) {
		t.Fatalf("expected exitStatus, got %v", err)
	}
	if !strings.Contains(h.out.String(), "sha256") {
		t.Fatalf("unexpected report:\n%s", h.out.String())
	}
}

func TestDoctorVersionMismatchIsError(t *testing.T) {
	body := []byte("model")
	cat := testCatalog("tiny", catalog.HardwareCPU, body)
	h := newDoctorHarness(t, cat)
	lib := t.TempDir()
	h.writeModelConfig(t, "tiny", body, lib, "18199", false)
	h.deps.checkLib = func(string) (libCheck, error) {
		return libCheck{ReportedVersion: "0.9.0", ExpectedVersion: "1.2.0-dev", LlamaCPPVersion: "b13368"}, nil
	}
	err := h.run(t)
	var status exitStatus
	if err == nil || !asExitStatus(err, &status) {
		t.Fatalf("expected exitStatus, got %v", err)
	}
	if !strings.Contains(h.out.String(), "expects") {
		t.Fatalf("unexpected report:\n%s", h.out.String())
	}
}

func TestDoctorBuildMismatchIsError(t *testing.T) {
	body := []byte("model")
	cat := testCatalog("tiny", catalog.HardwareCPU, body)
	h := newDoctorHarness(t, cat)
	lib := t.TempDir()
	h.writeModelConfig(t, "tiny", body, lib, "18199", false)
	h.deps.checkLib = func(string) (libCheck, error) {
		return libCheck{ReportedVersion: "1.2.0-dev", ExpectedVersion: "1.2.0-dev", LlamaCPPVersion: "b99999"}, nil
	}
	err := h.run(t)
	var status exitStatus
	if err == nil || !asExitStatus(err, &status) {
		t.Fatalf("expected exitStatus, got %v", err)
	}
	if !strings.Contains(h.out.String(), "b99999") {
		t.Fatalf("unexpected report:\n%s", h.out.String())
	}
}

func TestDoctorWarningsKeepExitZero(t *testing.T) {
	body := []byte("model")
	cat := testCatalog("tiny", catalog.HardwareGPU, body)
	h := newDoctorHarness(t, cat)
	h.writeModelConfig(t, "tiny", body, "none", "18199", false)
	h.listenErr = errors.New("address already in use")
	if err := h.run(t); err != nil {
		t.Fatalf("warnings must keep exit 0, got %v:\n%s", err, h.out.String())
	}
	out := h.out.String()
	if !strings.Contains(out, "ok with warnings") || !strings.Contains(out, "WARN") {
		t.Fatalf("unexpected report:\n%s", out)
	}
}

func TestDoctorJSON(t *testing.T) {
	body := []byte("model")
	cat := testCatalog("tiny", catalog.HardwareCPU, body)
	h := newDoctorHarness(t, cat)
	h.writeModelConfig(t, "tiny", body, "none", "18199", false)
	if err := h.run(t, "--json"); err != nil {
		t.Fatalf("doctor returned %v:\n%s", err, h.out.String())
	}
	var report doctorReport
	if err := json.Unmarshal(h.out.Bytes(), &report); err != nil {
		t.Fatalf("invalid JSON: %v\n%s", err, h.out.String())
	}
	if !report.OK || report.Errors != 0 || len(report.Checks) == 0 {
		t.Fatalf("report = %+v", report)
	}
}

func TestDoctorNoConfigWarnsButSucceeds(t *testing.T) {
	cat := testCatalog("tiny", catalog.HardwareCPU, []byte("model"))
	h := newDoctorHarness(t, cat)
	if err := h.run(t); err != nil {
		t.Fatalf("doctor returned %v:\n%s", err, h.out.String())
	}
	out := h.out.String()
	if !strings.Contains(out, "no service.yaml") || !strings.Contains(out, "ok with warnings") {
		t.Fatalf("unexpected report:\n%s", out)
	}
}

func TestDoctorDiskInsufficientIsError(t *testing.T) {
	body := []byte("model-bytes")
	cat := testCatalog("tiny", catalog.HardwareCPU, body)
	h := newDoctorHarness(t, cat)
	h.writeModelConfig(t, "tiny", body, "none", "18199", false)
	h.deps.diskFree = func(string) (uint64, uint64, bool) { return 1, 100, true }
	err := h.run(t)
	var status exitStatus
	if err == nil || !asExitStatus(err, &status) {
		t.Fatalf("expected exitStatus, got %v", err)
	}
	if !strings.Contains(h.out.String(), "disk") {
		t.Fatalf("unexpected report:\n%s", h.out.String())
	}
}

func TestDoctorMemoryOverTotalIsError(t *testing.T) {
	body := []byte("image-bytes")
	cat := testCatalog("sd-tiny", catalog.HardwareImage, body)
	h := newDoctorHarness(t, cat)
	h.writeModelConfig(t, "sd-tiny", body, "none", "18199", true)
	h.deps.hostMemory = func() (uint64, uint64, bool) { return 1 << 20, 1 << 20, true }
	err := h.run(t)
	var status exitStatus
	if err == nil || !asExitStatus(err, &status) {
		t.Fatalf("expected exitStatus, got %v:\n%s", err, h.out.String())
	}
	if !strings.Contains(h.out.String(), "memory") {
		t.Fatalf("unexpected report:\n%s", h.out.String())
	}
}

func TestDoctorConfiguredLibraryMissingIsError(t *testing.T) {
	body := []byte("model")
	cat := testCatalog("tiny", catalog.HardwareCPU, body)
	h := newDoctorHarness(t, cat)
	h.writeModelConfig(t, "tiny", body, "/nonexistent/lib", "18199", false)
	err := h.run(t)
	var status exitStatus
	if err == nil || !asExitStatus(err, &status) {
		t.Fatalf("expected exitStatus, got %v", err)
	}
	if !strings.Contains(h.out.String(), "not installed") {
		t.Fatalf("unexpected report:\n%s", h.out.String())
	}
}

// A speech model charges its ggml file plus whisper.cpp's state buffers.
func TestDoctorSpeechMemory(t *testing.T) {
	path := filepath.Join(t.TempDir(), "ggml.bin")
	if err := os.WriteFile(path, make([]byte, 64<<20), 0o644); err != nil {
		t.Fatal(err)
	}
	dep := &deployment{
		configs: []infer.ModelConfig{{ID: "whisper", Speech: &infer.SpeechModel{Path: path}}},
		svc:     &serviceSettings{},
	}
	need, counted := estimateMemoryBytes(dep)
	if counted != 1 || need < 64<<20+speechWorkerOverheadBytes {
		t.Fatalf("need %d counted %d", need, counted)
	}
}

// TestDoctorMemoryCapsAtMaxLoaded proves doctor sizes the resident set, not
// every declared model: with maxLoaded=1 only the largest instance counts.
func TestDoctorMemoryCapsAtMaxLoaded(t *testing.T) {
	paths := make([]string, 2)
	for i := range paths {
		paths[i] = filepath.Join(t.TempDir(), fmt.Sprintf("image-%d.gguf", i))
		if err := os.WriteFile(paths[i], []byte("image"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	configs := []infer.ModelConfig{
		{Image: &infer.ImageModel{Diffusion: paths[0]}},
		{Image: &infer.ImageModel{Diffusion: paths[1]}},
	}
	one, countedOne := estimateMemoryBytes(&deployment{configs: configs, svc: &serviceSettings{maxLoaded: 1}})
	all, countedAll := estimateMemoryBytes(&deployment{configs: configs, svc: &serviceSettings{maxLoaded: 0}})
	if countedOne != 1 || countedAll != 2 {
		t.Fatalf("counted = %d with maxLoaded=1, %d without", countedOne, countedAll)
	}
	if one == 0 || one >= all {
		t.Fatalf("need with maxLoaded=1 = %d, all = %d", one, all)
	}
}

func TestDoctorRAMGuidance(t *testing.T) {
	body := []byte("model")
	for _, tc := range []struct {
		name        string
		min, rec    int
		total, free uint64
		known       bool
		wantStatus  string
		wantDetail  []string
		wantErr     bool
	}{
		{"ok", 4, 8, 16 << 30, 8 << 30, true, "OK", []string{"tiny needs about 4 GiB RAM (8 GiB recommended)", "you have 16 total, 8 available"}, false},
		{"tight total", 4, 8, 6 << 30, 6 << 30, true, "WARN", []string{"you have 6 total, 6 available", "(tight)"}, false},
		{"tight available", 4, 8, 16 << 30, 2 << 30, true, "WARN", []string{"you have 16 total, 2 available", "(tight)"}, false},
		{"below minimum", 4, 8, 3 << 30, 3 << 30, true, "ERROR", []string{"you have 3 total", "below minimum"}, true},
		{"unknown host", 4, 8, 0, 0, false, "INFO", []string{"host memory unknown"}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cat := testCatalog("tiny", catalog.HardwareCPU, body)
			cat.Models[0].MinRAMGiB = tc.min
			cat.Models[0].RecommendedRAMGiB = tc.rec
			h := newDoctorHarness(t, cat)
			h.writeModelConfig(t, "tiny", body, "none", "18199", false)
			h.deps.hostMemory = func() (uint64, uint64, bool) { return tc.total, tc.free, tc.known }
			err := h.run(t)
			if tc.wantErr {
				var status exitStatus
				if err == nil || !asExitStatus(err, &status) || int(status) != 1 {
					t.Fatalf("expected exit 1, got %v", err)
				}
			} else if err != nil {
				t.Fatalf("doctor returned %v:\n%s", err, h.out.String())
			}
			out := h.out.String()
			if !hasCheck(out, tc.wantStatus, "ram") {
				t.Fatalf("missing %s ram check:\n%s", tc.wantStatus, out)
			}
			for _, want := range tc.wantDetail {
				if !strings.Contains(out, want) {
					t.Errorf("missing %q in ram detail:\n%s", want, out)
				}
			}
		})
	}
}

func hasCheck(out, status, name string) bool {
	for _, line := range strings.Split(out, "\n") {
		fields := strings.Fields(line)
		if len(fields) >= 3 && fields[0] == status && fields[1] == name {
			return true
		}
	}
	return false
}
