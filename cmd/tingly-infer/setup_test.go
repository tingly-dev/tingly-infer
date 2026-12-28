package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/catalog"
	"github.com/tingly-dev/tingly-infer/internal/llamapack"
	"github.com/tingly-dev/tingly-infer/internal/modelfetch/hubtest"
	"github.com/tingly-dev/tingly-infer/internal/sdcpppack"
	"github.com/tingly-dev/tingly-infer/internal/whisperpack"
	"github.com/tingly-dev/tingly-infer/setup"
)

const setupTestRevision = "0123456789abcdef0123456789abcdef01234567"

// testCatalog builds a one-model catalog over body so the whole setup flow can
// run against an in-memory hub.
func testCatalog(name string, hardware catalog.Hardware, body []byte) *catalog.Catalog {
	sum := fmt.Sprintf("%x", sha256.Sum256(body))
	role := catalog.RoleWeights
	if hardware == catalog.HardwareImage {
		role = catalog.RoleDiffusion
	}
	return &catalog.Catalog{
		Version: 1, Default: name,
		Models: []catalog.Model{{
			Name: name, Title: "Test model", License: "MIT", Hardware: hardware,
			MinRAMGiB: 1, RecommendedRAMGiB: 2,
			Files: []catalog.File{{
				Role: role, Repo: "org/tiny", Revision: setupTestRevision,
				Path: "tiny.gguf", Size: int64(len(body)), SHA256: sum, Dest: "model.gguf",
			}},
		}},
	}
}

// isolateHF points every cache root at temp directories so a real cached model
// can never satisfy the fake hub.
func isolateHF(t *testing.T) {
	t.Helper()
	base := t.TempDir()
	for _, name := range []string{"HF_HUB_CACHE", "HF_HOME", "XDG_CACHE_HOME", "HOME"} {
		t.Setenv(name, filepath.Join(base, strings.ToLower(name)))
	}
}

type setupHarness struct {
	dir       string
	model     *catalog.Model
	deps      setupDeps
	out       bytes.Buffer
	hub       *hubtest.Hub
	server    *httptest.Server
	installs  int
	fetches   int
	planCalls int
}

func newSetupHarness(t *testing.T, cat *catalog.Catalog, body []byte) *setupHarness {
	t.Helper()
	isolateHF(t)
	h := &setupHarness{dir: t.TempDir(), model: &cat.Models[0], hub: hubtest.New("org/tiny", map[string]string{"tiny.gguf": string(body)})}
	h.server = httptest.NewServer(h.hub)
	t.Cleanup(h.server.Close)
	h.deps = setupDeps{
		catalog: cat,
		ensure: func(ctx context.Context, plan *setup.ModelPlan, opts setup.Options) (*setup.Result, error) {
			res, err := setup.Ensure(ctx, plan, opts)
			if err != nil {
				return nil, err
			}
			for _, f := range res.Files {
				if f.State == setup.StateFetched {
					h.fetches++
				}
			}
			for _, rt := range res.Runtimes {
				if rt.State == setup.StateInstalled {
					h.installs++
				}
			}
			return res, nil
		},
		plan: func(_ string, w io.Writer) error {
			h.planCalls++
			fmt.Fprintln(w, "plan: test")
			return nil
		},
		hostMemory: func() (uint64, uint64, bool) { return 16 << 30, 8 << 30, true },
		goos:       "linux", goarch: "amd64", profile: "cpu",
		stdout: &h.out, stdin: strings.NewReader("y\n"), isTTY: func() bool { return false },
	}
	return h
}

// seedRuntime writes a sealed fake runtime under the harness install root so
// Ensure reports it present without touching the network.
func (h *setupHarness) seedRuntime(t *testing.T) string {
	t.Helper()
	const target = "linux-amd64-cpu"
	var dir string
	var seal func() error
	switch h.model.Hardware {
	case catalog.HardwareSpeech:
		dir = filepath.Join(h.dir, "lib", "whisper", whisperpack.Version, target)
		seal = func() error {
			for name, body := range map[string]string{"libwhisper.so": "w", "libggml.so": "g"} {
				if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
					return err
				}
			}
			return whisperpack.Seal(dir, target)
		}
	case catalog.HardwareImage:
		dir = filepath.Join(h.dir, "lib", "sdcpp", sdcpppack.Version, target)
		seal = func() error {
			if err := os.WriteFile(filepath.Join(dir, "libstable-diffusion.so"), []byte("sd"), 0o644); err != nil {
				return err
			}
			return sdcpppack.Seal(dir, target)
		}
	default:
		dir = filepath.Join(h.dir, "lib", llamapack.Version, target)
		seal = func() error {
			if err := os.WriteFile(filepath.Join(dir, "libllama.so"), []byte("llama"), 0o644); err != nil {
				return err
			}
			return llamapack.Seal(dir, target)
		}
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := seal(); err != nil {
		t.Fatal(err)
	}
	return dir
}

func (h *setupHarness) run(t *testing.T, args ...string) error {
	t.Helper()
	args = append([]string{"--dir", h.dir, "--endpoint", h.server.URL, "--yes"}, args...)
	return runSetupWith(args, h.deps)
}

func TestSetupDownloadsAndIsIdempotent(t *testing.T) {
	body := []byte("tiny-model-bytes")
	h := newSetupHarness(t, testCatalog("tiny", catalog.HardwareCPU, body), body)
	runtimeDir := h.seedRuntime(t)
	if err := h.run(t, "--model", "tiny"); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(h.out.String(), "runtime: present "+runtimeDir) {
		t.Fatalf("runtime not reported present:\n%s", h.out.String())
	}
	dest := filepath.Join(h.dir, "models", "tiny", "model.gguf")
	got, err := os.ReadFile(dest)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, body) {
		t.Fatalf("model bytes = %q", got)
	}
	cfgPath := filepath.Join(h.dir, "service.yaml")
	cfg, err := os.ReadFile(cfgPath)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		"path: models/tiny/model.gguf",
		"repo: org/tiny",
		"revision: " + setupTestRevision,
		"sha256: " + fmt.Sprintf("%x", sha256.Sum256(body)),
	} {
		if !strings.Contains(string(cfg), want) {
			t.Errorf("service.yaml missing %q:\n%s", want, cfg)
		}
	}
	// The generated file must parse with the serving loader.
	var opts infer.CPUOptions
	fs, _ := newOperatorFlags("test", io.Discard, &opts)
	if _, entries, err := readServiceConfig(cfgPath, fs); err != nil {
		t.Fatalf("generated service.yaml does not parse: %v", err)
	} else if len(entries) != 1 || entries[0].ID != "tiny" {
		t.Fatalf("entries = %+v", entries)
	}
	if h.installs != 0 || h.fetches != 1 || h.planCalls != 1 {
		t.Fatalf("calls: install=%d fetch=%d plan=%d", h.installs, h.fetches, h.planCalls)
	}
	if !strings.Contains(h.out.String(), "ready. serve with:") {
		t.Fatalf("missing serve hint:\n%s", h.out.String())
	}

	// Second run: verified files, no download, no install, same config.
	h.out.Reset()
	hits := h.hub.Hits.Load()
	if err := h.run(t, "--model", "tiny"); err != nil {
		t.Fatal(err)
	}
	if h.fetches != 1 {
		t.Fatalf("second run fetched again (%d)", h.fetches)
	}
	if h.hub.Hits.Load() != hits {
		t.Fatalf("second run made %d network request(s)", h.hub.Hits.Load()-hits)
	}
	if !strings.Contains(h.out.String(), "config: unchanged") {
		t.Fatalf("second run rewrote the config:\n%s", h.out.String())
	}
	if _, err := os.Stat(dest); err != nil {
		t.Fatal(err)
	}
}

func TestSetupRefusesDigestMismatch(t *testing.T) {
	body := []byte("expected")
	h := newSetupHarness(t, testCatalog("tiny", catalog.HardwareCPU, body), body)
	h.seedRuntime(t)
	dest := filepath.Join(h.dir, "models", "tiny", "model.gguf")
	if err := os.MkdirAll(filepath.Dir(dest), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(dest, []byte("tampered"), 0o644); err != nil {
		t.Fatal(err)
	}
	err := h.run(t, "--model", "tiny")
	var status exitStatus
	if err == nil || !asExitStatus(err, &status) {
		t.Fatalf("expected exitStatus, got %v", err)
	}
	if !strings.Contains(h.out.String(), "does not match the pinned bytes") {
		t.Fatalf("missing remedy:\n%s", h.out.String())
	}
	if got, _ := os.ReadFile(dest); string(got) != "tampered" {
		t.Fatal("setup overwrote an existing file")
	}
}

func TestSetupOfflineNamesRemedy(t *testing.T) {
	body := []byte("offline-bytes")
	h := newSetupHarness(t, testCatalog("tiny", catalog.HardwareCPU, body), body)
	h.seedRuntime(t)
	err := h.run(t, "--model", "tiny", "--offline")
	if err == nil {
		t.Fatal("expected an offline cache miss")
	}
	out := h.out.String()
	for _, want := range []string{"HF_ENDPOINT", "HF_HUB_CACHE", "--offline"} {
		if !strings.Contains(out, want) {
			t.Errorf("offline error does not name %s:\n%s", want, out)
		}
	}
}

func TestSetupNoLib(t *testing.T) {
	body := []byte("no-lib")
	h := newSetupHarness(t, testCatalog("tiny", catalog.HardwareCPU, body), body)
	if err := h.run(t, "--model", "tiny", "--no-lib"); err != nil {
		t.Fatal(err)
	}
	if h.installs != 0 {
		t.Fatalf("install called %d time(s)", h.installs)
	}
	cfg, err := os.ReadFile(filepath.Join(h.dir, "service.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(cfg), `library: "none"`) {
		t.Fatalf("library is not none:\n%s", cfg)
	}
	if !strings.Contains(h.out.String(), "--no-lib") {
		t.Fatalf("missing skipped note:\n%s", h.out.String())
	}
}

// TestSetupNoConfig installs an extra model next to a service.yaml written
// for another model: the file is neither rewritten nor treated as a conflict.
func TestSetupNoConfig(t *testing.T) {
	body := []byte("extra-model")
	h := newSetupHarness(t, testCatalog("tiny", catalog.HardwareCPU, body), body)
	cfgPath := filepath.Join(h.dir, "service.yaml")
	if err := os.WriteFile(cfgPath, []byte("other model\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := h.run(t, "--model", "tiny", "--no-lib"); err == nil || !strings.Contains(h.out.String(), "already exists and differs") {
		t.Fatalf("without --no-config: err = %v, output:\n%s", err, h.out.String())
	}
	h.out.Reset()
	if err := h.run(t, "--model", "tiny", "--no-lib", "--no-config"); err != nil {
		t.Fatal(err)
	}
	if cfg, err := os.ReadFile(cfgPath); err != nil || string(cfg) != "other model\n" {
		t.Fatalf("service.yaml changed: %q %v", cfg, err)
	}
	if _, err := os.Stat(filepath.Join(h.dir, "models", "tiny", "model.gguf")); err != nil {
		t.Fatal(err)
	}
	if h.planCalls != 0 || strings.Contains(h.out.String(), "serve with") || !strings.Contains(h.out.String(), "ready.") {
		t.Fatalf("plan calls %d, output:\n%s", h.planCalls, h.out.String())
	}
}

func TestSetupImageConfig(t *testing.T) {
	body := []byte("image-bytes")
	h := newSetupHarness(t, testCatalog("sd-tiny", catalog.HardwareImage, body), body)
	h.seedRuntime(t)
	if err := h.run(t, "--model", "sd-tiny"); err != nil {
		t.Fatal(err)
	}
	cfg, err := os.ReadFile(filepath.Join(h.dir, "service.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(cfg), "image:") || !strings.Contains(string(cfg), "diffusion:") {
		t.Fatalf("image block missing:\n%s", cfg)
	}
	if !strings.Contains(h.out.String(), "stable-diffusion.cpp") {
		t.Fatalf("missing image runtime warning:\n%s", h.out.String())
	}
	// The generated image file must parse with the serving loader.
	var opts infer.CPUOptions
	fs, _ := newOperatorFlags("test", io.Discard, &opts)
	if _, _, err := readServiceConfig(filepath.Join(h.dir, "service.yaml"), fs); err != nil {
		t.Fatalf("generated image service.yaml does not parse: %v", err)
	}
}

func TestSetupUnknownModel(t *testing.T) {
	body := []byte("x")
	h := newSetupHarness(t, testCatalog("tiny", catalog.HardwareCPU, body), body)
	err := h.run(t, "--model", "missing")
	if err == nil || !strings.Contains(err.Error(), "unknown model") {
		t.Fatalf("err = %v", err)
	}
}

func asExitStatus(err error, status *exitStatus) bool {
	for err != nil {
		if s, ok := err.(exitStatus); ok {
			*status = s
			return true
		}
		u, ok := err.(interface{ Unwrap() error })
		if !ok {
			return false
		}
		err = u.Unwrap()
	}
	return false
}

func TestSetupDryRun(t *testing.T) {
	body := []byte("tiny-model-bytes")
	h := newSetupHarness(t, testCatalog("tiny", catalog.HardwareCPU, body), body)
	if err := h.run(t, "--model", "tiny", "--dry-run"); err != nil {
		t.Fatal(err)
	}
	out := h.out.String()
	for _, want := range []string{
		"memory   tiny needs about 1 GiB RAM (2 GiB recommended); you have 16 total, 8 available",
		"runtime: would install llama.cpp",
		"model: would fetch",
		"config: would write",
		"dry-run: nothing was installed, downloaded or written",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("missing %q in:\n%s", want, out)
		}
	}
	if h.installs != 0 || h.fetches != 0 || h.planCalls != 0 {
		t.Fatalf("dry-run called install=%d fetch=%d plan=%d", h.installs, h.fetches, h.planCalls)
	}
	if entries, err := os.ReadDir(h.dir); err != nil {
		t.Fatal(err)
	} else if len(entries) != 0 {
		t.Fatalf("dry-run created files: %v", entries)
	}
	if h.hub.Hits.Load() != 0 {
		t.Fatalf("dry-run made %d network request(s)", h.hub.Hits.Load())
	}
}

func TestSetupDryRunJSON(t *testing.T) {
	body := []byte("tiny-model-bytes")
	h := newSetupHarness(t, testCatalog("tiny", catalog.HardwareCPU, body), body)
	if err := h.run(t, "--model", "tiny", "--dry-run", "--json"); err != nil {
		t.Fatal(err)
	}
	var report setupReport
	if err := json.Unmarshal(h.out.Bytes(), &report); err != nil {
		t.Fatalf("invalid JSON: %v\n%s", err, h.out.String())
	}
	if !report.OK || !report.DryRun || report.RAM.Verdict != "ok" ||
		report.Model.MinRAMGiB != 1 || report.Model.RecommendedRAMGiB != 2 ||
		!strings.Contains(report.RAM.Guidance, "tiny needs about 1 GiB RAM (2 GiB recommended)") {
		t.Fatalf("report = %+v", report)
	}
	if h.installs != 0 || h.fetches != 0 {
		t.Fatalf("dry-run called install=%d fetch=%d", h.installs, h.fetches)
	}
}

func TestSetupMemoryGuidanceWarns(t *testing.T) {
	body := []byte("tiny-model-bytes")
	h := newSetupHarness(t, testCatalog("tiny", catalog.HardwareCPU, body), body)
	h.deps.hostMemory = func() (uint64, uint64, bool) { return 1 << 30, 1 << 30, true }
	if err := h.run(t, "--model", "tiny", "--dry-run"); err != nil {
		t.Fatal(err)
	}
	out := h.out.String()
	if !strings.Contains(out, "memory   tiny needs about 1 GiB RAM (2 GiB recommended); you have 1 total") {
		t.Fatalf("missing RAM guidance:\n%s", out)
	}
	if !strings.Contains(out, "warnings:") || !strings.Contains(out, "memory: tiny needs about 1 GiB RAM") {
		t.Fatalf("missing RAM warning:\n%s", out)
	}
}

func TestSetupDryRunUnsupportedTarget(t *testing.T) {
	body := []byte("tiny-model-bytes")
	h := newSetupHarness(t, testCatalog("tiny", catalog.HardwareCPU, body), body)
	h.deps.goos, h.deps.goarch = "plan9", "mips"
	if err := h.run(t, "--model", "tiny", "--dry-run"); err != nil {
		t.Fatal(err)
	}
	out := h.out.String()
	if !strings.Contains(out, "runtime: skipped (no pinned build for plan9-mips-cpu)") {
		t.Fatalf("missing skipped runtime:\n%s", out)
	}
	if !strings.Contains(out, "no pinned llama.cpp runtime for plan9-mips-cpu; continuing without it") {
		t.Fatalf("missing runtime warning:\n%s", out)
	}
}

func TestSetupSpeechInstallsRuntimeAndSkipsService(t *testing.T) {
	t.Chdir(t.TempDir())
	body := []byte("whisper-model-bytes")
	h := newSetupHarness(t, testCatalog("whisper", catalog.HardwareSpeech, body), body)
	libDir := h.seedRuntime(t)
	if err := h.run(t, "--model", "whisper"); err != nil {
		t.Fatal(err)
	}
	if h.installs != 0 {
		t.Fatalf("speech setup installed llama.cpp %d time(s)", h.installs)
	}
	if !strings.Contains(h.out.String(), "runtime: present "+libDir) {
		t.Fatalf("speech runtime not reported present:\n%s", h.out.String())
	}
	if !strings.Contains(h.out.String(), "WHISPER_LIB="+libDir) {
		t.Fatalf("transcribe command missing WHISPER_LIB:\n%s", h.out.String())
	}
	if h.planCalls != 0 {
		t.Fatalf("speech setup ran plan %d time(s)", h.planCalls)
	}
	if _, err := os.Stat(filepath.Join(h.dir, "service.yaml")); !os.IsNotExist(err) {
		t.Fatal("speech setup wrote a chat service file")
	}
	dest := filepath.Join(h.dir, "models", "whisper", "model.gguf")
	if _, err := os.Stat(dest); err != nil {
		t.Fatalf("model not fetched: %v", err)
	}
	out := h.out.String()
	if !strings.Contains(out, "task whisper:transcribe MODEL=whisper") {
		t.Fatalf("transcribe command missing:\n%s", out)
	}
	if strings.Contains(out, "serve with") || strings.Contains(out, "then send a request") {
		t.Fatalf("speech setup printed a serve path:\n%s", out)
	}
	if !strings.Contains(out, "whisper.cpp") {
		t.Fatalf("runtime guidance missing:\n%s", out)
	}
}

func TestSetupSpeechDryRun(t *testing.T) {
	t.Chdir(t.TempDir())
	body := []byte("whisper-model-bytes")
	h := newSetupHarness(t, testCatalog("whisper", catalog.HardwareSpeech, body), body)
	if err := h.run(t, "--model", "whisper", "--dry-run"); err != nil {
		t.Fatal(err)
	}
	out := h.out.String()
	if !strings.Contains(out, "task whisper:transcribe MODEL=whisper") {
		t.Fatalf("dry run does not print the transcribe command:\n%s", out)
	}
	if strings.Contains(out, "config: would write") {
		t.Fatalf("dry run promises a service file:\n%s", out)
	}
	if _, err := os.Stat(filepath.Join(h.dir, "models")); !os.IsNotExist(err) {
		t.Fatal("dry run wrote model files")
	}
	h.fetches = 0
}

func TestSetupSpeechReportsInstalledRuntime(t *testing.T) {
	t.Chdir(t.TempDir())
	body := []byte("whisper-model-bytes")
	h := newSetupHarness(t, testCatalog("whisper", catalog.HardwareSpeech, body), body)
	dir := h.seedRuntime(t)
	if err := h.run(t, "--model", "whisper"); err != nil {
		t.Fatal(err)
	}
	out := h.out.String()
	if !strings.Contains(out, "runtime: present "+dir) {
		t.Fatalf("installed runtime not reported:\n%s", out)
	}
	if strings.Contains(out, "install it with") {
		t.Fatalf("installed runtime still warned about:\n%s", out)
	}
}

// A GPU runtime writes the same offload request ModelConfig returns; the
// starter service must still parse.
func TestRenderServiceGPULayers(t *testing.T) {
	cat, err := catalog.Load()
	if err != nil {
		t.Fatal(err)
	}
	m, _ := cat.Get("qwen2.5-0.5b")
	if s := renderService(m, "/lib/cpu", "", 0); strings.Contains(s, "offloadLayers") {
		t.Fatal(s)
	}
	s := renderService(m, "/lib/cuda", "", -1)
	if !strings.Contains(s, "    library: /lib/cuda\n    context: 2048\n    offloadLayers: -1\n  resources:") {
		t.Fatal(s)
	}
	path := filepath.Join(t.TempDir(), "service.yaml")
	if err := os.WriteFile(path, []byte(s), 0o600); err != nil {
		t.Fatal(err)
	}
	var opts infer.CPUOptions
	fs, _ := newOperatorFlags("test", io.Discard, &opts)
	if _, _, err := readServiceConfig(path, fs); err != nil {
		t.Fatal(err)
	}
}
