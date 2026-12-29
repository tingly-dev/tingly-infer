package runtime

import (
	"bytes"
	"context"
	"errors"
	"image/png"
	"os"
	"path/filepath"
	goruntime "runtime"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/testassets"
)

// realImage builds the SD-Turbo image descriptor used by the real tests.
func realImage(t *testing.T) (*ImageModel, int64) {
	t.Helper()
	lib, model := testassets.Getenv("TINGLY_SD_LIB"), testassets.Getenv("TINGLY_SD_MODEL")
	if lib == "" || model == "" {
		testassets.Skip(t, "set TINGLY_SD_LIB and TINGLY_SD_MODEL")
	}
	return &ImageModel{
		Diffusion: model, Library: lib, Threads: 16,
		Defaults: ImageDefaults{Steps: 1, Width: 256, Height: 256, CFG: 1, Sampler: "euler_a", MaxWidth: 256, MaxHeight: 256},
	}, 42
}

func writeRealPNG(t *testing.T, name string, data []byte) {
	t.Helper()
	out := os.Getenv("TINGLY_SD_OUT")
	if out == "" {
		out = filepath.Join(t.TempDir(), name)
	} else {
		out = filepath.Join(filepath.Dir(out), name)
	}
	if err := os.WriteFile(out, data, 0o600); err != nil {
		t.Fatal(err)
	}
	t.Logf("wrote %s", out)
}

// TestRealImageIsolated generates one image through the supervised worker,
// kills the child, and proves the next request succeeds after the restart.
func TestRealImageIsolated(t *testing.T) {
	img, seed := realImage(t)
	spec, err := ResolveImageModel(ModelConfig{Image: img})
	if err != nil {
		t.Fatal(err)
	}
	ep, err := loadImageModel(spec, CPUOptions{
		Queue: 1, QueueTimeout: time.Second,
		Isolation: &Isolation{HangTimeout: 5 * time.Minute},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer ep.close()
	if st := ep.status(); st.Worker == nil || st.Worker.State != "ready" {
		t.Fatalf("worker not ready: %+v", st.Worker)
	} else {
		t.Logf("worker pid %d, probe %+v", st.Worker.PID, st.Image.Probe)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Minute)
	defer cancel()
	req := ImageRequest{Prompt: "a lovely cat sitting on a wooden table, photo", Seed: &seed}
	start := time.Now()
	res, err := ep.runImage(ctx, req)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Images) != 1 || res.Seed != seed {
		t.Fatalf("result %+v", res)
	}
	if im, err := png.Decode(bytes.NewReader(res.Images[0].PNG)); err != nil || im.Bounds().Dx() != 256 {
		t.Fatalf("PNG: %v %v", im.Bounds(), err)
	}
	writeRealPNG(t, "isolated.png", res.Images[0].PNG)
	if st := ep.status(); st.Image.Probe == nil || st.Image.Probe.State != "ok" {
		t.Fatalf("probe: %+v", st.Image.Probe)
	} else {
		t.Logf("generated in %v; probe %+v; measured %d MiB", time.Since(start), st.Image.Probe, st.Image.MeasuredMiB)
	}

	// Kill the child as a native crash would. A request that races the exit is
	// turned away with the retriable worker error; once the supervisor has
	// counted the loss, the next request waits for the restart and succeeds.
	ep.remote.worker.Kill()
	deadline := time.Now().Add(30 * time.Second)
	for ep.status().Worker.Crashes == 0 && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	start = time.Now()
	res, err = ep.runImage(ctx, req)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Images) != 1 {
		t.Fatalf("recovered result %+v", res)
	}
	writeRealPNG(t, "isolated-recovered.png", res.Images[0].PNG)
	st := ep.status()
	if st.Worker.Crashes < 1 || st.Worker.Restarts < 1 || st.Worker.State != "ready" {
		t.Fatalf("recovery status %+v", st.Worker)
	}
	t.Logf("recovered after kill in %v: crashes=%d restarts=%d", time.Since(start), st.Worker.Crashes, st.Worker.Restarts)
}

// TestRealImagePreloadWarmup preloads a model at startup: the one-step warm-up
// pages the weights in, so the first request is served by the loaded model
// instead of paying the load.
//
// The assertions are structural, not timed: the model is idle with an ok probe
// after NewManager, and the first request does not load it again (Loads stays
// the same). Resident-memory growth is checked only where it is measured: on
// Linux (procfs) and macOS (proc_pid_rusage) with a CPU runtime. Other
// platforms report no resident memory, so MeasuredMiB is 0 there, and a GPU
// runtime keeps the weights in device memory.
func TestRealImagePreloadWarmup(t *testing.T) {
	img, seed := realImage(t)
	cfg := ModelConfig{ID: "sd-warm", Image: img, Preload: true}
	start := time.Now()
	m, err := NewManager([]ModelConfig{cfg}, 0)
	if err != nil {
		t.Fatalf("preload failed (library %s, model %s): %v", img.Library, img.Diffusion, err)
	}
	defer m.Close()
	loaded := time.Since(start)
	s := m.Status()["sd-warm"]
	if s.State != "idle" || s.Runtime == nil || s.Runtime.Image == nil {
		t.Fatalf("after preload the model is %q with runtime %+v; want idle with an image runtime (load error %q)", s.State, s.Runtime, s.LoadError)
	}
	im := s.Runtime.Image
	if im.Probe == nil || im.Probe.State != "ok" {
		t.Fatalf("preload warm-up probe is %+v; want state ok", im.Probe)
	}
	t.Logf("preloaded in %v: probe %+v, measured %d MiB, loads %d", loaded, im.Probe, im.MeasuredMiB, s.Loads)
	switch gpu := imageGPURuntime(img.Library); {
	case hostRSSBytes() == 0:
		t.Logf("page-in check skipped: resident memory is not measured on %s", goruntime.GOOS)
	case gpu != "":
		t.Logf("page-in check skipped: the %s runtime keeps the weights in device memory", gpu)
	case im.MeasuredMiB < 1000:
		t.Fatalf("warm-up grew resident memory by only %d MiB on a CPU runtime; want at least 1000 MiB (the SD-Turbo weights are memory-mapped and the warm-up step should touch them)", im.MeasuredMiB)
	}

	start = time.Now()
	res, err := m.GenerateImage(t.Context(), "sd-warm", ImageRequest{
		Prompt: "a lovely cat sitting on a wooden table, photo", Seed: &seed,
	})
	if err != nil {
		t.Fatalf("first request after preload: %v", err)
	}
	took := time.Since(start)
	if len(res.Images) != 1 {
		t.Fatalf("first request after preload returned %d images; want 1 (result %+v)", len(res.Images), res)
	}
	if after := m.Status()["sd-warm"]; after.Loads != s.Loads {
		t.Fatalf("first request after preload loaded the model again: loads %d before, %d after (state %q)", s.Loads, after.Loads, after.State)
	}
	t.Logf("first request after preload: %v (preload with warm-up took %v)", took, loaded)
}

// imageGPURuntime names the device profile of a stable-diffusion.cpp runtime
// installed under its target triple (lib/sdcpp/<version>/<os>-<arch>-<profile>),
// or "" for a CPU or unrecognised runtime.
func imageGPURuntime(lib string) string {
	dir := lib
	if fi, err := os.Stat(lib); err == nil && !fi.IsDir() {
		dir = filepath.Dir(lib)
	}
	base := filepath.Base(filepath.Clean(dir))
	for _, p := range []string{"metal", "cuda", "amd", "vulkan"} {
		if strings.HasSuffix(base, "-"+p) {
			return p
		}
	}
	return ""
}

// TestRealImageBadComponent proves a broken component fails at load time, not
// on the first request, and reports a failed probe. It needs only the library.
func TestRealImageBadComponent(t *testing.T) {
	lib := testassets.Getenv("TINGLY_SD_LIB")
	if lib == "" {
		testassets.Skip(t, "set TINGLY_SD_LIB")
	}
	bad := filepath.Join(t.TempDir(), "bad.gguf")
	if err := os.WriteFile(bad, []byte("not a model"), 0o600); err != nil {
		t.Fatal(err)
	}
	spec, err := ResolveImageModel(ModelConfig{Image: &ImageModel{Diffusion: bad, Library: lib}})
	if err != nil {
		t.Fatal(err)
	}
	_, err = loadImageModel(spec, CPUOptions{})
	var pe *imageProbeError
	if !errors.As(err, &pe) || pe.probe.State != "failed" || pe.probe.Error == "" {
		t.Fatalf("bad model: %v", err)
	}
	t.Logf("probe failed at load in %d ms: %s", pe.probe.DurationMillis, pe.probe.Error)
}

// TestRealImageManagerIsolated is the configured-manager path: an image model
// with Isolation generates, reports its worker and probe, and idle-unloads by
// closing the child.
func TestRealImageManagerIsolated(t *testing.T) {
	img, seed := realImage(t)
	cfg := ModelConfig{
		ID: "sd-turbo-isolated", Image: img, KeepAlive: 2 * time.Second,
		Options: CPUOptions{Isolation: &Isolation{HangTimeout: 5 * time.Minute}},
	}
	m, err := NewManager([]ModelConfig{cfg}, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Minute)
	defer cancel()
	res, err := m.GenerateImage(ctx, "sd-turbo-isolated", ImageRequest{
		Prompt: "a lovely cat sitting on a wooden table, photo", Seed: &seed,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Images) != 1 {
		t.Fatalf("result %+v", res)
	}
	writeRealPNG(t, "manager-isolated.png", res.Images[0].PNG)
	s := m.Status()["sd-turbo-isolated"]
	if s.Runtime == nil || s.Runtime.Worker == nil || s.Runtime.Worker.State != "ready" || s.Probe == nil || s.Probe.State != "ok" {
		t.Fatalf("status %+v", s)
	}
	t.Logf("worker %+v, probe %+v", s.Runtime.Worker, s.Probe)

	deadline := time.Now().Add(30 * time.Second)
	for m.Status()["sd-turbo-isolated"].State != "registered" && time.Now().Before(deadline) {
		time.Sleep(50 * time.Millisecond)
	}
	if s := m.Status()["sd-turbo-isolated"]; s.State != "registered" || s.Unloads != 1 {
		t.Fatalf("idle unload failed: %+v", s)
	}
}
