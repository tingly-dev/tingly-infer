package runtime

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/sdcpp"
)

// fakeWorkerImageModel is the image counterpart of fakeWorkerModel. It is an
// sd.cpp context without the native library; the prompt selects the behaviour.
func fakeWorkerImageModel(spec ImageSpec, o CPUOptions) (*endpoint, error) {
	if strings.HasSuffix(spec.DiffusionPath(), "bad.gguf") {
		return nil, &imageProbeError{err: errors.New("bad component"), probe: ImageProbe{
			State: "failed", At: time.Now(), Error: "cannot read model family",
		}}
	}
	ep := newImageEndpoint(spec, o, "fake", fakeImageGenerate, func() error { return nil })
	ep.image.probe = &ImageProbe{State: "ok", At: time.Now()}
	ep.image.measured = 3
	return ep, nil
}

// fakeImageGenerate answers "cat"-like prompts with one solid image, "crash"
// panics in the child, "hang" blocks without progress, and "slow" keeps
// emitting progress until cancelled.
func fakeImageGenerate(ctx context.Context, r sdcpp.Request, onStep func(sdcpp.Progress)) (sdcpp.Result, error) {
	step := func(i, n int) {
		if onStep != nil {
			onStep(sdcpp.Progress{Stage: "sampling", Completed: int64(i), Total: int64(n), StepSeconds: 0.01})
		}
	}
	switch r.Prompt {
	case "crash":
		step(0, 2)
		go panic("simulated native crash")
		select {}
	case "hang":
		select {}
	case "slow":
		for i := 0; ; i++ {
			if err := ctx.Err(); err != nil {
				return sdcpp.Result{}, fmt.Errorf("%w: %w", &sdcpp.Error{Op: "generate", Status: sdcpp.StatusCancelled}, err)
			}
			step(i, 100)
			time.Sleep(10 * time.Millisecond)
		}
	case "edit":
		// The host caps and forwards the encoded inputs; this proves they
		// crossed the worker frame unchanged.
		if len(r.InitImage) == 0 || len(r.Mask) == 0 || r.Strength != .5 {
			return sdcpp.Result{}, fmt.Errorf("edit inputs lost: init=%d mask=%d strength=%v", len(r.InitImage), len(r.Mask), r.Strength)
		}
	}
	step(0, 1)
	step(1, 1)
	pix := make([]byte, r.Width*r.Height*3)
	for i := range pix {
		pix[i] = 200
	}
	return sdcpp.Result{Images: []sdcpp.Image{{Width: r.Width, Height: r.Height, Channels: 3, Pix: pix}}, Seed: 7}, nil
}

func isolatedImageOptions(hang time.Duration) CPUOptions {
	return CPUOptions{
		Queue: 1, QueueTimeout: time.Second,
		Isolation: &Isolation{HangTimeout: hang, MaxBackoff: 200 * time.Millisecond},
	}
}

func openFakeIsolatedImage(t *testing.T, hang time.Duration) *endpoint {
	t.Helper()
	return openFakeIsolatedImageWith(t, isolatedImageOptions(hang))
}

func openFakeIsolatedImageWith(t *testing.T, o CPUOptions) *endpoint {
	t.Helper()
	t.Setenv(fakeWorkerEnv, "1")
	img := writeImageComponents(t, "isolated-")
	spec, err := ResolveImageModel(ModelConfig{Image: &img})
	if err != nil {
		t.Fatal(err)
	}
	ep, err := loadImageModel(spec, o)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { ep.close() })
	return ep
}

func generatedImage(t *testing.T, res ImageResult) {
	t.Helper()
	if len(res.Images) != 1 || res.Seed != 7 {
		t.Fatalf("result %+v", res)
	}
	m, err := png.Decode(bytes.NewReader(res.Images[0].PNG))
	if err != nil || m.Bounds().Dx() != 256 || m.Bounds().Dy() != 256 {
		t.Fatalf("png %v %v", m, err)
	}
	if res.Usage.Images != 1 || res.Usage.Steps != 1 || res.Usage.Megapixels == 0 {
		t.Fatalf("usage %+v", res.Usage)
	}
}

func TestIsolatedImage(t *testing.T) {
	ep := openFakeIsolatedImage(t, time.Minute)
	var progress []ImageProgress
	res, err := ep.runImage(t.Context(), ImageRequest{Prompt: "cat", Seed: ptr(int64(5)), OnProgress: func(p ImageProgress) {
		progress = append(progress, p)
	}})
	if err != nil {
		t.Fatal(err)
	}
	generatedImage(t, res)
	if len(progress) < 2 || progress[len(progress)-1].Stage != "sampling" {
		t.Fatalf("progress %+v", progress)
	}
	st := ep.status()
	if st.Worker == nil || st.Worker.State != "ready" || st.Worker.PID == 0 {
		t.Fatalf("worker status %+v", st.Worker)
	}
	if st.Image == nil || st.Image.Probe == nil || st.Image.Probe.State != "ok" || st.Image.MeasuredMiB != 3 {
		t.Fatalf("image status %+v", st.Image)
	}
	if st.Image.Stats.OK != 1 || st.Image.Stats.Images != 1 || st.Image.Stats.Steps != 1 {
		t.Fatalf("host counters %+v", st.Image.Stats)
	}
}

// A crash fails the in-flight request with a retriable error; the next
// request succeeds after the worker restarts.
func TestIsolatedImageCrashRestarts(t *testing.T) {
	ep := openFakeIsolatedImage(t, time.Minute)
	if _, err := ep.runImage(t.Context(), ImageRequest{Prompt: "crash"}); !errors.Is(err, ErrWorker) || !errors.Is(err, ErrBusy) {
		t.Fatalf("crash: %v", err)
	}
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	res, err := ep.runImage(ctx, ImageRequest{Prompt: "cat"})
	if err != nil {
		t.Fatal(err)
	}
	generatedImage(t, res)
	st := ep.status()
	if st.Worker.Crashes != 1 || st.Worker.Restarts < 1 || st.Worker.State != "ready" {
		t.Fatalf("worker after restart %+v", st.Worker)
	}
	// The failed request did not complete, so it is not counted as generated.
	if st.Image.Stats.OK != 1 || st.Image.Stats.Failed != 1 {
		t.Fatalf("counters %+v", st.Image.Stats)
	}
}

// The watchdog kills a worker whose request reports no progress.
func TestIsolatedImageHangWatchdog(t *testing.T) {
	ep := openFakeIsolatedImage(t, 400*time.Millisecond)
	started := time.Now()
	_, err := ep.runImage(t.Context(), ImageRequest{Prompt: "hang"})
	if !errors.Is(err, ErrWorker) || !strings.Contains(err.Error(), "hung") || time.Since(started) > 10*time.Second {
		t.Fatal(err, time.Since(started))
	}
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	res, err := ep.runImage(ctx, ImageRequest{Prompt: "cat"})
	if err != nil {
		t.Fatal(err)
	}
	generatedImage(t, res)
	if st := ep.status(); st.Worker.Hangs != 1 || st.Worker.Crashes != 0 {
		t.Fatalf("worker %+v", st.Worker)
	}
}

// Cancelling stops the worker's generation and the context stays usable.
func TestIsolatedImageCancel(t *testing.T) {
	ep := openFakeIsolatedImage(t, time.Minute)
	ctx, cancel := context.WithCancel(t.Context())
	n := 0
	_, err := ep.runImage(ctx, ImageRequest{Prompt: "slow", OnProgress: func(ImageProgress) {
		if n++; n == 3 {
			cancel()
		}
	}})
	if !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	if st := ep.status(); st.Worker.Crashes != 0 || st.Image.Stats.Canceled != 1 {
		t.Fatalf("after cancel %+v", st)
	}
	res, err := ep.runImage(t.Context(), ImageRequest{Prompt: "cat"})
	if err != nil {
		t.Fatal(err)
	}
	generatedImage(t, res)
}

// The Manager accepts isolated image models: lifecycle, status and unload work
// as for in-process replicas.
func TestManagerIsolatedImage(t *testing.T) {
	t.Setenv(fakeWorkerEnv, "1")
	img := writeImageComponents(t, "managed-")
	m, err := newManager([]ModelConfig{{
		ID: "img", Image: &img, Options: isolatedImageOptions(time.Minute),
	}}, 0, &Manager{resolveImage: ResolveImageModel, openImage: loadImageModel})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	res, err := m.GenerateImage(t.Context(), "img", ImageRequest{Prompt: "cat"})
	if err != nil {
		t.Fatal(err)
	}
	generatedImage(t, res)
	s := m.Status()["img"]
	if s.Runtime == nil || s.Runtime.Worker == nil || s.Runtime.Worker.State != "ready" {
		t.Fatalf("status %+v", s)
	}
	if s.Probe == nil || s.Probe.State != "ok" {
		t.Fatalf("probe %+v", s.Probe)
	}
	if err := m.Unload("img"); err != nil {
		t.Fatal(err)
	}
	if s := m.Status()["img"]; s.State != "registered" || s.Unloads != 1 {
		t.Fatalf("after unload %+v", s)
	}
}

// A failed probe in the worker reaches the host as a structured result, so
// status and /healthz can report why the cold start failed.
func TestIsolatedImageProbeFailure(t *testing.T) {
	t.Setenv(fakeWorkerEnv, "1")
	bad := filepath.Join(t.TempDir(), "bad.gguf")
	if err := os.WriteFile(bad, []byte("not a model"), 0o600); err != nil {
		t.Fatal(err)
	}
	spec, err := ResolveImageModel(ModelConfig{Image: &ImageModel{Diffusion: bad, Library: "/fake/lib"}})
	if err != nil {
		t.Fatal(err)
	}
	_, err = loadImageModel(spec, isolatedImageOptions(time.Minute))
	var pe *imageProbeError
	if !errors.As(err, &pe) || pe.probe.State != "failed" || pe.probe.Error == "" || !strings.Contains(err.Error(), "bad component") {
		t.Fatalf("probe failure: %v", err)
	}
}

// A spec whose component changed after registration is refused by the worker
// instead of loading a different model.
// An isolated image instance charges the shared ledger once and hands the
// same figure to the child as max_vram.
func TestIsolatedImageDeviceBudget(t *testing.T) {
	budget, err := memory.NewDeviceBudget(8192, 512)
	if err != nil {
		t.Fatal(err)
	}
	o := isolatedImageOptions(time.Minute)
	o.Devices, o.DeviceBudget = "CUDA0", budget
	ep := openFakeIsolatedImageWith(t, o)
	if used := budget.Remaining(memory.DeviceRef{Name: "CUDA0"}); used >= 8192 {
		t.Fatalf("no reservation: %d", used)
	}
	if _, err := ep.runImage(t.Context(), ImageRequest{Prompt: "cat"}); err != nil {
		t.Fatal(err)
	}
	st := ep.status()
	if st.Image == nil || st.Image.MaxVRAM == "" || st.Image.EstimatedMiB == 0 {
		t.Fatalf("child did not receive max_vram: %+v", st.Image)
	}
	if err := ep.close(); err != nil {
		t.Fatal(err)
	}
	if left := budget.Remaining(memory.DeviceRef{Name: "CUDA0"}); left != 8192 {
		t.Fatalf("reservation leaked: %d", left)
	}
}

// sd.cpp request errors keep their class across the wire so HTTP answers 400,
// not a backend failure.
func TestErrorCodeImageStatus(t *testing.T) {
	for _, tc := range []struct {
		status sdcpp.Status
		code   string
	}{
		{sdcpp.StatusInvalidArgument, "policy"},
		{sdcpp.StatusUnknownKey, "policy"},
		{sdcpp.StatusTypeMismatch, "policy"},
		{sdcpp.StatusOutOfRange, "policy"},
		{sdcpp.StatusUnsupported, "unsupported"},
		{sdcpp.StatusLoadFailed, ""},
	} {
		if got := errorCode(fmt.Errorf("wrap: %w", &sdcpp.Error{Status: tc.status})); got != tc.code {
			t.Errorf("%v: %q, want %q", tc.status, got, tc.code)
		}
	}
}

func TestVerifyImageSpec(t *testing.T) {
	img := writeImageComponents(t, "verify-")
	spec, err := ResolveImageModel(ModelConfig{Image: &img})
	if err != nil {
		t.Fatal(err)
	}
	if err := VerifyImageSpec(spec); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(img.VAE, []byte("changed"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := VerifyImageSpec(spec); err == nil || !strings.Contains(err.Error(), "changed") {
		t.Fatalf("modified component accepted: %v", err)
	}
}

// The init image, mask and strength cross the isolated worker frame; the fake
// child fails the request if any of them is missing.
func TestIsolatedImageEditInputs(t *testing.T) {
	ep := openFakeIsolatedImage(t, time.Minute)
	png := testPNG(t, 256, 256, nil)
	res, err := ep.runImage(t.Context(), ImageRequest{Prompt: "edit", InitImage: png, Mask: png, Strength: .5})
	if err != nil {
		t.Fatal(err)
	}
	generatedImage(t, res)
}
