package runtime

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/server"
	"github.com/tingly-dev/tingly-infer/sdcpp"
)

// fakeImage is a stand-in for one sd.cpp context. It records requests and
// supports blocking, cancellation and failure without loading a native library.
type fakeImage struct {
	mu     sync.Mutex
	reqs   []sdcpp.Request
	closes int
	gate   chan struct{} // when non-nil, generate waits for it
	fail   error
	steps  []sdcpp.Progress
}

func (f *fakeImage) open(spec ImageSpec, o CPUOptions) (*endpoint, error) {
	return newImageEndpoint(spec, o, "fake", f.generate, func() error {
		f.mu.Lock()
		f.closes++
		f.mu.Unlock()
		return nil
	}), nil
}

func (f *fakeImage) generate(ctx context.Context, r sdcpp.Request, onStep func(sdcpp.Progress)) (sdcpp.Result, error) {
	f.mu.Lock()
	f.reqs = append(f.reqs, r)
	gate, fail := f.gate, f.fail
	f.mu.Unlock()
	if gate != nil {
		select {
		case <-gate:
		case <-ctx.Done():
			return sdcpp.Result{}, fmt.Errorf("fake: %w: %w", &sdcpp.Error{Op: "generate", Status: sdcpp.StatusCancelled}, ctx.Err())
		}
	}
	if fail != nil {
		return sdcpp.Result{}, fail
	}
	if onStep != nil {
		onStep(sdcpp.Progress{Stage: "sampling", Completed: 0, Total: int64(r.Steps)})
		onStep(sdcpp.Progress{Stage: "sampling", Completed: int64(r.Steps), Total: int64(r.Steps), StepSeconds: 0.05})
	}
	count := max(1, r.Count)
	images := make([]sdcpp.Image, count)
	for i := range images {
		images[i] = sdcpp.Image{Width: r.Width, Height: r.Height, Channels: 3, Pix: make([]byte, r.Width*r.Height*3)}
		for j := range images[i].Pix {
			images[i].Pix[j] = 128
		}
	}
	return sdcpp.Result{Images: images, Seed: 42}, nil
}

func (f *fakeImage) count() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.reqs)
}

func (f *fakeImage) closed() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.closes
}

func writeImageComponents(t *testing.T, content string) ImageModel {
	t.Helper()
	dir := t.TempDir()
	write := func(name string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(content+name), 0o600); err != nil {
			t.Fatal(err)
		}
		return p
	}
	return ImageModel{
		Diffusion: write("dit.gguf"), TextEncoder: write("text.gguf"), VAE: write("vae.safetensors"),
		Library:  "/fake/lib",
		Defaults: ImageDefaults{Steps: 1, Width: 256, Height: 256, CFG: 1, WorkingSetMiBPerMP: 1000},
	}
}

func fileDigest(t *testing.T, path string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

func TestResolveImageModelIdentity(t *testing.T) {
	img := writeImageComponents(t, "component-")
	spec, err := ResolveImageModel(ModelConfig{Image: &img})
	if err != nil {
		t.Fatal(err)
	}
	if len(spec.Files) != 3 || spec.Files[0].Role != "diffusion" || spec.Files[1].Role != "text" || spec.Files[2].Role != "vae" {
		t.Fatalf("component order: %+v", spec.Files)
	}
	if !strings.HasPrefix(spec.ID, "image-") || len(spec.ID) != len("image-")+12 {
		t.Fatalf("derived ID %q", spec.ID)
	}
	h := sha256.New()
	fmt.Fprintf(h, "diffusion:%s\ntext:%s\nvision:%s\nvae:%s\n",
		fileDigest(t, img.Diffusion), fileDigest(t, img.TextEncoder), "", fileDigest(t, img.VAE))
	if spec.Digest != hex.EncodeToString(h.Sum(nil)) {
		t.Fatalf("composite digest %s", spec.Digest)
	}

	// A single-file checkpoint hashes the same way with empty other roles.
	single := ImageModel{Diffusion: img.Diffusion, Library: "/fake/lib"}
	one, err := ResolveImageModel(ModelConfig{Image: &single})
	if err != nil {
		t.Fatal(err)
	}
	if len(one.Files) != 1 || one.Files[0].Role != "diffusion" {
		t.Fatalf("single-file components: %+v", one.Files)
	}
	if one.Digest == spec.Digest {
		t.Fatal("digest must change with the component set")
	}

	// Strict mode accepts only an allowlisted composite digest.
	pinnedImages[spec.Digest] = true
	defer delete(pinnedImages, spec.Digest)
	if _, err := ResolveImageModel(ModelConfig{Image: &img, PinnedOnly: true}); err != nil {
		t.Fatalf("pinned model rejected: %v", err)
	}
	if _, err := ResolveImageModel(ModelConfig{Image: &single, PinnedOnly: true}); err == nil {
		t.Fatal("unpinned image model accepted")
	}

	// Replacing one component changes the identity.
	if err := os.WriteFile(img.VAE, []byte("different"), 0o600); err != nil {
		t.Fatal(err)
	}
	changed, err := ResolveImageModel(ModelConfig{Image: &img})
	if err != nil {
		t.Fatal(err)
	}
	if changed.Digest == spec.Digest {
		t.Fatal("digest did not follow the component content")
	}
}

func TestResolveImageModelDigestCache(t *testing.T) {
	img := writeImageComponents(t, "cached-")
	cache, err := model.NewDigestCache([]string{filepath.Dir(img.Diffusion)})
	if err != nil {
		t.Fatal(err)
	}
	var opts CPUOptions
	opts.SetDigestCache(cache)
	strict, err := ResolveImageModel(ModelConfig{Image: &img})
	if err != nil {
		t.Fatal(err)
	}
	if cache.Len() != 0 {
		t.Fatal("strict resolve populated the cache")
	}
	first, err := ResolveImageModel(ModelConfig{Image: &img, Options: opts})
	if err != nil {
		t.Fatal(err)
	}
	if cache.Len() != len(first.Files) {
		t.Fatalf("cache holds %d of %d components", cache.Len(), len(first.Files))
	}
	second, err := ResolveImageModel(ModelConfig{Image: &img, Options: opts})
	if err != nil {
		t.Fatal(err)
	}
	if second.Digest != first.Digest || second.ID != first.ID || second.Digest != strict.Digest {
		t.Fatalf("cached identity %s/%s, strict %s", second.Digest, second.ID, strict.Digest)
	}

	// Replacing a component through an atomic rename changes its inode, so a
	// cached digest must not survive it.
	replacement := filepath.Join(t.TempDir(), "text.gguf")
	if err := os.WriteFile(replacement, []byte("cached-dit.gguf-different"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(replacement, img.TextEncoder); err != nil {
		t.Fatal(err)
	}
	changed, err := ResolveImageModel(ModelConfig{Image: &img, Options: opts})
	if err != nil {
		t.Fatal(err)
	}
	if changed.Digest == first.Digest {
		t.Fatal("replaced component reused the cached digest")
	}
	fresh, err := ResolveImageModel(ModelConfig{Image: &img})
	if err != nil {
		t.Fatal(err)
	}
	if changed.Digest != fresh.Digest {
		t.Fatalf("cached resolve %s != strict resolve %s", changed.Digest, fresh.Digest)
	}
}

func TestImageEstimate(t *testing.T) {
	img := writeImageComponents(t, "size-")
	spec, err := ResolveImageModel(ModelConfig{Image: &img})
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range spec.Files {
		if f.Size == 0 {
			t.Fatalf("empty component %+v", f)
		}
	}
	est := spec.EstimateMiB(512, 512)
	var weights uint64
	for _, f := range spec.Files {
		weights += (uint64(f.Size) + (1 << 20) - 1) >> 20
	}
	want := weights + uint64(float64(spec.Defaults.WorkingSetMiBPerMP)*0.262144)
	if est != want {
		t.Fatalf("estimate %d, want %d", est, want)
	}
	if spec.EstimateMiB(0, 0) >= est {
		t.Fatal("default 256x256 should estimate below 512x512")
	}
}

func newFakeImageManager(t *testing.T, f *fakeImage, configs ...ModelConfig) *Manager {
	t.Helper()
	m, err := newManager(configs, 0, &Manager{resolveImage: ResolveImageModel, openImage: f.open})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	return m
}

func imageConfig(t *testing.T, id string, keep time.Duration, queue int) ModelConfig {
	t.Helper()
	img := writeImageComponents(t, id)
	return ModelConfig{ID: id, Image: &img, Options: CPUOptions{Queue: queue, QueueTimeout: time.Second}, KeepAlive: keep}
}

func TestManagerImageLazyIdleUnload(t *testing.T) {
	f := &fakeImage{}
	m := newFakeImageManager(t, f, imageConfig(t, "img", 20*time.Millisecond, 1))
	if s := m.Status()["img"]; s.State != "registered" {
		t.Fatalf("started loaded: %+v", s)
	}
	res, err := m.GenerateImage(t.Context(), "img", ImageRequest{Prompt: "a cat", Seed: ptr(int64(9))})
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Images) != 1 || res.Seed != 42 || res.Usage.Steps != 1 {
		t.Fatalf("result %+v", res)
	}
	if len(res.Images[0].PNG) == 0 || res.Images[0].Width != 256 {
		t.Fatalf("image %+v", res.Images[0])
	}
	if f.count() != 1 || f.reqs[0].Steps != 1 || f.reqs[0].Width != 256 {
		t.Fatalf("native request %+v", f.reqs)
	}
	if s := m.Status()["img"]; s.State != "idle" || s.Loads != 1 || s.Runtime.Image == nil {
		t.Fatalf("status after request: %+v", s)
	}
	deadline := time.Now().Add(2 * time.Second)
	for m.Status()["img"].State != "registered" && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	if s := m.Status()["img"]; s.State != "registered" || s.Unloads != 1 {
		t.Fatalf("idle unload failed: %+v", s)
	}
	if f.closed() != 1 {
		t.Fatalf("native context closed %d times", f.closed())
	}
	// Image counters live on the replica, so they survive the unload.
	var metrics strings.Builder
	if err := m.WriteMetrics(&metrics); err != nil || !strings.Contains(metrics.String(), "tingly_infer_image_images_total") {
		t.Fatalf("image metrics lost after unload: %v", err)
	}
	// A later request loads again.
	if _, err := m.GenerateImage(t.Context(), "img", ImageRequest{Prompt: "again"}); err != nil {
		t.Fatal(err)
	}
	if s := m.Status()["img"]; s.Loads != 2 || s.Runtime == nil {
		t.Fatalf("reload failed: %+v", s)
	}
}

func TestManagerImageLRU(t *testing.T) {
	f := &fakeImage{}
	m := newFakeImageManager(t, f, imageConfig(t, "a", 0, 1), imageConfig(t, "b", 0, 1))
	m.max = 1
	for _, id := range []string{"a", "b"} {
		if _, err := m.GenerateImage(t.Context(), id, ImageRequest{Prompt: "x"}); err != nil {
			t.Fatal(err)
		}
	}
	if s := m.Status()["a"]; s.State != "registered" || s.Unloads != 1 {
		t.Fatalf("a not evicted: %+v", s)
	}
	if s := m.Status()["b"]; s.State != "idle" || s.Loads != 1 {
		t.Fatalf("b not loaded: %+v", s)
	}
}

func TestManagerImagePreload(t *testing.T) {
	f := &fakeImage{}
	cfg := imageConfig(t, "warm", 0, 1)
	cfg.Preload = true
	m := newFakeImageManager(t, f, cfg)
	if s := m.Status()["warm"]; s.State != "idle" || s.Loads != 1 {
		t.Fatalf("preload did not load: %+v", s)
	}
}

func TestManagerImageOneJobAndQueue(t *testing.T) {
	f := &fakeImage{}
	m := newFakeImageManager(t, f, imageConfig(t, "img", 0, 1))
	gate := make(chan struct{})
	f.mu.Lock()
	f.gate = gate
	f.mu.Unlock()

	first := make(chan error, 1)
	go func() {
		_, err := m.GenerateImage(t.Context(), "img", ImageRequest{Prompt: "first"})
		first <- err
	}()
	// Wait for the first request to hold the only slot.
	deadline := time.Now().Add(2 * time.Second)
	for f.count() == 0 && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	if f.count() != 1 {
		t.Fatal("first request did not reach the engine")
	}
	second := make(chan error, 1)
	go func() {
		_, err := m.GenerateImage(t.Context(), "img", ImageRequest{Prompt: "second"})
		second <- err
	}()
	waiting := func() int {
		s := m.Status()["img"]
		if s.Runtime == nil {
			return 0
		}
		return s.Runtime.Waiting
	}
	for waiting() == 0 && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	if s := m.Status()["img"]; s.Runtime == nil || s.Runtime.Waiting != 1 {
		t.Fatalf("second request did not queue: %+v", s.Runtime)
	}
	// The queue has one slot, so a third request is turned away.
	if _, err := m.GenerateImage(t.Context(), "img", ImageRequest{Prompt: "third"}); !errors.Is(err, ErrBusy) {
		t.Fatalf("third request: %v", err)
	}
	close(gate)
	if err := <-first; err != nil {
		t.Fatal(err)
	}
	if err := <-second; err != nil {
		t.Fatal(err)
	}
	if f.count() != 2 {
		t.Fatalf("engine calls %d", f.count())
	}
}

func TestManagerImageCancel(t *testing.T) {
	f := &fakeImage{}
	m := newFakeImageManager(t, f, imageConfig(t, "img", 0, 2))
	gate := make(chan struct{})
	defer close(gate)
	f.mu.Lock()
	f.gate = gate
	f.mu.Unlock()
	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan error, 1)
	go func() {
		_, err := m.GenerateImage(ctx, "img", ImageRequest{Prompt: "slow"})
		done <- err
	}()
	deadline := time.Now().Add(2 * time.Second)
	for f.count() == 0 && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	cancel()
	if err := <-done; !errors.Is(err, context.Canceled) {
		t.Fatalf("cancel error: %v", err)
	}
	if s := m.Status()["img"]; s.Runtime == nil || s.Runtime.Image.Stats.Canceled != 1 {
		t.Fatalf("cancel metric: %+v", s.Runtime)
	}
	// The context is reusable after cancellation.
	f.mu.Lock()
	f.gate = nil
	f.mu.Unlock()
	if _, err := m.GenerateImage(t.Context(), "img", ImageRequest{Prompt: "after"}); err != nil {
		t.Fatal(err)
	}
}

func TestImagePolicyRejections(t *testing.T) {
	f := &fakeImage{}
	cfg := imageConfig(t, "img", 0, 1)
	cfg.Image.Defaults.MaxWidth, cfg.Image.Defaults.MaxHeight = 512, 512
	cfg.Image.Defaults.MaxCount = 2
	m := newFakeImageManager(t, f, cfg)
	check := func(req ImageRequest, want string) {
		t.Helper()
		_, err := m.GenerateImage(t.Context(), "img", req)
		if !errors.Is(err, ErrPolicy) || !strings.Contains(err.Error(), want) {
			t.Fatalf("%q: %v", want, err)
		}
	}
	check(ImageRequest{Prompt: ""}, "prompt")
	check(ImageRequest{Prompt: "x", Width: 500}, "width")
	check(ImageRequest{Prompt: "x", Height: 0, Width: 1024}, "width")
	check(ImageRequest{Prompt: "x", Steps: -1}, "steps")
	check(ImageRequest{Prompt: "x", Count: 3}, "count")
	// Text and image capability rejections are symmetric.
	if _, err := m.Chat(t.Context(), "img", nil, contractsOptions(), nil); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("chat on image: %v", err)
	}
	if _, err := m.GenerateImage(t.Context(), "missing", ImageRequest{Prompt: "x"}); err == nil || !strings.Contains(err.Error(), "unknown model") {
		t.Fatalf("unknown model: %v", err)
	}
	if f.count() != 0 {
		t.Fatalf("policy rejection reached the engine %d times", f.count())
	}
}

func TestManagerImageReload(t *testing.T) {
	f := &fakeImage{}
	cfg := imageConfig(t, "img", 0, 1)
	m := newFakeImageManager(t, f, cfg)
	if _, err := m.GenerateImage(t.Context(), "img", ImageRequest{Prompt: "first"}); err != nil {
		t.Fatal(err)
	}
	next := cfg
	defaults := cfg.Image.Defaults
	defaults.Steps = 3
	next.Image = &ImageModel{Diffusion: cfg.Image.Diffusion, TextEncoder: cfg.Image.TextEncoder, VAE: cfg.Image.VAE, Library: cfg.Image.Library, Defaults: defaults}
	res, err := m.Reload(t.Context(), []ModelConfig{next}, 0)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Replaced) != 1 || res.Replaced[0] != "img" {
		t.Fatalf("reload result %+v", res)
	}
	if _, err := m.GenerateImage(t.Context(), "img", ImageRequest{Prompt: "second"}); err != nil {
		t.Fatal(err)
	}
	last := f.reqs[len(f.reqs)-1]
	if last.Steps != 3 {
		t.Fatalf("reloaded defaults not applied: %d", last.Steps)
	}
}

func TestManagerImageMetricsAndHandler(t *testing.T) {
	f := &fakeImage{}
	m := newFakeImageManager(t, f, imageConfig(t, "img", 0, 1))
	if _, err := m.GenerateImage(t.Context(), "img", ImageRequest{Prompt: "cat", Seed: ptr(int64(3))}); err != nil {
		t.Fatal(err)
	}
	var b strings.Builder
	if err := m.WriteMetrics(&b); err != nil {
		t.Fatal(err)
	}
	out := b.String()
	for _, want := range []string{"tingly_infer_image_requests_total", "tingly_infer_image_images_total", "tingly_infer_image_step_seconds_count", "tingly_infer_image_megapixels_total"} {
		if !strings.Contains(out, want) {
			t.Fatalf("metrics missing %s", want)
		}
	}

	// The reloadable handler advertises and serves image models.
	rec := httptest.NewRecorder()
	req := httptest.NewRequest("GET", "/v1/models", nil)
	m.ServeHTTP(rec, req)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), `"img"`) {
		t.Fatalf("/v1/models: %d %s", rec.Code, rec.Body.String())
	}
	body := `{"model":"img","prompt":"cat","size":"256x256","n":1,"response_format":"b64_json"}`
	rec = httptest.NewRecorder()
	req = httptest.NewRequest("POST", "/v1/images/generations", strings.NewReader(body))
	m.ServeHTTP(rec, req)
	if rec.Code != 200 {
		t.Fatalf("image HTTP: %d %s", rec.Code, rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), `"b64_json"`) {
		t.Fatalf("image HTTP body: %s", rec.Body.String())
	}
	// Chat on an image model is a capability error, not a crash.
	rec = httptest.NewRecorder()
	req = httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"img","messages":[{"role":"user","content":"hi"}]}`))
	m.ServeHTTP(rec, req)
	if rec.Code == 200 {
		t.Fatal("chat served by an image model")
	}
}

func TestImageContextOptions(t *testing.T) {
	single := ImageSpec{Files: []ImageFile{
		{Role: "diffusion", Path: "/m/sd.gguf"}, {Role: "vae", Path: "/m/vae.safetensors"},
	}}
	c := imageContextOptions(single)
	if c.ModelPath != "/m/sd.gguf" || c.DiffusionModelPath != "" || c.VAEPath != "/m/vae.safetensors" {
		t.Fatalf("single-file checkpoint mapped as split: %+v", c)
	}
	split := ImageSpec{Files: []ImageFile{
		{Role: "diffusion", Path: "/m/dit.gguf"}, {Role: "text", Path: "/m/te.gguf"},
		{Role: "vision", Path: "/m/mmproj.gguf"}, {Role: "vae", Path: "/m/vae.safetensors"},
	}, Extra: map[string]string{"model_args": "qwen_image_zero_cond_t=true", "n_threads": "4"}}
	c = imageContextOptions(split)
	if c.ModelPath != "" || c.DiffusionModelPath != "/m/dit.gguf" || c.LLMPath != "/m/te.gguf" || c.LLMVisionPath != "/m/mmproj.gguf" {
		t.Fatalf("split model mapped wrong: %+v", c)
	}
	if len(c.Extra) != 2 || c.Extra[0].Key == "" {
		t.Fatalf("extra options %+v", c.Extra)
	}
}

// Isolation is accepted for image models, and its timeouts are validated the
// same way as for text models.
func TestImageIsolationValidation(t *testing.T) {
	cfg := imageConfig(t, "img", 0, 1)
	cfg.Options.Isolation = &Isolation{HangTimeout: -1}
	m := &Manager{resolveImage: ResolveImageModel, openImage: (&fakeImage{}).open}
	if _, err := m.services([]ModelConfig{cfg}); err == nil || !strings.Contains(err.Error(), "negative") {
		t.Fatalf("invalid timeouts accepted: %v", err)
	}
	cfg.Options.Isolation = &Isolation{}
	if _, err := m.services([]ModelConfig{cfg}); err != nil {
		t.Fatalf("isolation rejected: %v", err)
	}
}

// A synthesized zero GPU layer count (the JSON catalog always writes it) must
// not clear an image replica's device or shared device budget.
func TestImageReplicaKeepsBudget(t *testing.T) {
	budget, err := memory.NewDeviceBudget(4096, 512)
	if err != nil {
		t.Fatal(err)
	}
	base := CPUOptions{Devices: "CUDA0", DeviceBudget: budget}
	zero := 0
	o, err := imageOptions(imageReplica(base, Replica{OffloadLayers: &zero}))
	if err != nil {
		t.Fatal(err)
	}
	if o.DeviceBudget != budget || o.Devices != "CUDA0" || o.Split != "" {
		t.Fatalf("budget cleared: %+v", o)
	}
	o, err = imageOptions(imageReplica(base, Replica{Devices: "CUDA1", Split: "2"}))
	if err != nil {
		t.Fatal(err)
	}
	if o.Devices != "CUDA1" || o.Split != "2" || o.DeviceBudget != budget {
		t.Fatalf("placement override: %+v", o)
	}
}

// A non-probe load failure still reports a failed probe, so /healthz never
// shows an ok probe next to a load error.
func TestManagerImageLoadFailureStatus(t *testing.T) {
	cfg := imageConfig(t, "img", 0, 1)
	m, err := newManager([]ModelConfig{cfg}, 0, &Manager{
		resolveImage: ResolveImageModel,
		openImage: func(ImageSpec, CPUOptions) (*endpoint, error) {
			return nil, errors.New("reservation refused")
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if _, err := m.GenerateImage(t.Context(), "img", ImageRequest{Prompt: "x"}); err == nil {
		t.Fatal("load failure accepted")
	}
	s := m.Status()["img"]
	if s.Probe == nil || s.Probe.State != "failed" || !strings.Contains(s.LoadError, "reservation refused") {
		t.Fatalf("status %+v", s)
	}
}

func ptr[T any](v T) *T { return &v }

// testPNG encodes a w×h image. A nil fill paints every pixel mid-gray.
func testPNG(t *testing.T, w, h int, fill func(x, y int) color.NRGBA) []byte {
	t.Helper()
	if fill == nil {
		fill = func(int, int) color.NRGBA { return color.NRGBA{R: 128, G: 128, B: 128, A: 255} }
	}
	m := image.NewNRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			m.SetNRGBA(x, y, fill(x, y))
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, m); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func TestImageEditPolicy(t *testing.T) {
	f := &fakeImage{}
	cfg := imageConfig(t, "img", 0, 1)
	cfg.Image.Defaults.MaxWidth, cfg.Image.Defaults.MaxHeight = 512, 512
	m := newFakeImageManager(t, f, cfg)
	initPNG := testPNG(t, 100, 60, nil)
	big := make([]byte, server.MaxImageInputBytes+1)
	check := func(req ImageRequest, want string) {
		t.Helper()
		_, err := m.GenerateImage(t.Context(), "img", req)
		if !errors.Is(err, ErrPolicy) || !strings.Contains(err.Error(), want) {
			t.Fatalf("%q: %v", want, err)
		}
	}
	check(ImageRequest{Prompt: "x", InitImage: initPNG, Count: 2}, "count must be 1")
	check(ImageRequest{Prompt: "x", Mask: initPNG}, "mask requires an init image")
	check(ImageRequest{Prompt: "x", Strength: .5}, "strength requires an init image")
	check(ImageRequest{Prompt: "x", InitImage: initPNG, Strength: 1.5}, "strength")
	check(ImageRequest{Prompt: "x", InitImage: []byte("not a png")}, "init image")
	check(ImageRequest{Prompt: "x", InitImage: initPNG, Mask: []byte("not a png")}, "mask")
	check(ImageRequest{Prompt: "x", InitImage: big}, "exceeds")
	check(ImageRequest{Prompt: "x", InitImage: initPNG, Mask: big}, "exceeds")
	if f.count() != 0 {
		t.Fatalf("policy rejection reached the engine %d times", f.count())
	}

	// An omitted size follows the init image, rounded to 16 pixels; the
	// strength defaults to the library value and crosses to the engine.
	if _, err := m.GenerateImage(t.Context(), "img", ImageRequest{Prompt: "edit", InitImage: initPNG, Strength: .5}); err != nil {
		t.Fatal(err)
	}
	if _, err := m.GenerateImage(t.Context(), "img", ImageRequest{Prompt: "edit again", InitImage: initPNG}); err != nil {
		t.Fatal(err)
	}
	first, second := f.reqs[0], f.reqs[1]
	if first.Width != 96 || first.Height != 64 || first.Strength != .5 {
		t.Fatalf("derived request %+v", first)
	}
	if !bytes.Equal(first.InitImage, initPNG) || len(first.Mask) != 0 {
		t.Fatalf("init image lost")
	}
	if second.Strength != defaultImageStrength {
		t.Fatalf("default strength %v", second.Strength)
	}

	// An omitted size is scaled into the model box instead of failing, and a
	// single supplied dimension derives the other from the image aspect.
	large := testPNG(t, 1200, 800, nil)
	if _, err := m.GenerateImage(t.Context(), "img", ImageRequest{Prompt: "large", InitImage: large}); err != nil {
		t.Fatal(err)
	}
	if got := f.reqs[2]; got.Width != 512 || got.Height != 336 {
		t.Fatalf("scaled size %dx%d", got.Width, got.Height)
	}
	if _, err := m.GenerateImage(t.Context(), "img", ImageRequest{Prompt: "width", InitImage: initPNG, Width: 256}); err != nil {
		t.Fatal(err)
	}
	if got := f.reqs[3]; got.Width != 256 || got.Height != 160 {
		t.Fatalf("aspect size %dx%d", got.Width, got.Height)
	}
}

func contractsOptions() contracts.ChatOptions { return contracts.ChatOptions{} }

// Cancelling an img2img request still stops the native call; the init image
// and strength do not change the cancellation path.
func TestManagerImageEditCancel(t *testing.T) {
	f := &fakeImage{}
	m := newFakeImageManager(t, f, imageConfig(t, "img", 0, 2))
	gate := make(chan struct{})
	defer close(gate)
	f.mu.Lock()
	f.gate = gate
	f.mu.Unlock()
	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan error, 1)
	initPNG := testPNG(t, 32, 32, nil)
	go func() {
		_, err := m.GenerateImage(ctx, "img", ImageRequest{Prompt: "edit", InitImage: initPNG, Strength: .5})
		done <- err
	}()
	deadline := time.Now().Add(2 * time.Second)
	for f.count() == 0 && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	if f.count() != 1 {
		t.Fatal("edit request did not reach the engine")
	}
	cancel()
	if err := <-done; !errors.Is(err, context.Canceled) {
		t.Fatalf("cancel error: %v", err)
	}
	if s := m.Status()["img"]; s.Runtime == nil || s.Runtime.Image.Stats.Canceled != 1 {
		t.Fatalf("cancel metric: %+v", s.Runtime)
	}
}
