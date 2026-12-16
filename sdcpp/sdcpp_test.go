package sdcpp

import (
	"bytes"
	"context"
	"errors"
	"image"
	"image/color"
	"image/png"
	"sync"
	"testing"
	"time"
)

// fakeAPI stands in for the shared library. Option handles map to the keys
// set on them; generate is the behaviour of sd_generate_image.
type fakeAPI struct {
	mu          sync.Mutex
	next        uintptr
	opts        map[uintptr]map[string]any
	purpose     map[uintptr]string
	freed       map[uintptr]bool
	progress    map[uintptr]func(Progress)
	cancels     []int32
	results     map[uintptr][]rawImage
	tensors     map[uintptr]fakeTensor
	tensorFreed map[uintptr]bool
	reject      string // key whose setter fails with StatusUnknownKey
	probed      []map[string]any
	probeStatus Status
	ctxFreed    int
	cancelCh    chan struct{}
	generate    func(f *fakeAPI, ctx uintptr, opt map[string]any) (Status, []rawImage)
}

func newFake() *fakeAPI {
	return &fakeAPI{
		opts: map[uintptr]map[string]any{}, purpose: map[uintptr]string{},
		freed: map[uintptr]bool{}, progress: map[uintptr]func(Progress){},
		results: map[uintptr][]rawImage{}, cancelCh: make(chan struct{}, 4),
		tensors: map[uintptr]fakeTensor{}, tensorFreed: map[uintptr]bool{},
	}
}

// fakeTensor is the fake's copy of one sd_tensor_t.
type fakeTensor struct {
	typ   int32
	shape []int64
	data  []byte
}

func (f *fakeAPI) alloc(p string) uintptr {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.next++
	f.opts[f.next], f.purpose[f.next] = map[string]any{}, p
	return f.next
}
func (f *fakeAPI) ctxOptCreate() uintptr    { return f.alloc("ctx") }
func (f *fakeAPI) imgGenOptCreate() uintptr { return f.alloc("img") }
func (f *fakeAPI) optFree(o uintptr)        { f.mu.Lock(); f.freed[o] = true; f.mu.Unlock() }
func (f *fakeAPI) set(o uintptr, k string, v any) Status {
	f.mu.Lock()
	defer f.mu.Unlock()
	if k == f.reject {
		return StatusUnknownKey
	}
	f.opts[o][k] = v
	return StatusOK
}
func (f *fakeAPI) optSetBool(o uintptr, k string, v bool) Status     { return f.set(o, k, v) }
func (f *fakeAPI) optSetInt(o uintptr, k string, v int64) Status     { return f.set(o, k, v) }
func (f *fakeAPI) optSetFloat(o uintptr, k string, v float64) Status { return f.set(o, k, v) }
func (f *fakeAPI) optSetString(o uintptr, k string, v string) Status { return f.set(o, k, v) }
func (f *fakeAPI) optSetTensor(o uintptr, k string, t uintptr) Status {
	f.mu.Lock()
	defer f.mu.Unlock()
	if k == f.reject {
		return StatusUnknownKey
	}
	tensor, ok := f.tensors[t]
	if !ok {
		return StatusInvalidArgument
	}
	f.opts[o][k] = tensor
	return StatusOK
}
func (f *fakeAPI) tensorCreate(typ int32, shape []int64, data []byte) uintptr {
	n := 1
	for _, d := range shape {
		if d <= 0 {
			return 0
		}
		n *= int(d)
	}
	if typ != tensorU8 || len(data) != n {
		return 0
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	f.next++
	f.tensors[f.next] = fakeTensor{typ: typ, shape: append([]int64(nil), shape...), data: append([]byte(nil), data...)}
	return f.next
}
func (f *fakeAPI) tensorFree(t uintptr) {
	f.mu.Lock()
	delete(f.tensors, t)
	f.tensorFreed[t] = true
	f.mu.Unlock()
}
func (f *fakeAPI) ctxCreate(opt uintptr, out *uintptr) Status {
	if f.purpose[opt] != "ctx" {
		return StatusInvalidArgument
	}
	*out = f.alloc("sd_ctx")
	return StatusOK
}
func (f *fakeAPI) ctxFree(uintptr) { f.mu.Lock(); f.ctxFreed++; f.mu.Unlock() }
func (f *fakeAPI) setProgress(ctx uintptr, fn func(Progress)) Status {
	f.mu.Lock()
	defer f.mu.Unlock()
	if fn == nil {
		delete(f.progress, ctx)
	} else {
		f.progress[ctx] = fn
	}
	return StatusOK
}
func (f *fakeAPI) emit(ctx uintptr, p Progress) {
	f.mu.Lock()
	fn := f.progress[ctx]
	f.mu.Unlock()
	if fn != nil {
		fn(p)
	}
}
func (f *fakeAPI) modelOptionsForGeneration(_ uintptr, opt uintptr, kind int32) Status {
	if f.purpose[opt] != "ctx" || kind != resultImage {
		return StatusInvalidArgument
	}
	f.mu.Lock()
	f.probed = append(f.probed, f.opts[opt])
	f.mu.Unlock()
	return f.probeStatus
}
func (f *fakeAPI) generateImage(ctx, opt uintptr, out *uintptr) Status {
	if f.purpose[opt] != "img" {
		return StatusInvalidArgument
	}
	st, imgs := f.generate(f, ctx, f.opts[opt])
	if st == StatusOK {
		*out = f.alloc("result")
		f.mu.Lock()
		f.results[*out] = imgs
		f.mu.Unlock()
	}
	return st
}
func (f *fakeAPI) cancel(_ uintptr, mode int32) {
	f.mu.Lock()
	f.cancels = append(f.cancels, mode)
	f.mu.Unlock()
	if mode == cancelAll {
		select {
		case f.cancelCh <- struct{}{}:
		default:
		}
	}
}
func (f *fakeAPI) resultImages(r uintptr) []rawImage { return f.results[r] }
func (f *fakeAPI) resultFree(r uintptr)              { f.mu.Lock(); f.freed[r] = true; f.mu.Unlock() }
func (f *fakeAPI) lastError() string                 { return "fake diagnostic" }
func (f *fakeAPI) version() string                   { return "fake" }
func (f *fakeAPI) commit() string                    { return "0000000" }
func (f *fakeAPI) systemInfo() string                { return "" }
func (f *fakeAPI) devices() string                   { return "CPU\tfake" }
func (f *fakeAPI) deviceMemory(string) (uint64, uint64, bool) {
	return 0, 0, false
}
func (f *fakeAPI) setLog(func(int, string)) {}

func solid(w, h int, v byte) rawImage {
	pix := bytes.Repeat([]byte{v}, 3*w*h)
	return rawImage{typ: tensorU8, dims: []int64{3, int64(w), int64(h)}, pix: pix, generationDGL: "fn main() {}"}
}

func openFake(t *testing.T, f *fakeAPI) *Context {
	t.Helper()
	c, err := (&Library{api: f}).NewContext(ContextOptions{
		DiffusionModelPath: "/m/dit.gguf", LLMPath: "/m/te.gguf", VAEPath: "/m/vae.safetensors",
		Threads: 4, DiffusionFlashAttn: true, Extra: []Option{{"enable_mmap", true}},
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Close() })
	return c
}

func TestGenerateMapsOptionsAndCopiesImages(t *testing.T) {
	f := newFake()
	var got map[string]any
	f.generate = func(f *fakeAPI, ctx uintptr, opt map[string]any) (Status, []rawImage) {
		got = opt
		for i := int64(0); i <= 2; i++ {
			f.emit(ctx, Progress{Stage: "sampling", Completed: i, Total: 2})
		}
		return StatusOK, []rawImage{solid(4, 2, 7), solid(4, 2, 9)}
	}
	c := openFake(t, f)
	ctxOpts := f.opts[1]
	for k, want := range map[string]any{
		"diffusion_model_path": "/m/dit.gguf", "llm_path": "/m/te.gguf", "vae_path": "/m/vae.safetensors",
		"n_threads": int64(4), "diffusion_flash_attn": true, "enable_mmap": true,
	} {
		if ctxOpts[k] != want {
			t.Errorf("context %s = %v, want %v", k, ctxOpts[k], want)
		}
	}
	if !f.freed[1] {
		t.Error("context options not freed")
	}

	seed := int64(42)
	var steps []int64
	res, err := c.Generate(context.Background(), Request{
		Prompt: "a cat", NegativePrompt: "blurry", Width: 4, Height: 2, Steps: 2,
		CFG: 2.5, Seed: &seed, Sampler: "euler", Count: 2,
	}, func(p Progress) { steps = append(steps, p.Completed) })
	if err != nil {
		t.Fatal(err)
	}
	for k, want := range map[string]any{
		"prompt": "a cat", "negative_prompt": "blurry", "width": int64(4), "height": int64(2),
		"sample.steps": int64(2), "sample.guidance.txt_cfg": 2.5, "seed": int64(42),
		"sample.method": "euler", "batch_count": int64(2),
	} {
		if got[k] != want {
			t.Errorf("request %s = %v, want %v", k, got[k], want)
		}
	}
	if _, ok := got["sample.scheduler"]; ok {
		t.Error("empty scheduler must stay unset")
	}
	if len(steps) != 3 || steps[2] != 2 {
		t.Errorf("progress %v", steps)
	}
	if res.Seed != 42 || len(res.Images) != 2 || res.Images[1].Pix[0] != 9 || res.Images[0].Width != 4 {
		t.Fatalf("result %+v", res)
	}
	var buf bytes.Buffer
	if err := res.Images[0].PNG(&buf); err != nil {
		t.Fatal(err)
	}
	if m, err := png.Decode(&buf); err != nil || m.Bounds().Dx() != 4 || m.Bounds().Dy() != 2 {
		t.Fatalf("png %v %v", m, err)
	}
	for h, p := range f.purpose {
		if (p == "img" || p == "result") && !f.freed[h] {
			t.Errorf("%s handle %d leaked", p, h)
		}
	}
}

func TestContextEagerLoadAndProbe(t *testing.T) {
	f := newFake()
	c, err := (&Library{api: f}).NewContext(ContextOptions{ModelPath: "/m/sd.gguf", EagerLoad: true})
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	if f.opts[1]["eager_load"] != true {
		t.Fatalf("eager_load not set: %+v", f.opts[1])
	}
	if err := c.Probe(ContextOptions{ModelPath: "/m/sd.gguf", EagerLoad: true}); err != nil {
		t.Fatal(err)
	}
	if len(f.probed) != 1 || f.probed[0]["model_path"] != "/m/sd.gguf" || f.probed[0]["eager_load"] != true {
		t.Fatalf("probe options %+v", f.probed)
	}
	f.probeStatus = StatusLoadFailed
	err = c.Probe(ContextOptions{ModelPath: "/m/bad.gguf"})
	var e *Error
	if !errors.As(err, &e) || e.Status != StatusLoadFailed || e.Op != "sd_ctx_set_model_options_for_generation" {
		t.Fatalf("failed probe: %v", err)
	}
}

func TestGenerateRandomSeed(t *testing.T) {
	f := newFake()
	var seeds []any
	f.generate = func(_ *fakeAPI, _ uintptr, opt map[string]any) (Status, []rawImage) {
		seeds = append(seeds, opt["seed"])
		return StatusOK, []rawImage{solid(1, 1, 0)}
	}
	c := openFake(t, f)
	r1, err := c.Generate(context.Background(), Request{Prompt: "x"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if r1.Seed < 0 || seeds[0] != r1.Seed {
		t.Fatalf("seed %d sent %v", r1.Seed, seeds[0])
	}
}

func TestGenerateCancel(t *testing.T) {
	f := newFake()
	started := make(chan struct{})
	f.generate = func(f *fakeAPI, _ uintptr, _ map[string]any) (Status, []rawImage) {
		close(started)
		<-f.cancelCh
		return StatusCancelled, nil
	}
	c := openFake(t, f)
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error)
	go func() {
		_, err := c.Generate(ctx, Request{Prompt: "x"}, nil)
		done <- err
	}()
	<-started
	if _, err := c.Generate(context.Background(), Request{Prompt: "y"}, nil); !errors.Is(err, ErrBusy) {
		t.Fatalf("concurrent generate: %v", err)
	}
	cancel()
	select {
	case err := <-done:
		if !errors.Is(err, ErrCancelled) || !errors.Is(err, context.Canceled) {
			t.Fatalf("err %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("generate did not return after cancel")
	}
	n := len(f.cancels)
	if n < 2 || f.cancels[0] != cancelAll || f.cancels[n-1] != cancelReset {
		t.Fatalf("cancel calls %v", f.cancels)
	}
	// The context is reusable after a cancellation.
	f.generate = func(*fakeAPI, uintptr, map[string]any) (Status, []rawImage) {
		return StatusOK, []rawImage{solid(1, 1, 1)}
	}
	if _, err := c.Generate(context.Background(), Request{Prompt: "z"}, nil); err != nil {
		t.Fatal(err)
	}
	if len(f.cancels) != n {
		t.Fatalf("uncancelled call touched cancel: %v", f.cancels)
	}
}

// TestCancelBeforeStart covers a cancel issued before the native call starts
// that upstream clears on start: the repeated cancel still stops it.
func TestCancelBeforeStart(t *testing.T) {
	f := newFake()
	f.generate = func(f *fakeAPI, _ uintptr, _ map[string]any) (Status, []rawImage) {
		// Wait for the first cancel, then drop it, as a flag reset on
		// start would. Only a repeated cancel can stop this call.
		<-f.cancelCh
		select {
		case <-f.cancelCh:
			return StatusCancelled, nil
		case <-time.After(5 * time.Second):
			return StatusOK, []rawImage{solid(1, 1, 0)}
		}
	}
	c := openFake(t, f)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	// Generate rejects an already-done context up front; cancel right after
	// the up-front check instead by wrapping ctx.
	_, err := c.Generate(lateCancel{ctx}, Request{Prompt: "x"}, nil)
	if !errors.Is(err, ErrCancelled) {
		t.Fatalf("err %v", err)
	}
}

// lateCancel reports no error on its first Err call, so Generate passes its
// up-front check and the cancel races the start of the native call.
type lateCancel struct{ context.Context }

func (lateCancel) Err() error { return nil }

func TestErrors(t *testing.T) {
	f := newFake()
	f.reject = "llm_path"
	_, err := (&Library{api: f}).NewContext(ContextOptions{LLMPath: "x"})
	var e *Error
	if !errors.As(err, &e) || e.Status != StatusUnknownKey || e.Detail != "fake diagnostic" {
		t.Fatalf("setter error %v", err)
	}

	f = newFake()
	f.generate = func(*fakeAPI, uintptr, map[string]any) (Status, []rawImage) { return StatusOutOfMemory, nil }
	c := openFake(t, f)
	if _, err := c.Generate(context.Background(), Request{Prompt: "x"}, nil); !errors.Is(err, ErrOutOfMemory) {
		t.Fatalf("oom %v", err)
	}
	if _, err := c.Generate(context.Background(), Request{Prompt: "x", Extra: []Option{{"k", []int{1}}}}, nil); err == nil {
		t.Fatal("unsupported option type accepted")
	}
	f.generate = func(*fakeAPI, uintptr, map[string]any) (Status, []rawImage) {
		return StatusOK, []rawImage{{typ: tensorU8, dims: []int64{3, 2, 2}, pix: make([]byte, 5)}}
	}
	if _, err := c.Generate(context.Background(), Request{Prompt: "x"}, nil); err == nil {
		t.Fatal("short tensor accepted")
	}
	if err := c.Close(); err != nil {
		t.Fatal(err)
	}
	c.Close()
	if f.ctxFreed != 1 {
		t.Fatalf("ctx freed %d times", f.ctxFreed)
	}
	if _, err := c.Generate(context.Background(), Request{Prompt: "x"}, nil); !errors.Is(err, ErrClosed) {
		t.Fatalf("after close %v", err)
	}
}

func TestLoadMissing(t *testing.T) {
	if _, err := Load(t.TempDir()); err == nil {
		t.Fatal("empty directory loaded")
	}
}

// encodePNG returns a PNG of w×h. fill receives the pixel coordinates.
func encodePNG(t *testing.T, w, h int, fill func(x, y int) color.NRGBA) []byte {
	t.Helper()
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

// TestGenerateInitImageAndMask proves the input images cross the binding as
// U8 [channels,width,height] tensors, and that the temporary handles are
// released after the option retains them.
func TestGenerateInitImageAndMask(t *testing.T) {
	f := newFake()
	var got map[string]any
	f.generate = func(_ *fakeAPI, _ uintptr, opt map[string]any) (Status, []rawImage) {
		got = opt
		return StatusOK, []rawImage{solid(4, 3, 1)}
	}
	c := openFake(t, f)
	initPNG := encodePNG(t, 4, 3, func(x, y int) color.NRGBA {
		return color.NRGBA{R: uint8(10 * x), G: uint8(20 * y), B: 30, A: 255}
	})
	maskPNG := encodePNG(t, 4, 3, func(x, _ int) color.NRGBA {
		if x < 2 {
			return color.NRGBA{A: 255}
		}
		return color.NRGBA{}
	})
	seed := int64(1)
	if _, err := c.Generate(context.Background(), Request{
		Prompt: "edit", Width: 4, Height: 3, Steps: 1, CFG: 1, Seed: &seed,
		InitImage: initPNG, Mask: maskPNG, Strength: .5,
	}, nil); err != nil {
		t.Fatal(err)
	}
	initTensor, ok := got["init_image"].(fakeTensor)
	if !ok || initTensor.typ != tensorU8 || len(initTensor.shape) != 3 ||
		initTensor.shape[0] != 3 || initTensor.shape[1] != 4 || initTensor.shape[2] != 3 {
		t.Fatalf("init tensor %+v", got["init_image"])
	}
	maskTensor, ok := got["mask_image"].(fakeTensor)
	if !ok || maskTensor.typ != tensorU8 || len(maskTensor.shape) != 3 ||
		maskTensor.shape[0] != 1 || maskTensor.shape[1] != 4 || maskTensor.shape[2] != 3 {
		t.Fatalf("mask tensor %+v", got["mask_image"])
	}
	if maskTensor.data[0] != 0 || maskTensor.data[3] != 255 {
		t.Fatalf("mask pixels %v", maskTensor.data)
	}
	if got["strength"] != .5 {
		t.Fatalf("strength %v", got["strength"])
	}
	f.mu.Lock()
	left := len(f.tensors)
	f.mu.Unlock()
	if left != 0 {
		t.Fatalf("%d input tensors leaked", left)
	}

	// Input errors are request errors, not backend failures.
	if _, err := c.Generate(context.Background(), Request{Prompt: "x", Mask: maskPNG}, nil); !errors.Is(err, ErrInvalidImage) {
		t.Fatalf("mask without init: %v", err)
	}
	if _, err := c.Generate(context.Background(), Request{Prompt: "x", InitImage: []byte("not an image")}, nil); !errors.Is(err, ErrInvalidImage) {
		t.Fatalf("invalid init: %v", err)
	}
	if _, err := c.Generate(context.Background(), Request{Prompt: "x", InitImage: initPNG, Mask: []byte("not a mask")}, nil); !errors.Is(err, ErrInvalidImage) {
		t.Fatalf("invalid mask: %v", err)
	}
}
