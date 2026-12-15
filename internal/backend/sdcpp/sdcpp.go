package sdcpp

import (
	"context"
	"crypto/rand"
	"encoding/binary"
	"errors"
	"fmt"
	"image"
	"image/png"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/ggml"
)

// cancelRepeat is how often a cancellation is re-issued while the native
// call has not returned.
const cancelRepeat = 100 * time.Millisecond

// Library is one loaded stable-diffusion.cpp shared library.
type Library struct {
	api api
}

// LibraryFile is the platform file name of the shared library.
func LibraryFile() string {
	switch runtime.GOOS {
	case "windows":
		return "stable-diffusion.dll"
	case "darwin", "ios":
		return "libstable-diffusion.dylib"
	default:
		return "libstable-diffusion.so"
	}
}

// Load opens the library at path, a file or a directory holding LibraryFile.
// The directory must be trusted: the library and its bundled ggml backends
// run with the privileges of the process.
func Load(path string) (*Library, error) {
	// LoadLibraryEx with LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR needs an absolute
	// path, and the backend directory is derived from it.
	path, err := filepath.Abs(path)
	if err != nil {
		return nil, fmt.Errorf("sdcpp: %w", err)
	}
	if fi, err := os.Stat(path); err != nil {
		return nil, fmt.Errorf("sdcpp: %w", err)
	} else if fi.IsDir() {
		path = filepath.Join(path, LibraryFile())
	}
	var lib *Library
	// Refuse a second, different ggml build in this process. Isolated image
	// instances load sd.cpp in their own worker, so the two engines never
	// share an address space.
	err = ggml.Guard("sdcpp", filepath.Dir(path), func() error {
		a, err := openNative(path)
		if err != nil {
			return err
		}
		lib = &Library{api: a}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return lib, nil
}

// Version returns sd_version and sd_commit.
func (l *Library) Version() (version, commit string) { return l.api.version(), l.api.commit() }

// SystemInfo returns sd_get_system_info, the compiled CPU features and backends.
func (l *Library) SystemInfo() string { return l.api.systemInfo() }

// Devices lists ggml backend devices, one "name<TAB>description" per line.
func (l *Library) Devices() string { return l.api.devices() }

// DeviceMemory reports free and total bytes of a device named by Devices.
func (l *Library) DeviceMemory(name string) (free, total uint64, ok bool) {
	return l.api.deviceMemory(name)
}

// SetLogger routes the process-wide native log to fn; nil restores the
// library's console output. Levels follow sd_log_level_t (0 debug .. 4 error).
func (l *Library) SetLogger(fn func(level int, text string)) { l.api.setLog(fn) }

// Option is one raw sd_opt key. Value must be bool, int, int64, float32,
// float64 or string, matching the key's setter type in upstream
// docs/guides/c_api.md.
type Option struct {
	Key   string
	Value any
}

// ContextOptions selects the model files and execution settings of one
// context. Empty fields keep library defaults. A single-file checkpoint sets
// ModelPath; split models such as Qwen-Image set DiffusionModelPath, LLMPath
// and VAEPath.
type ContextOptions struct {
	ModelPath, DiffusionModelPath, VAEPath, LLMPath string
	CLIPLPath, CLIPGPath, T5XXLPath                 string
	// LLMVisionPath selects the mmproj vision encoder of Edit models.
	LLMVisionPath string
	Threads       int
	// Backend and ParamsBackend take device assignment specs, e.g. "CUDA0";
	// MaxVRAM and MaxRAM take budgets understood by the library, e.g. "12G".
	Backend, ParamsBackend, MaxVRAM, MaxRAM string
	DiffusionFlashAttn                      bool
	// EagerLoad makes sd.cpp read the weights into residency while it loads
	// the components, instead of leaving parameters to their first use. The
	// components are still loaded by the first generation (or an explicit
	// probe); the runtime warms preloaded models with one small generation.
	EagerLoad bool
	Extra     []Option
}

func (o ContextOptions) options() []Option {
	var out []Option
	str := func(k, v string) {
		if v != "" {
			out = append(out, Option{k, v})
		}
	}
	str("model_path", o.ModelPath)
	str("diffusion_model_path", o.DiffusionModelPath)
	str("vae_path", o.VAEPath)
	str("llm_path", o.LLMPath)
	str("llm_vision_path", o.LLMVisionPath)
	str("clip_l_path", o.CLIPLPath)
	str("clip_g_path", o.CLIPGPath)
	str("t5xxl_path", o.T5XXLPath)
	if o.Threads > 0 {
		out = append(out, Option{"n_threads", o.Threads})
	}
	str("backend", o.Backend)
	str("params_backend", o.ParamsBackend)
	str("max_vram", o.MaxVRAM)
	str("max_ram", o.MaxRAM)
	if o.DiffusionFlashAttn {
		out = append(out, Option{"diffusion_flash_attn", true})
	}
	if o.EagerLoad {
		out = append(out, Option{"eager_load", true})
	}
	return append(out, o.Extra...)
}

// Request is one image generation call. Zero values keep library or model
// defaults: 512x512, 20 steps, model-selected sampler and scheduler, CFG 7,
// strength 0.75, one image. CFG 1 disables guidance; a key that needs an
// explicit zero goes in Extra.
type Request struct {
	Prompt, NegativePrompt string
	Width, Height, Steps   int
	CFG, FlowShift         float64
	// Seed nil draws a random seed, which Result reports.
	Seed               *int64
	Sampler, Scheduler string
	Count              int
	// InitImage starts from a PNG or JPEG (img2img). The library fits it to
	// Width×Height; Strength selects how many of the steps repaint it.
	InitImage []byte
	// Mask restricts regeneration to its white or transparent pixels and
	// requires InitImage. It is fitted to the output size like InitImage.
	Mask []byte
	// Strength is the denoising strength of an img2img call in (0,1]; zero
	// keeps the library default of 0.75. It is ignored without InitImage.
	Strength float64
	Extra    []Option
}

func (r Request) options(seed int64) []Option {
	out := []Option{{"prompt", r.Prompt}, {"seed", seed}}
	if r.NegativePrompt != "" {
		out = append(out, Option{"negative_prompt", r.NegativePrompt})
	}
	ints := []struct {
		k string
		v int
	}{{"width", r.Width}, {"height", r.Height}, {"sample.steps", r.Steps}, {"batch_count", r.Count}}
	for _, kv := range ints {
		if kv.v > 0 {
			out = append(out, Option{kv.k, kv.v})
		}
	}
	if r.CFG > 0 {
		out = append(out, Option{"sample.guidance.txt_cfg", r.CFG})
	}
	if r.FlowShift > 0 {
		out = append(out, Option{"sample.flow_shift", r.FlowShift})
	}
	if r.Sampler != "" {
		out = append(out, Option{"sample.method", r.Sampler})
	}
	if r.Scheduler != "" {
		out = append(out, Option{"sample.scheduler", r.Scheduler})
	}
	if r.Strength > 0 {
		out = append(out, Option{"strength", r.Strength})
	}
	return append(out, r.Extra...)
}

// Progress is one native progress event. Sampling reports Completed of Total
// steps per pass; Pass counts from 1 across the images of a batch.
type Progress struct {
	Stage, Detail, Unit string
	Completed, Total    int64
	Pass                int
	StepSeconds         float64
}

// Image is an 8-bit image with interleaved channels, row-major from the top
// left: the pixel (x, y) starts at (y*Width+x)*Channels.
type Image struct {
	Width, Height, Channels int
	Pix                     []byte
	// Program is the exact DGL program upstream executed for this image.
	Program string
}

// RGBA converts to an image.NRGBA. One, three and four channels are supported.
func (im Image) RGBA() (*image.NRGBA, error) {
	if im.Width <= 0 || im.Height <= 0 || len(im.Pix) != im.Width*im.Height*im.Channels {
		return nil, fmt.Errorf("sdcpp: malformed image %dx%dx%d with %d bytes", im.Width, im.Height, im.Channels, len(im.Pix))
	}
	out := image.NewNRGBA(image.Rect(0, 0, im.Width, im.Height))
	for i := range im.Width * im.Height {
		s, d := im.Pix[i*im.Channels:], out.Pix[i*4:]
		switch im.Channels {
		case 1:
			d[0], d[1], d[2], d[3] = s[0], s[0], s[0], 255
		case 3:
			d[0], d[1], d[2], d[3] = s[0], s[1], s[2], 255
		case 4:
			copy(d[:4], s[:4])
		default:
			return nil, fmt.Errorf("sdcpp: unsupported channel count %d", im.Channels)
		}
	}
	return out, nil
}

// PNG encodes the image.
func (im Image) PNG(w io.Writer) error {
	m, err := im.RGBA()
	if err != nil {
		return err
	}
	return png.Encode(w, m)
}

// Result is the output of one Generate call.
type Result struct {
	Images []Image
	Seed   int64
}

// Context is one native sd_ctx_t. Upstream runs one generation per context
// at a time; Generate on a busy context returns ErrBusy instead of queueing,
// since admission belongs to the runtime.
type Context struct {
	lib *Library

	run    sync.Mutex // held for the duration of a native call
	mu     sync.Mutex // guards ptr, closed and progress
	ptr    uintptr
	closed bool
	onStep func(Progress)
}

// NewContext creates a context. Upstream loads components lazily, so missing
// or invalid model files may surface only on the first Generate.
func (l *Library) NewContext(o ContextOptions) (*Context, error) {
	opt := l.api.ctxOptCreate()
	if opt == 0 {
		return nil, &Error{Op: "sd_ctx_opt_create", Status: StatusOutOfMemory}
	}
	defer l.api.optFree(opt)
	if err := l.apply(opt, o.options()); err != nil {
		return nil, err
	}
	var ptr uintptr
	if st := l.api.ctxCreate(opt, &ptr); st != StatusOK || ptr == 0 {
		if st == StatusOK {
			st = StatusLoadFailed
		}
		return nil, l.fail("sd_ctx_create", st)
	}
	c := &Context{lib: l, ptr: ptr}
	if st := l.api.setProgress(ptr, c.progress); st != StatusOK {
		err := l.fail("sd_ctx_set_progress_callback", st)
		l.api.ctxFree(ptr)
		return nil, err
	}
	return c, nil
}

func (c *Context) progress(p Progress) {
	c.mu.Lock()
	fn := c.onStep
	c.mu.Unlock()
	if fn != nil {
		fn(p)
	}
}

// resultImage is SD_RESULT_IMAGE of sd_result_kind_t.
const resultImage int32 = 1

// Probe asks the library to load and validate the model described by o for
// image generation, without generating. It confirms the model family and
// reports a corrupt or unsupported component at load time instead of on the
// first request; this build still pages the weights in on the first
// generation. On failure the context keeps its previous configuration.
func (c *Context) Probe(o ContextOptions) error {
	c.run.Lock()
	defer c.run.Unlock()
	c.mu.Lock()
	if c.closed {
		c.mu.Unlock()
		return ErrClosed
	}
	ptr := c.ptr
	c.mu.Unlock()
	opt := c.lib.api.ctxOptCreate()
	if opt == 0 {
		return &Error{Op: "sd_ctx_opt_create", Status: StatusOutOfMemory}
	}
	defer c.lib.api.optFree(opt)
	if err := c.lib.apply(opt, o.options()); err != nil {
		return err
	}
	st := c.lib.api.modelOptionsForGeneration(ptr, opt, resultImage)
	if st != StatusOK {
		return c.lib.fail("sd_ctx_set_model_options_for_generation", st)
	}
	return nil
}

func (l *Library) fail(op string, st Status) error {
	return &Error{Op: op, Status: st, Detail: l.api.lastError()}
}

func (l *Library) apply(opt uintptr, opts []Option) error {
	for _, o := range opts {
		var st Status
		switch v := o.Value.(type) {
		case bool:
			st = l.api.optSetBool(opt, o.Key, v)
		case int:
			st = l.api.optSetInt(opt, o.Key, int64(v))
		case int64:
			st = l.api.optSetInt(opt, o.Key, v)
		case float32:
			st = l.api.optSetFloat(opt, o.Key, float64(v))
		case float64:
			st = l.api.optSetFloat(opt, o.Key, v)
		case string:
			st = l.api.optSetString(opt, o.Key, v)
		default:
			return fmt.Errorf("sdcpp: option %q: unsupported value type %T", o.Key, o.Value)
		}
		if st != StatusOK {
			return l.fail("set "+o.Key, st)
		}
	}
	return nil
}

// applyImage decodes data and sets key to a U8 image tensor. The option
// retains the tensor after a successful setter, so the handle is freed here.
func (l *Library) applyImage(opt uintptr, key string, data []byte, mask bool) error {
	var (
		im  Image
		err error
	)
	if mask {
		im, err = DecodeMask(data)
	} else {
		im, err = DecodeImage(data)
	}
	if err != nil {
		return fmt.Errorf("%s: %w", key, err)
	}
	if im.Width <= 0 || im.Height <= 0 || im.Channels < 1 || im.Channels > 4 ||
		len(im.Pix) != im.Width*im.Height*im.Channels {
		return fmt.Errorf("%s: %w: malformed %dx%dx%d image", key, ErrInvalidImage, im.Width, im.Height, im.Channels)
	}
	shape := []int64{int64(im.Channels), int64(im.Width), int64(im.Height)}
	t := l.api.tensorCreate(tensorU8, shape, im.Pix)
	if t == 0 {
		return &Error{Op: "sd_tensor_create", Status: StatusOutOfMemory, Detail: l.api.lastError()}
	}
	defer l.api.tensorFree(t)
	if st := l.api.optSetTensor(opt, key, t); st != StatusOK {
		return l.fail("set "+key, st)
	}
	return nil
}

// Generate runs one image generation call: text-to-image, or img2img and
// inpainting when Request.InitImage/Mask are set. Cancelling ctx calls
// sd_cancel_generation and the call returns an error matching both
// ErrCancelled and ctx.Err(). onStep, if not nil, receives progress events
// synchronously on the native thread and must return quickly.
func (c *Context) Generate(ctx context.Context, r Request, onStep func(Progress)) (Result, error) {
	if err := ctx.Err(); err != nil {
		return Result{}, err
	}
	if !c.run.TryLock() {
		return Result{}, ErrBusy
	}
	defer c.run.Unlock()
	c.mu.Lock()
	if c.closed {
		c.mu.Unlock()
		return Result{}, ErrClosed
	}
	ptr := c.ptr
	c.onStep = onStep
	c.mu.Unlock()
	defer func() {
		c.mu.Lock()
		c.onStep = nil
		c.mu.Unlock()
	}()

	seed, err := pickSeed(r.Seed)
	if err != nil {
		return Result{}, err
	}
	a := c.lib.api
	opt := a.imgGenOptCreate()
	if opt == 0 {
		return Result{}, &Error{Op: "sd_img_gen_opt_create", Status: StatusOutOfMemory}
	}
	defer a.optFree(opt)
	if err := c.lib.apply(opt, r.options(seed)); err != nil {
		return Result{}, err
	}
	if len(r.InitImage) > 0 {
		if err := c.lib.applyImage(opt, "init_image", r.InitImage, false); err != nil {
			return Result{}, err
		}
	}
	if len(r.Mask) > 0 {
		if len(r.InitImage) == 0 {
			return Result{}, fmt.Errorf("mask_image: %w: mask requires an init image", ErrInvalidImage)
		}
		if err := c.lib.applyImage(opt, "mask_image", r.Mask, true); err != nil {
			return Result{}, err
		}
	}

	// Once ctx is done the watcher re-issues the cancel until the native
	// call returns, so a cancel that lands before the call starts (and
	// that upstream might clear on start) is not lost. It is stopped and
	// awaited before a late cancellation is cleared with RESET.
	stop := make(chan struct{})
	cancelled := make(chan bool, 1)
	go func() {
		select {
		case <-ctx.Done():
		case <-stop:
			cancelled <- false
			return
		}
		tick := time.NewTicker(cancelRepeat)
		defer tick.Stop()
		for {
			a.cancel(ptr, cancelAll)
			select {
			case <-tick.C:
			case <-stop:
				cancelled <- true
				return
			}
		}
	}()
	var res uintptr
	st := a.generateImage(ptr, opt, &res)
	close(stop)
	if <-cancelled {
		a.cancel(ptr, cancelReset)
	}
	if res != 0 {
		defer a.resultFree(res)
	}
	if st != StatusOK {
		err := c.lib.fail("sd_generate_image", st)
		if ctx.Err() != nil {
			return Result{}, errors.Join(err, ctx.Err())
		}
		return Result{}, err
	}
	if res == 0 {
		return Result{}, &Error{Op: "sd_generate_image", Status: StatusGenerationFailed, Detail: "no result"}
	}
	out := Result{Seed: seed}
	for i, raw := range a.resultImages(res) {
		im, err := toImage(raw)
		if err != nil {
			return Result{}, fmt.Errorf("sdcpp: image %d: %w", i, err)
		}
		out.Images = append(out.Images, im)
	}
	if len(out.Images) == 0 {
		return Result{}, &Error{Op: "sd_generate_image", Status: StatusGenerationFailed, Detail: "empty result"}
	}
	return out, nil
}

func toImage(raw rawImage) (Image, error) {
	if raw.typ != tensorU8 || len(raw.dims) != 3 {
		return Image{}, fmt.Errorf("unexpected tensor type %d rank %d", raw.typ, len(raw.dims))
	}
	ch, w, h := raw.dims[0], raw.dims[1], raw.dims[2]
	if ch <= 0 || ch > 4 || w <= 0 || h <= 0 || ch*w*h != int64(len(raw.pix)) {
		return Image{}, fmt.Errorf("shape [%d,%d,%d] does not match %d bytes", ch, w, h, len(raw.pix))
	}
	return Image{Width: int(w), Height: int(h), Channels: int(ch), Pix: raw.pix, Program: raw.generationDGL}, nil
}

func pickSeed(s *int64) (int64, error) {
	if s != nil {
		return *s, nil
	}
	var b [8]byte
	if _, err := rand.Read(b[:]); err != nil {
		return 0, err
	}
	return int64(binary.LittleEndian.Uint64(b[:]) >> 1), nil
}

// Close frees the native context. It waits for a running Generate; cancel
// its context first to stop it early. Close is idempotent.
func (c *Context) Close() error {
	c.run.Lock()
	defer c.run.Unlock()
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return nil
	}
	c.closed = true
	c.lib.api.setProgress(c.ptr, nil)
	c.lib.api.ctxFree(c.ptr)
	c.ptr = 0
	return nil
}
