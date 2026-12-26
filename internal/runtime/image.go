package runtime

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/parallel"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	"github.com/tingly-dev/tingly-infer/internal/server"
	"github.com/tingly-dev/tingly-infer/sdcpp"
	"github.com/townsendmerino/aikit/v2/gguf"
)

// Image types are shared with the thin HTTP surface. The native API reports
// errors through the same sentinels as chat.
type (
	ImageRequest   = server.ImageRequest
	ImageProgress  = server.ImageProgress
	ImageResult    = server.ImageResult
	ImageUsage     = server.ImageUsage
	GeneratedImage = server.GeneratedImage
)

// ImageModel describes one multi-file diffusion model. Diffusion is the DiT
// or a single-file checkpoint; TextEncoder, Vision and VAE are optional
// according to the model. Paths are operator-controlled local files and are
// re-hashed on every cold start.
type ImageModel struct {
	Diffusion   string `json:"diffusion,omitempty"`
	TextEncoder string `json:"text_encoder,omitempty"`
	Vision      string `json:"vision,omitempty"`
	VAE         string `json:"vae,omitempty"`

	// Library is the trusted directory holding libstable-diffusion and its
	// bundled ggml backends. The library and backends run with process
	// privileges.
	Library        string `json:"library,omitempty"`
	Backend        string `json:"backend,omitempty"`
	ParamsBackend  string `json:"params_backend,omitempty"`
	MaxVRAM        string `json:"max_vram,omitempty"`
	Threads        int    `json:"threads,omitempty"`
	FlashAttention bool   `json:"flash_attention,omitempty"`
	// Extra passes whitelisted sd.cpp context keys, e.g. model_args.
	Extra map[string]string `json:"extra,omitempty"`

	Defaults ImageDefaults `json:"defaults,omitempty"`
}

// ImageDefaults bounds one image model. Zero fields take the values below.
type ImageDefaults struct {
	Steps     int     `json:"steps,omitempty"`
	Width     int     `json:"width,omitempty"`
	Height    int     `json:"height,omitempty"`
	CFG       float64 `json:"cfg,omitempty"`
	FlowShift float64 `json:"flow_shift,omitempty"`
	Sampler   string  `json:"sampler,omitempty"`
	Scheduler string  `json:"scheduler,omitempty"`
	// MaxCount, MaxWidth and MaxHeight are admission limits. Requests over
	// them are rejected with ErrPolicy before the native call.
	MaxCount  int `json:"max_count,omitempty"`
	MaxWidth  int `json:"max_width,omitempty"`
	MaxHeight int `json:"max_height,omitempty"`
	// WorkingSetMiBPerMP is the per-job activation and VAE workspace added
	// to the file sizes when estimating the device footprint.
	WorkingSetMiBPerMP int `json:"working_set_mib_per_megapixel,omitempty"`
}

func (d ImageDefaults) resolved() ImageDefaults {
	if d.Steps <= 0 {
		d.Steps = 20
	}
	if d.Width <= 0 {
		d.Width = 512
	}
	if d.Height <= 0 {
		d.Height = 512
	}
	if d.CFG <= 0 {
		d.CFG = 7
	}
	if d.MaxCount <= 0 {
		d.MaxCount = 4
	}
	if d.MaxWidth <= 0 {
		d.MaxWidth = 1024
	}
	if d.MaxHeight <= 0 {
		d.MaxHeight = 1024
	}
	if d.WorkingSetMiBPerMP <= 0 {
		d.WorkingSetMiBPerMP = 4096
	}
	return d
}

// validate rejects defaults that admission could never satisfy.
func (d ImageDefaults) validate() error {
	if d.Steps < 1 || d.Steps > 1000 {
		return errors.New("image steps must be 1..1000")
	}
	if d.MaxCount < 1 || d.MaxCount > 16 {
		return errors.New("image max count must be 1..16")
	}
	for _, wh := range []struct {
		name     string
		v, limit int
	}{{"width", d.Width, d.MaxWidth}, {"height", d.Height, d.MaxHeight}} {
		if wh.v < 16 || wh.v > wh.limit || wh.v%16 != 0 {
			return fmt.Errorf("image default %s %d must be 16-aligned and at most %d", wh.name, wh.v, wh.limit)
		}
	}
	if d.MaxWidth < d.Width || d.MaxHeight < d.Height || d.MaxWidth > 16384 || d.MaxHeight > 16384 {
		return errors.New("image max dimensions must cover the default size and be at most 16384")
	}
	if d.CFG < 0 || d.FlowShift < 0 || d.WorkingSetMiBPerMP < 0 {
		return errors.New("image cfg, flow shift and working set must not be negative")
	}
	return nil
}

// ImageFile is one hashed component of an image model.
type ImageFile struct {
	Role, Path, SHA256   string
	Format, Architecture string
	Size                 int64
}

// ImageSpec is a resolved image model: content identity, components and
// execution settings.
type ImageSpec struct {
	ID, Digest                      string
	Files                           []ImageFile
	Library                         string
	Backend, ParamsBackend, MaxVRAM string
	Threads                         int
	FlashAttention                  bool
	// Warmup runs one tiny generation after the probe, so the weights are
	// resident. The Manager sets it for preloaded models: sd.cpp validates
	// the components during the probe but pages the weights in only on the
	// first generation, which is slow for a large model.
	Warmup   bool
	Extra    map[string]string
	Defaults ImageDefaults
}

// EstimateMiB approximates the device footprint: component file sizes plus a
// per-job working set scaled by the requested pixel count. It is an admission
// estimate, not a measured allocation.
func (s ImageSpec) EstimateMiB(width, height int) uint64 {
	d := s.Defaults
	if width <= 0 {
		width = d.Width
	}
	if height <= 0 {
		height = d.Height
	}
	var weights uint64
	for _, f := range s.Files {
		weights += (uint64(f.Size) + (1 << 20) - 1) >> 20
	}
	mp := float64(width) * float64(height) / 1_000_000
	return weights + uint64(float64(d.WorkingSetMiBPerMP)*mp)
}

// pinnedImages is the built-in digest allowlist for strict admission. Populate
// it when a release is pinned; an empty entry rejects that model under
// PinnedOnly, as the text catalog does.
var pinnedImages = map[string]bool{}

// ResolveImageModel hashes every component and derives the composite identity
// sha256("diffusion:<d>\ntext:<d>\nvision:<d>\nvae:<d>"). File names do not
// provide identity. PinnedOnly requires the composite digest in the allowlist.
func ResolveImageModel(cfg ModelConfig) (ImageSpec, error) {
	return imageModel(cfg, true)
}

// DescribeImageModel resolves component sizes, formats and defaults without
// hashing the files. Capacity planning uses it so a multi-gigabyte diffusion
// model can be sized from metadata alone; use ResolveImageModel when identity
// or PinnedOnly matters.
func DescribeImageModel(cfg ModelConfig) (ImageSpec, error) {
	return imageModel(cfg, false)
}

func imageModel(cfg ModelConfig, hash bool) (ImageSpec, error) {
	if cfg.Path != "" {
		return ImageSpec{}, errors.New("an image model must not also set a text checkpoint path")
	}
	if cfg.Image == nil {
		return ImageSpec{}, errors.New("missing image model")
	}
	m := *cfg.Image
	if strings.TrimSpace(m.Diffusion) == "" {
		return ImageSpec{}, errors.New("image model requires a diffusion component")
	}
	components := []struct{ role, path string }{
		{"diffusion", m.Diffusion}, {"text", m.TextEncoder},
		{"vision", m.Vision}, {"vae", m.VAE},
	}
	spec := ImageSpec{
		Library: m.Library, Backend: m.Backend, ParamsBackend: m.ParamsBackend,
		MaxVRAM: m.MaxVRAM, Threads: m.Threads, FlashAttention: m.FlashAttention,
		Extra: m.Extra, Defaults: m.Defaults.resolved(),
	}
	if err := spec.Defaults.validate(); err != nil {
		return ImageSpec{}, err
	}
	// Resolve duplicate declarations first, then hash the independent files
	// side by side. A diffusion model may carry a multi-gigabyte text encoder
	// and VAE next to its weights, and their digests do not depend on order.
	seen := map[string]bool{}
	paths := make([]string, len(components))
	for i, c := range components {
		if c.path == "" {
			continue
		}
		path, err := filepath.Abs(c.path)
		if err != nil {
			return ImageSpec{}, err
		}
		if seen[path] {
			return ImageSpec{}, fmt.Errorf("image component %q repeats another file", c.role)
		}
		seen[path] = true
		paths[i] = path
	}
	var cache *model.DigestCache
	// Pinned image admission must re-hash every component; a metadata-keyed
	// cache entry is not proof of the bytes.
	if hash && !cfg.PinnedOnly {
		cache = cfg.Options.digestCache
	}
	type resolved struct {
		file ImageFile
		ok   bool
	}
	files, err := parallel.Indexed(len(components), len(components), func(i int) (resolved, error) {
		if paths[i] == "" {
			return resolved{}, nil
		}
		f, err := imageFile(components[i].role, paths[i], hash, cache)
		return resolved{file: f, ok: true}, err
	})
	if err != nil {
		return ImageSpec{}, err
	}
	h := sha256.New()
	for i, c := range components {
		digest := ""
		if files[i].ok {
			spec.Files = append(spec.Files, files[i].file)
			digest = files[i].file.SHA256
		}
		fmt.Fprintf(h, "%s:%s\n", c.role, digest)
	}
	spec.Digest = hex.EncodeToString(h.Sum(nil))
	if hash && cfg.PinnedOnly && !pinnedImages[spec.Digest] {
		return ImageSpec{}, fmt.Errorf("unrecognized image model SHA-256 %s", spec.Digest)
	}
	spec.ID = cfg.ID
	if spec.ID == "" {
		if hash {
			spec.ID = "image-" + spec.Digest[:12]
		} else {
			spec.ID = "image-" + strings.TrimSuffix(filepath.Base(m.Diffusion), filepath.Ext(m.Diffusion))
		}
	}
	return spec, nil
}

// VerifyImageSpec re-hashes every component of a resolved image spec, so a
// worker refuses a file that changed after the host registered it. The
// composite digest is recomputed from the recorded roles, not the file names.
// It never trusts a digest cache: this is the strict re-verification boundary.
func VerifyImageSpec(spec ImageSpec) error {
	got, err := parallel.Indexed(len(spec.Files), len(spec.Files), func(i int) (ImageFile, error) {
		return imageFile(spec.Files[i].Role, spec.Files[i].Path, true, nil)
	})
	if err != nil {
		return err
	}
	for i, f := range got {
		if f.SHA256 != spec.Files[i].SHA256 {
			return fmt.Errorf("image component %q changed since it was registered", f.Role)
		}
	}
	h := sha256.New()
	for _, role := range []string{"diffusion", "text", "vision", "vae"} {
		digest := ""
		for _, f := range spec.Files {
			if f.Role == role {
				digest = f.SHA256
			}
		}
		if role == "diffusion" && digest == "" {
			return errors.New("image model has no diffusion component")
		}
		fmt.Fprintf(h, "%s:%s\n", role, digest)
	}
	if hex.EncodeToString(h.Sum(nil)) != spec.Digest {
		return errors.New("image model components changed since it was registered")
	}
	return nil
}

// imageFile stats a component, reads its metadata header once and hashes the
// whole file for identity. The header bytes already read are hashed as the
// prefix, so the same open never reads them twice.
func imageFile(role, path string, hash bool, cache *model.DigestCache) (ImageFile, error) {
	f, err := os.Open(path)
	if err != nil {
		return ImageFile{}, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return ImageFile{}, err
	}
	if !st.Mode().IsRegular() {
		return ImageFile{}, fmt.Errorf("image component %q is not a regular file: %s", role, path)
	}
	out := ImageFile{Role: role, Path: path, Size: st.Size()}
	if hash {
		if sum, ok := cache.Lookup(path, st); ok {
			out.SHA256 = sum
		}
	}
	header, err := readImageHeader(f, st.Size())
	if err != nil {
		return ImageFile{}, err
	}
	out.Format, out.Architecture = imageMetadata(header, st.Size())
	if hash && out.SHA256 == "" {
		sum, err := model.HashStream(f, header)
		if err != nil {
			return ImageFile{}, err
		}
		out.SHA256 = sum
		cache.Store(path, st, sum)
	}
	return out, nil
}

// readImageHeader reads the bounded metadata prefix: eight bytes to recognise
// the container, extended to the full GGUF limit only when the container is
// GGUF (or a safetensors JSON header that needs decoding).
func readImageHeader(f *os.File, size int64) ([]byte, error) {
	if size < 8 {
		buf := make([]byte, size)
		if _, err := io.ReadFull(f, buf); err != nil {
			return nil, err
		}
		return buf, nil
	}
	head := make([]byte, 8)
	if _, err := io.ReadFull(f, head); err != nil {
		return nil, err
	}
	if string(head[:4]) == "GGUF" {
		buf := make([]byte, min(size, 32<<20))
		copy(buf, head)
		if _, err := io.ReadFull(f, buf[len(head):]); err != nil && err != io.ErrUnexpectedEOF {
			return nil, err
		}
		return buf, nil
	}
	n := int64(binary.LittleEndian.Uint64(head))
	if n <= 0 || n > 100<<20 || n+8 > size {
		return head, nil
	}
	n += 8
	buf := make([]byte, n)
	copy(buf, head)
	if _, err := io.ReadFull(f, buf[len(head):]); err != nil {
		return nil, err
	}
	return buf, nil
}

// imageMetadata is descriptive only: identity comes from the digest. An
// unknown or unparsable header leaves the format as "file" and does not fail
// admission, since the native library reports a corrupt component on load.
func imageMetadata(head []byte, size int64) (format, architecture string) {
	if len(head) < 8 {
		return "file", ""
	}
	if string(head[:4]) == "GGUF" {
		if g, err := ggufHeader(head); err == nil {
			return "gguf", g
		}
		return "gguf", ""
	}
	n := int64(binary.LittleEndian.Uint64(head))
	if n <= 0 || n > 100<<20 || n+8 > size || int64(len(head)) < n+8 {
		return "file", ""
	}
	if !json.Valid(head[8 : n+8]) {
		return "file", ""
	}
	return "safetensors", ""
}

// ggufHeader reads general.architecture through the bounded GGUF parser.
func ggufHeader(buf []byte) (string, error) {
	g, err := gguf.OpenGGUFBytes(buf)
	if err != nil {
		return "", err
	}
	defer g.Close()
	arch, _ := g.Str("general.architecture")
	return arch, nil
}

// imageOptions applies image-specific admission defaults without the chat
// limits in CPUOptions.normalized. One native context runs one job at a time;
// concurrency comes from replicas.
func imageOptions(o CPUOptions) (CPUOptions, error) {
	if len(o.Adapters) > 0 {
		return o, fmt.Errorf("%w: LoRA adapters are for a text model, not an image model", ErrUnsupported)
	}
	o.Parallel = 1
	if o.Queue == 0 {
		o.Queue = 4
	}
	if o.Queue < 0 || o.Queue > 128 {
		return o, errors.New("image queue must be 0..128")
	}
	if o.QueueTimeout <= 0 {
		o.QueueTimeout = 10 * time.Second
	}
	if o.QueueTimeout > time.Minute {
		return o, errors.New("image queue timeout must be at most 1m")
	}
	return o, nil
}

// imageReplica applies one replica's placement to an image instance.
// OffloadLayers is a llama.cpp concept: a synthesized zero (the JSON catalog
// always writes it) must not clear the device or the shared device budget that
// image loading uses.
func imageReplica(base CPUOptions, r Replica) CPUOptions {
	o := base
	if r.Devices != "" {
		o.Devices, o.Split = r.Devices, ""
	}
	if r.Split != "" {
		o.Split = r.Split
	}
	if r.SplitMode != "" {
		o.SplitMode = r.SplitMode
	}
	return o
}

// imageBackend owns one sd.cpp context. generate and close are fields so that
// tests can substitute a fake engine without loading the native library. When
// the instance is isolated, remoteGenerate replaces generate: the sd.cpp
// context lives in the worker and already returns PNG output.
type imageBackend struct {
	spec        ImageSpec
	device      string
	version     string
	estimated   uint64
	measured    uint64
	rssBefore   uint64 // resident memory before the context was created
	reservation *memory.Reservation
	generate    func(context.Context, sdcpp.Request, func(sdcpp.Progress)) (sdcpp.Result, error)
	// remoteGenerate runs one job in a supervised worker.
	remoteGenerate func(context.Context, ImageRequest, func(ImageProgress)) (ImageResult, error)
	closeFn        func() error
	// probe is the eager-load result of this context, reported through status.
	probe *ImageProbe
	// stats outlives loads: the Manager hands the replica-owned counter set
	// to every new context so idle unloading does not reset image metrics.
	stats *imageStatsState
	mu    sync.Mutex // guards measured and probe
}

// ImageStats meters one image endpoint. Prompt and seed never enter it.
type ImageStats struct {
	Requests    uint64            `json:"requests"`
	OK          uint64            `json:"ok"`
	Failed      uint64            `json:"failed"`
	Busy        uint64            `json:"busy"`
	Canceled    uint64            `json:"canceled"`
	Images      uint64            `json:"images"`
	Steps       uint64            `json:"steps"`
	Megapixels  float64           `json:"megapixels"`
	QueueWait   observe.Histogram `json:"queue_wait_seconds"`
	LoadWait    observe.Histogram `json:"load_wait_seconds"`
	Context     observe.Histogram `json:"context_seconds"`
	Sampling    observe.Histogram `json:"sampling_seconds"`
	VAE         observe.Histogram `json:"vae_seconds"`
	StepSeconds observe.Histogram `json:"step_seconds"`
	Duration    observe.Histogram `json:"duration_seconds"`
}

type imageStatsState struct {
	mu sync.Mutex
	s  ImageStats
}

func newImageStatsState() *imageStatsState {
	return &imageStatsState{s: ImageStats{
		QueueWait:   observe.NewHistogram(imageQueueBuckets...),
		LoadWait:    observe.NewHistogram(imageDurationBuckets...),
		Context:     observe.NewHistogram(imageStageBuckets...),
		Sampling:    observe.NewHistogram(imageStageBuckets...),
		VAE:         observe.NewHistogram(imageStageBuckets...),
		StepSeconds: observe.NewHistogram(imageStepBuckets...),
		Duration:    observe.NewHistogram(imageDurationBuckets...),
	}}
}

// record adds one finished image request. The sample is also published to the
// debug ring and the context observer by the caller.
func (s *imageStatsState) record(x observe.Sample, stepSeconds []float64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.s.Requests++
	switch x.Outcome {
	case "ok":
		s.s.OK++
		s.s.Images += uint64(x.Images)
		s.s.Steps += uint64(x.Steps * x.Images)
		s.s.Megapixels += float64(x.Width*x.Height*x.Images) / 1_000_000
	case "busy":
		s.s.Busy++
	case "canceled":
		s.s.Canceled++
	default:
		s.s.Failed++
	}
	s.s.QueueWait.Observe(x.Queue / 1000)
	s.s.LoadWait.Observe(x.Load / 1000)
	// A request rejected before generation or interrupted early has no later
	// stage; only the stages it reached are observed.
	if x.Context > 0 {
		s.s.Context.Observe(x.Context / 1000)
	}
	if x.Sampling > 0 {
		s.s.Sampling.Observe(x.Sampling / 1000)
	}
	if x.VAE > 0 {
		s.s.VAE.Observe(x.VAE / 1000)
	}
	for _, v := range stepSeconds {
		s.s.StepSeconds.Observe(v)
	}
	s.s.Duration.Observe(x.Total / 1000)
}

func (s *imageStatsState) snapshot() ImageStats {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := s.s
	out.QueueWait = s.s.QueueWait.Clone()
	out.LoadWait = s.s.LoadWait.Clone()
	out.Context = s.s.Context.Clone()
	out.Sampling = s.s.Sampling.Clone()
	out.VAE = s.s.VAE.Clone()
	out.StepSeconds = s.s.StepSeconds.Clone()
	out.Duration = s.s.Duration.Clone()
	return out
}

// ImageComponentStatus is one component as reported in status, without paths.
type ImageComponentStatus struct {
	Role         string `json:"role"`
	Format       string `json:"format"`
	Architecture string `json:"architecture,omitempty"`
	Size         int64  `json:"size_bytes"`
	SHA256       string `json:"sha256"`
}

// ImageStatus is the image analogue of the text Status: backend residency,
// admission and the estimated versus measured footprint.
type ImageStatus struct {
	Version            string                 `json:"version,omitempty"`
	Device             string                 `json:"device,omitempty"`
	EstimatedMiB       uint64                 `json:"estimated_mib"`
	MeasuredMiB        uint64                 `json:"measured_mib"`
	WorkingSetMiBPerMP int                    `json:"working_set_mib_per_megapixel"`
	MaxVRAM            string                 `json:"max_vram,omitempty"`
	Components         []ImageComponentStatus `json:"components,omitempty"`
	// Probe is the eager-load probe of this context. It reports at cold
	// start whether the components really load, instead of on the first
	// request (see /healthz).
	Probe *ImageProbe `json:"probe,omitempty"`
	Stats ImageStats  `json:"stats"`
}

// ImageProbe records the eager-load probe of an image model: the components
// were loaded and validated for image generation, or loading failed. State is
// "ok" or "failed".
type ImageProbe struct {
	State          string    `json:"state"`
	At             time.Time `json:"at"`
	DurationMillis int64     `json:"duration_ms"`
	Error          string    `json:"error,omitempty"`
}

// imageProbeError is a load failure that carries the probe result for status.
type imageProbeError struct {
	probe ImageProbe
	err   error
}

func (e *imageProbeError) Error() string { return e.err.Error() }
func (e *imageProbeError) Unwrap() error { return e.err }

var (
	imageStepBuckets     = []float64{.1, .25, .5, 1, 2.5, 5, 10, 20, 30, 60, 120}
	imageDurationBuckets = []float64{.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600, 1800}
	imageQueueBuckets    = []float64{.001, .005, .01, .025, .05, .1, .25, .5, 1, 2.5, 5, 10, 30, 60}
	imageStageBuckets    = []float64{.05, .1, .25, .5, 1, 2.5, 5, 10, 20, 30, 60, 120, 300, 600}
)

// imageWarmupTimeout bounds the one-step warm-up of a preloaded model. A large
// diffusion model loads slowly on CPU; a hang is still cut short.
const imageWarmupTimeout = 10 * time.Minute

func newImageEndpoint(spec ImageSpec, o CPUOptions, version string, generate func(context.Context, sdcpp.Request, func(sdcpp.Progress)) (sdcpp.Result, error), closeFn func() error) *endpoint {
	b := &imageBackend{
		spec: spec, version: version, generate: generate, closeFn: closeFn,
		// Reserve capacity for the largest admitted request, not the default.
		estimated: spec.EstimateMiB(spec.Defaults.MaxWidth, spec.Defaults.MaxHeight),
		stats:     newImageStatsState(),
	}
	ep := &endpoint{
		spec: model.Spec{Info: model.Info{ID: spec.ID, SHA256: spec.Digest, Architecture: "image"}},
		caps: Capabilities{Image: true}, backend: "sdcpp", image: b,
		digests:      o.digestCache,
		admission:    scheduler.NewAdmission(1, o.Queue, o.QueueTimeout),
		observations: new(observe.Recorder),
	}
	ep.close = func() error {
		if b.reservation != nil {
			b.reservation.Release()
		}
		return closeFn()
	}
	return ep
}

// loadImageModel opens the sd.cpp library, creates one context and charges the
// shared device ledger when a device budget is configured. An isolated model
// loads the context in its worker instead.
func loadImageModel(spec ImageSpec, o CPUOptions) (*endpoint, error) {
	o, err := imageOptions(o)
	if err != nil {
		return nil, err
	}
	if spec.Library == "" {
		return nil, errors.New("image model requires a stable-diffusion.cpp library directory")
	}
	if o.Isolation != nil {
		return loadImageIsolated(spec, o)
	}
	lib, err := sdcpp.Load(spec.Library)
	if err != nil {
		return nil, err
	}
	return openImageContext(lib, spec, o)
}

// openImageContext creates the native context, loads the components eagerly
// and probes them for image generation, so a slow or bad model fails here.
func openImageContext(lib *sdcpp.Library, spec ImageSpec, o CPUOptions) (*endpoint, error) {
	consts := imageContextOptions(spec)
	consts.EagerLoad = true
	device := imageDevice(spec, o)
	estimated := spec.EstimateMiB(spec.Defaults.MaxWidth, spec.Defaults.MaxHeight)
	if consts.MaxVRAM == "" && o.DeviceBudget != nil && device != "" {
		consts.MaxVRAM = fmt.Sprintf("%dM", estimated)
	}
	var reservation *memory.Reservation
	var err error
	if o.DeviceBudget != nil && device != "" {
		reservation, err = memory.ReserveDevices(o.DeviceBudget, []memory.DeviceCharge{{
			Name: device, FreeBytes: func() uint64 { return ^uint64(0) }, WeightMiB: estimated,
		}})
		if err != nil {
			return nil, err
		}
	}
	release := func() {
		if reservation != nil {
			reservation.Release()
		}
	}
	version := ""
	if v, c := lib.Version(); v != "" || c != "" {
		version = strings.TrimSpace(v + " " + c)
	}
	before := hostRSSBytes()
	started := time.Now()
	ctx, err := lib.NewContext(consts)
	if err != nil {
		release()
		return nil, &imageProbeError{err: err, probe: ImageProbe{
			State: "failed", At: started, DurationMillis: time.Since(started).Milliseconds(), Error: err.Error(),
		}}
	}
	probe := ImageProbe{State: "ok", At: started}
	if err := ctx.Probe(consts); err != nil {
		ctx.Close()
		release()
		probe.State, probe.Error = "failed", err.Error()
		probe.DurationMillis = time.Since(started).Milliseconds()
		return nil, &imageProbeError{err: err, probe: probe}
	}
	if spec.Warmup {
		// The probe validates the components, but this build still pages the
		// weights in on the first generation. One step at the model's default
		// size makes them resident before the first real request; preloaded
		// models pay this cost at startup instead.
		seed := int64(0)
		warmCtx, cancel := context.WithTimeout(context.Background(), imageWarmupTimeout)
		_, err := ctx.Generate(warmCtx, sdcpp.Request{
			Prompt: "warmup", Width: spec.Defaults.Width, Height: spec.Defaults.Height,
			Steps: 1, CFG: 1, Seed: &seed, Count: 1,
		}, nil)
		cancel()
		if err != nil {
			ctx.Close()
			release()
			probe.State, probe.Error = "failed", err.Error()
			probe.DurationMillis = time.Since(started).Milliseconds()
			return nil, &imageProbeError{err: err, probe: probe}
		}
	}
	probe.DurationMillis = time.Since(started).Milliseconds()
	ep := newImageEndpoint(spec, o, version, ctx.Generate, ctx.Close)
	ep.image.reservation = reservation
	ep.image.device = device
	ep.image.probe = &probe
	ep.deviceNames = device // lets the Manager evict this instance under pressure
	ep.image.rssBefore = before
	if now := hostRSSBytes(); now > before {
		ep.image.measured = (now - before) >> 20
	}
	return ep, nil
}

// imageContextOptions maps the descriptor to sd.cpp context keys. A text
// encoder or vision encoder means a split diffusion model (Qwen-Image, Edit);
// without one the diffusion file is a single-file checkpoint, and an external
// VAE only overrides its baked-in VAE.
func imageContextOptions(spec ImageSpec) sdcpp.ContextOptions {
	consts := sdcpp.ContextOptions{
		VAEPath: spec.VAEPath(), LLMPath: spec.TextEncoderPath(), LLMVisionPath: spec.VisionPath(),
		Threads: spec.Threads, Backend: spec.Backend, ParamsBackend: spec.ParamsBackend,
		MaxVRAM: spec.MaxVRAM, DiffusionFlashAttn: spec.FlashAttention,
	}
	if spec.TextEncoderPath() == "" && spec.VisionPath() == "" {
		consts.ModelPath = spec.DiffusionPath()
	} else {
		consts.DiffusionModelPath = spec.DiffusionPath()
	}
	for k, v := range spec.Extra {
		if v == "" {
			continue
		}
		switch v {
		case "true":
			consts.Extra = append(consts.Extra, sdcpp.Option{Key: k, Value: true})
		case "false":
			consts.Extra = append(consts.Extra, sdcpp.Option{Key: k, Value: false})
		default:
			if n, err := strconv.Atoi(v); err == nil {
				consts.Extra = append(consts.Extra, sdcpp.Option{Key: k, Value: n})
			} else {
				consts.Extra = append(consts.Extra, sdcpp.Option{Key: k, Value: v})
			}
		}
	}
	return consts
}

func imageDevice(spec ImageSpec, o CPUOptions) string {
	if d, _, _ := strings.Cut(o.Devices, ","); d != "" {
		return d
	}
	if d, _, _ := strings.Cut(spec.Backend, ","); d != "" {
		return d
	}
	return ""
}

func (s ImageSpec) DiffusionPath() string   { return filePathForRole(s, "diffusion") }
func (s ImageSpec) TextEncoderPath() string { return filePathForRole(s, "text") }
func (s ImageSpec) VisionPath() string      { return filePathForRole(s, "vision") }
func (s ImageSpec) VAEPath() string         { return filePathForRole(s, "vae") }

func filePathForRole(s ImageSpec, role string) string {
	for _, f := range s.Files {
		if f.Role == role {
			return f.Path
		}
	}
	return ""
}

// hostRSSBytes reports the resident set size on Linux and zero elsewhere.
func hostRSSBytes() uint64 {
	data, err := os.ReadFile("/proc/self/statm")
	if err != nil {
		return 0
	}
	fields := strings.Fields(string(data))
	if len(fields) < 2 {
		return 0
	}
	pages, err := strconv.ParseUint(fields[1], 10, 64)
	if err != nil {
		return 0
	}
	return pages * uint64(os.Getpagesize())
}

// defaultImageStrength is sd.cpp's denoising strength for img2img. A request
// that leaves Strength zero gets it explicitly, so the value also reaches the
// trace and the isolated worker.
const defaultImageStrength = 0.75

// normalize applies defaults and enforces the admission limits before the
// native call. Over-limit requests are ErrPolicy.
func (b *imageBackend) normalize(req ImageRequest) (ImageRequest, error) {
	d := b.spec.Defaults
	if strings.TrimSpace(req.Prompt) == "" {
		return req, fmt.Errorf("%w: prompt is required", ErrPolicy)
	}
	if len(req.InitImage) > server.MaxImageInputBytes {
		return req, fmt.Errorf("%w: init image exceeds %d MiB", ErrPolicy, server.MaxImageInputBytes>>20)
	}
	if len(req.Mask) > server.MaxImageInputBytes {
		return req, fmt.Errorf("%w: mask exceeds %d MiB", ErrPolicy, server.MaxImageInputBytes>>20)
	}
	if len(req.InitImage) > 0 {
		w, h, err := sdcpp.ImageSize(req.InitImage)
		if err != nil {
			return req, fmt.Errorf("%w: init image: %v", ErrPolicy, err)
		}
		// Derive a missing dimension from the image itself; the library fits
		// the init image to the output size, so a square default would distort
		// an arbitrary aspect ratio. With both dimensions omitted, scale down
		// to the model's admission box instead of failing a size the caller
		// never supplied.
		switch {
		case req.Width == 0 && req.Height == 0:
			req.Width, req.Height = fitImageSize(w, h, d.MaxWidth, d.MaxHeight)
		case req.Width == 0:
			req.Width = deriveDimension(req.Height, w, h, d.MaxWidth)
		case req.Height == 0:
			req.Height = deriveDimension(req.Width, h, w, d.MaxHeight)
		}
		if req.Count > 1 {
			return req, fmt.Errorf("%w: count must be 1 when an init image is provided", ErrPolicy)
		}
		if req.Strength == 0 {
			req.Strength = defaultImageStrength
		}
		if !(req.Strength > 0 && req.Strength <= 1) {
			return req, fmt.Errorf("%w: strength must be in (0,1]", ErrPolicy)
		}
	} else {
		if len(req.Mask) > 0 {
			return req, fmt.Errorf("%w: mask requires an init image", ErrPolicy)
		}
		if req.Strength != 0 {
			return req, fmt.Errorf("%w: strength requires an init image", ErrPolicy)
		}
	}
	if len(req.Mask) > 0 {
		if _, _, err := sdcpp.ImageSize(req.Mask); err != nil {
			return req, fmt.Errorf("%w: mask: %v", ErrPolicy, err)
		}
	}
	if req.Width == 0 {
		req.Width = d.Width
	}
	if req.Height == 0 {
		req.Height = d.Height
	}
	if req.Steps == 0 {
		req.Steps = d.Steps
	}
	if req.CFG == 0 {
		req.CFG = d.CFG
	}
	if req.FlowShift == 0 {
		req.FlowShift = d.FlowShift
	}
	if req.Sampler == "" {
		req.Sampler = d.Sampler
	}
	if req.Scheduler == "" {
		req.Scheduler = d.Scheduler
	}
	if req.Count == 0 {
		req.Count = 1
	}
	switch {
	case req.Width < 16 || req.Width > d.MaxWidth || req.Width%16 != 0:
		return req, fmt.Errorf("%w: width must be 16-aligned and at most %d", ErrPolicy, d.MaxWidth)
	case req.Height < 16 || req.Height > d.MaxHeight || req.Height%16 != 0:
		return req, fmt.Errorf("%w: height must be 16-aligned and at most %d", ErrPolicy, d.MaxHeight)
	case req.Steps < 1 || req.Steps > 1000:
		return req, fmt.Errorf("%w: steps must be 1..1000", ErrPolicy)
	case req.CFG < 0 || req.FlowShift < 0:
		return req, fmt.Errorf("%w: cfg and flow shift must not be negative", ErrPolicy)
	case req.Count < 1 || req.Count > d.MaxCount:
		return req, fmt.Errorf("%w: count must be 1..%d", ErrPolicy, d.MaxCount)
	}
	return req, nil
}

// alignImageDimension rounds v to the nearest multiple of 16, with a minimum
// of 16, so an omitted size can follow the init image through admission.
func alignImageDimension(v int) int {
	if v < 16 {
		return 16
	}
	return (v + 8) / 16 * 16
}

// fitImageSize derives both output dimensions from an init image: the image's
// aspect is kept, scaled down to the model's admission box when necessary,
// and floored to 16 pixels so the result never exceeds the box.
func fitImageSize(w, h, maxW, maxH int) (int, int) {
	if w > maxW || h > maxH {
		scale := math.Min(float64(maxW)/float64(w), float64(maxH)/float64(h))
		w = int(math.Floor(float64(w) * scale))
		h = int(math.Floor(float64(h) * scale))
		return max(16, w/16*16), max(16, h/16*16)
	}
	return alignImageDimension(w), alignImageDimension(h)
}

// deriveDimension finds the missing side from the supplied one and the init
// image's aspect ratio, clamped to the model limit and 16-aligned.
func deriveDimension(given, srcNum, srcDen, limit int) int {
	v := int(math.Round(float64(given) * float64(srcNum) / float64(srcDen)))
	v = alignImageDimension(v)
	if v > limit {
		v = limit / 16 * 16
	}
	return max(16, v)
}

func (b *imageBackend) record(sample observe.Sample, stepSeconds []float64) {
	b.stats.record(sample, stepSeconds)
}

// imageOutcome classifies a finished image request for the sample and the
// counters. A worker failure is a request error even when it wraps ErrBusy,
// and a client cancellation is never counted as a busy rejection.
func imageOutcome(err error, ctx context.Context) string {
	switch {
	case err == nil:
		return "ok"
	case errors.Is(err, context.Canceled), errors.Is(err, context.DeadlineExceeded),
		ctx.Err() != nil, errors.Is(err, sdcpp.ErrCancelled):
		return "canceled"
	case errors.Is(err, ErrWorker):
		return "error"
	case errors.Is(err, scheduler.ErrBusy), errors.Is(err, ErrBusy), errors.Is(err, sdcpp.ErrBusy):
		return "busy"
	default:
		return "error"
	}
}

func (b *imageBackend) status(e *endpoint) Status {
	b.mu.Lock()
	measured, probe := b.measured, b.probe
	b.mu.Unlock()
	s := Status{
		Backend: "sdcpp", Resident: true, Parallel: 1,
		Active: e.admission.Active(), Queue: e.admission.Queue(), Waiting: e.admission.Waiting(),
		Capabilities: e.caps, Admission: e.admission.Stats(),
		Image: &ImageStatus{
			Version: b.version, Device: b.device, EstimatedMiB: b.estimated,
			MeasuredMiB: measured, WorkingSetMiBPerMP: b.spec.Defaults.WorkingSetMiBPerMP,
			MaxVRAM: b.spec.MaxVRAM, Probe: probe, Stats: b.stats.snapshot(),
		},
	}
	for _, f := range b.spec.Files {
		s.Image.Components = append(s.Image.Components, ImageComponentStatus{
			Role: f.Role, Format: f.Format, Architecture: f.Architecture, Size: f.Size, SHA256: f.SHA256,
		})
	}
	if e.remote != nil {
		// The worker owns the context: its version, components and measured
		// footprint are authoritative. Request counters stay on the host so
		// they survive an idle unload that closes the worker.
		e.remote.fill(&s)
		if s.Image != nil {
			s.Image.Stats = b.stats.snapshot()
			if s.Image.Probe == nil {
				s.Image.Probe = probe
			}
		}
	}
	return s
}

// encodeImages converts native output to PNG for the in-process path. Worker
// results already cross the wire encoded.
func encodeImages(res sdcpp.Result) (ImageResult, error) {
	out := ImageResult{Seed: res.Seed}
	for i, im := range res.Images {
		var buf bytes.Buffer
		if err := im.PNG(&buf); err != nil {
			return ImageResult{}, fmt.Errorf("%w: image %d: %v", contracts.ErrBackend, i, err)
		}
		out.Images = append(out.Images, GeneratedImage{PNG: buf.Bytes(), Width: im.Width, Height: im.Height})
	}
	return out, nil
}

// vaeStage reports a native progress stage that decodes latents into pixels.
// Library versions differ, so both names are accepted.
func vaeStage(stage string) bool { return stage == "vae_decode" || stage == "decoding" }

// runImage is the image admission point. It validates before reserving a slot
// and records one sample for every outcome, including validation, queue
// rejection, cancellation and generation failure. Cancellation stops the
// native decode and the slot is returned only after the native call returns.
func (e *endpoint) runImage(ctx context.Context, req ImageRequest) (result ImageResult, err error) {
	if e.image == nil {
		return ImageResult{}, fmt.Errorf("%w: model does not generate images", ErrUnsupported)
	}
	b := e.image
	ctx, trace := observe.Start(ctx)
	ctx = withRequestLog(ctx, trace.ID())
	trace.Priority(req.Priority)
	// Record the raw parameters first so a request rejected before
	// normalisation still names its size, steps and guidance scale.
	trace.Image(req.Width, req.Height, req.Steps, req.Count, req.CFG)
	trace.ImageInput(len(req.InitImage) > 0, len(req.Mask) > 0, req.Strength)

	var stepSeconds []float64
	var contextBuild, sampling, vae time.Duration
	var firstSampling, lastSampling, vaeStart time.Time

	defer func() {
		// Stages reached before a failure are kept: a cancelled sampling run
		// still reports its context and sampling time.
		trace.ImageStages(contextBuild, sampling, vae)
		sample := trace.Finish(imageOutcome(err, ctx), 0, 0)
		sample.Model, sample.Backend = e.spec.ID, e.backend
		b.record(sample, stepSeconds)
		observe.Emit(ctx, sample)
		logRequest(ctx, "image", sample, err)
	}()

	if req, err = b.normalize(req); err != nil {
		return ImageResult{}, err
	}
	trace.Image(req.Width, req.Height, req.Steps, req.Count, req.CFG)
	trace.ImageInput(len(req.InitImage) > 0, len(req.Mask) > 0, req.Strength)
	if err = ctx.Err(); err != nil {
		return ImageResult{}, err
	}
	start := time.Now()
	ctx = scheduler.WithPriority(ctx, req.Priority)
	trace.Queue()
	if err = e.admission.Acquire(ctx); err != nil {
		return ImageResult{}, err
	}
	defer e.admission.Release()
	trace.Admit()
	admitted := time.Now()

	genStart := time.Now()
	onProgress := func(p ImageProgress) {
		now := time.Now()
		switch {
		case p.Stage == "sampling":
			if firstSampling.IsZero() {
				firstSampling = now
				contextBuild = now.Sub(genStart)
			}
			lastSampling = now
			if p.StepSeconds > 0 {
				sampling += time.Duration(p.StepSeconds * float64(time.Second))
				stepSeconds = append(stepSeconds, p.StepSeconds)
			}
		case !lastSampling.IsZero() && vaeStart.IsZero() && vaeStage(p.Stage):
			vaeStart = now
		}
		if req.OnProgress != nil {
			req.OnProgress(p)
		}
	}

	var genErr error
	if b.remoteGenerate != nil {
		// The worker already encodes the images as PNG.
		result, genErr = b.remoteGenerate(ctx, req, onProgress)
	} else {
		var res sdcpp.Result
		res, genErr = b.generate(ctx, sdcpp.Request{
			Prompt: req.Prompt, NegativePrompt: req.NegativePrompt,
			Width: req.Width, Height: req.Height, Steps: req.Steps,
			CFG: req.CFG, FlowShift: req.FlowShift, Seed: req.Seed,
			Sampler: req.Sampler, Scheduler: req.Scheduler, Count: req.Count,
			InitImage: req.InitImage, Mask: req.Mask, Strength: req.Strength,
		}, func(p sdcpp.Progress) {
			onProgress(ImageProgress{
				Stage: p.Stage, Step: int(p.Completed), Steps: int(p.Total),
				Pass: p.Pass, StepSeconds: p.StepSeconds,
			})
		})
		if genErr == nil {
			result, genErr = encodeImages(res)
		}
	}
	duration := time.Since(start)
	if genErr != nil {
		// The deferred record classifies the outcome from err.
		if ctx.Err() != nil {
			err = errors.Join(genErr, ctx.Err())
			return ImageResult{}, err
		}
		switch {
		case errors.Is(genErr, ErrWorker) || errors.Is(genErr, ErrClosed):
		case errors.Is(genErr, ErrPolicy) || errors.Is(genErr, ErrUnsupported):
		case errors.Is(genErr, sdcpp.ErrInvalidImage):
			// A malformed init image or mask is the caller's input, not a
			// backend fault; HTTP reports it as 400.
			genErr = fmt.Errorf("%w: %v", ErrPolicy, genErr)
		case errors.Is(genErr, sdcpp.ErrBusy):
			genErr = fmt.Errorf("%w: %v", ErrBusy, genErr)
		default:
			// A rejected option is a request error; a load or generation
			// failure is a backend failure, which HTTP reports as 500.
			var se *sdcpp.Error
			if !errors.As(genErr, &se) || (se.Status != sdcpp.StatusInvalidArgument &&
				se.Status != sdcpp.StatusUnknownKey && se.Status != sdcpp.StatusTypeMismatch &&
				se.Status != sdcpp.StatusOutOfRange && se.Status != sdcpp.StatusUnsupported) {
				genErr = fmt.Errorf("%w: %v", contracts.ErrBackend, genErr)
			}
		}
		err = genErr
		return ImageResult{}, err
	}
	if len(result.Images) == 0 {
		err = fmt.Errorf("%w: sd.cpp returned no images", contracts.ErrBackend)
		return ImageResult{}, err
	}
	// The stages are only complete once the request succeeded; a cancelled
	// sampling run still records the context and sampling time it reached.
	if !lastSampling.IsZero() {
		begin := lastSampling
		// A multi-image batch samples again after a pass's VAE decode, so the
		// decode window starts at the later of the first decode event and the
		// final sampling step.
		if !vaeStart.IsZero() && vaeStart.After(lastSampling) {
			begin = vaeStart
		}
		vae = time.Since(begin)
	}
	trace.ImageOutput(len(result.Images))
	result.Usage = ImageUsage{
		Images: len(result.Images), Steps: req.Steps * len(result.Images),
		Megapixels: float64(req.Width*req.Height*len(result.Images)) / 1_000_000,
		QueueWait:  admitted.Sub(start), Duration: duration,
	}
	// Weights are memory-mapped, so RSS only grows as their pages are
	// touched, often during the first generation even after warm-up. Keep the
	// largest growth seen: the ledger estimate covers the whole footprint.
	if b.rssBefore != 0 {
		b.mu.Lock()
		if now := hostRSSBytes(); now > b.rssBefore {
			if m := (now - b.rssBefore) >> 20; m > b.measured {
				b.measured = m
			}
		}
		b.mu.Unlock()
	}
	return result, nil
}

// GenerateImage runs one image request on this single-model runtime.
func (r *Runtime) GenerateImage(ctx context.Context, req ImageRequest) (ImageResult, error) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	if r.closed {
		return ImageResult{}, ErrClosed
	}
	return r.ep.runImage(ctx, req)
}

// OpenImage loads one trusted image model for native GenerateImage calls.
func OpenImage(cfg ImageModel, opts CPUOptions) (*Runtime, error) {
	spec, err := ResolveImageModel(ModelConfig{Image: &cfg, Options: opts})
	if err != nil {
		return nil, err
	}
	opts, err = imageOptions(opts)
	if err != nil {
		return nil, err
	}
	ep, err := loadImageModel(spec, opts)
	if err != nil {
		return nil, err
	}
	return &Runtime{id: spec.ID, ep: ep, iso: opts.Isolation}, nil
}

// beginImageTrace starts the request trace before routing, so the replica
// choice, cold-load wait and any pre-admission rejection share one record.
// Model defaults fill the request numbers, because a rejection before the
// endpoint still has to name the effective size and step count.
func beginImageTrace(ctx context.Context, req ImageRequest, d ImageDefaults) context.Context {
	ctx, t := observe.Begin(ctx, "")
	ctx = withRequestLog(ctx, "")
	if t == nil {
		return ctx
	}
	if req.Width == 0 {
		req.Width = d.Width
	}
	if req.Height == 0 {
		req.Height = d.Height
	}
	if req.Steps == 0 {
		req.Steps = d.Steps
	}
	if req.CFG == 0 {
		req.CFG = d.CFG
	}
	if req.Count == 0 {
		req.Count = 1
	}
	t.Priority(req.Priority)
	t.Image(req.Width, req.Height, req.Steps, req.Count, req.CFG)
	strength := req.Strength
	if len(req.InitImage) > 0 && strength == 0 {
		strength = defaultImageStrength
	}
	t.ImageInput(len(req.InitImage) > 0, len(req.Mask) > 0, strength)
	return ctx
}

// emitImageFailure finishes a pending image trace that never reached an
// endpoint. Rejections while routing, cancelled cold loads and exhausted
// retries still produce one ring record.
func emitImageFailure(ctx context.Context, id string, err error) {
	t := observe.Pending(ctx)
	if t == nil {
		return
	}
	sample := t.Finish(imageOutcome(err, ctx), 0, 0)
	sample.Model, sample.Backend = id, "sdcpp"
	observe.Emit(ctx, sample)
	logRequest(ctx, "image", sample, err)
}

// GenerateImage routes to an image model replica. A text model returns
// ErrUnsupported, just as Chat on an image model does.
func (m *Manager) GenerateImage(ctx context.Context, id string, req ImageRequest) (ImageResult, error) {
	for attempt := 0; ; attempt++ {
		m.mu.Lock()
		svc := m.models[id]
		m.mu.Unlock()
		if svc == nil {
			ctx = beginImageTrace(ctx, req, ImageDefaults{})
			err := fmt.Errorf("unknown model %q", id)
			emitImageFailure(ctx, id, err)
			return ImageResult{}, err
		}
		if svc.image == nil {
			ctx = beginImageTrace(ctx, req, ImageDefaults{})
			err := fmt.Errorf("%w: model %q does not generate images", ErrUnsupported, id)
			emitImageFailure(ctx, id, err)
			return ImageResult{}, err
		}
		ctx = beginImageTrace(ctx, req, svc.image.Defaults)
		res, err := m.serveImage(ctx, svc, req)
		if !errors.Is(err, errRetired) || attempt == 3 {
			if errors.Is(err, errRetired) {
				// serveImage leaves a retryable rejection unrecorded; the
				// final attempt still has to appear in the ring.
				emitImageFailure(ctx, svc.config.ID, err)
			}
			return res, err
		}
	}
}

func (m *Manager) serveImage(ctx context.Context, svc *service, req ImageRequest) (ImageResult, error) {
	e, ep, err := m.acquireRoute(ctx, svc, -1, cache.PrefixKey{}, cache.Identity{}, "")
	if err != nil {
		// A retired service is retried by GenerateImage with the same trace,
		// so only the final rejection is published.
		if !errors.Is(err, errRetired) {
			emitImageFailure(ctx, svc.config.ID, err)
		}
		if !errors.Is(err, ErrBusy) && !errors.Is(err, ErrClosed) && ctx.Err() == nil {
			err = fmt.Errorf("%w: %w", contracts.ErrBackend, err)
		}
		return ImageResult{}, err
	}
	defer m.release(e)
	return ep.runImage(ctx, req)
}

func (m *Manager) imageRoute(id string) server.ImageRun {
	return func(ctx context.Context, req ImageRequest) (ImageResult, error) {
		return m.GenerateImage(ctx, id, req)
	}
}
