package runtime

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/backend/llamacpp"
	"github.com/tingly-dev/tingly-infer/internal/backend/sim"
	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/isolate"
	applog "github.com/tingly-dev/tingly-infer/internal/log"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/metal"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	vdev "github.com/tingly-dev/tingly-infer/internal/vdevice"
	"github.com/tingly-dev/tingly-infer/sdcpp"
	"github.com/tingly-dev/tingly-infer/whisper"
)

// Isolation runs each instance of a llama model in its own supervised worker
// process, so that a native crash only fails that instance's in-flight
// requests. Nil keeps llama.cpp in-process. See .design/isolation.md.
type Isolation struct {
	// Command starts a worker: a program and its arguments. Empty re-executes
	// the current binary, which must call MaybeRunWorker at the top of main.
	// The tingly-infer binary does.
	Command []string `json:"command,omitempty"`
	// HangTimeout kills a worker that answers no ping, or leaves a request
	// without progress (a prefill chunk, a token or an image step), for this
	// long. Zero selects 2m, or 10m for image workers. It must exceed the
	// slowest single native step.
	HangTimeout time.Duration `json:"hang_timeout,omitempty"`
	// LoadTimeout bounds each worker start including weight loading. Zero
	// selects 10m.
	LoadTimeout time.Duration `json:"load_timeout,omitempty"`
	// MaxBackoff caps the delay between restart attempts. Zero selects 30s.
	MaxBackoff time.Duration `json:"max_backoff,omitempty"`
}

// ErrWorker reports that the worker process serving a request crashed, hung
// or is restarting. It wraps ErrBusy: the request did not complete and can be
// retried, and HTTP answers 429 with Retry-After. Session handles of that
// instance are gone and return ErrStale.
var ErrWorker = fmt.Errorf("%w: inference worker unavailable", ErrBusy)

// WorkerStatus reports the supervised process of an isolated instance.
// Counters cover the current load, like the other runtime counters.
type WorkerStatus = isolate.Stats

var reexec atomic.Bool

// liveWorkers tracks a kill function for each child of an Isolation value. It
// is populated before Init loads the model, so a forced shutdown can kill a
// child stuck inside native code even though no endpoint is published yet.
var liveWorkers sync.Map // *Isolation -> *workerSet

type workerSet struct {
	mu    sync.Mutex
	kills map[uint64]func()
}

var nextWorker uint64

// trackWorker registers kill under iso and returns the matching untrack.
func trackWorker(iso *Isolation, kill func()) func() {
	if iso == nil || kill == nil {
		return func() {}
	}
	v, _ := liveWorkers.LoadOrStore(iso, &workerSet{kills: make(map[uint64]func())})
	set := v.(*workerSet)
	next := atomic.AddUint64(&nextWorker, 1)
	set.mu.Lock()
	set.kills[next] = kill
	set.mu.Unlock()
	return func() {
		set.mu.Lock()
		delete(set.kills, next)
		empty := len(set.kills) == 0
		set.mu.Unlock()
		if empty {
			liveWorkers.CompareAndDelete(iso, set)
		}
	}
}

// trackedWorkers reports how many children are registered for this config.
func (i *Isolation) trackedWorkers() int {
	v, ok := liveWorkers.Load(i)
	if !ok {
		return 0
	}
	set := v.(*workerSet)
	set.mu.Lock()
	defer set.mu.Unlock()
	return len(set.kills)
}

// terminateWorkers kills every child currently tracked for this config and
// reports how many it killed. Killing a child makes an in-flight load fail,
// so the host can exit without waiting for native code.
func (i *Isolation) terminateWorkers() int {
	v, ok := liveWorkers.Load(i)
	if !ok {
		return 0
	}
	set := v.(*workerSet)
	set.mu.Lock()
	kills := make([]func(), 0, len(set.kills))
	for _, kill := range set.kills {
		kills = append(kills, kill)
	}
	set.mu.Unlock()
	for _, kill := range kills {
		kill()
	}
	return len(kills)
}

// MaybeRunWorker serves as an isolated worker and exits when this process
// was started as one by an Isolation supervisor. Otherwise it returns and
// marks the binary as able to re-execute itself for isolation. Call it first
// in main, before flags or other initialization.
func MaybeRunWorker() {
	if isolate.Child() {
		os.Exit(serveWorker())
	}
	reexec.Store(true)
}

func (i *Isolation) validate() error {
	if i.HangTimeout < 0 || i.LoadTimeout < 0 || i.MaxBackoff < 0 {
		return errors.New("isolation timeouts must not be negative")
	}
	if len(i.Command) > 0 && i.Command[0] == "" {
		return errors.New("isolation command needs a program")
	}
	return nil
}

func (i *Isolation) command() ([]string, error) {
	if len(i.Command) > 0 {
		return i.Command, nil
	}
	if !reexec.Load() {
		return nil, errors.New("isolation without a command requires infer.MaybeRunWorker at the top of main")
	}
	exe, err := os.Executable()
	if err != nil {
		return nil, err
	}
	return []string{exe}, nil
}

func (i *Isolation) config(cmd []string) isolate.Config {
	// The child re-executes the binary before flag parsing, so it receives
	// the operator's log settings through the environment.
	return isolate.Config{Command: cmd, Env: applog.WorkerEnv(), HangTimeout: i.HangTimeout, LoadTimeout: i.LoadTimeout, MaxBackoff: i.MaxBackoff}
}

// workerLoad asks a worker to open one model. Budgets stay with the host.
// Image selects a diffusion model instead of the text checkpoint at Path;
// Speech selects a whisper model. Identity covers the weights and, when set,
// the projector.
type workerLoad struct {
	Path, SHA256, TemplateSHA, Identity string
	Options                             CPUOptions
	// Timing is carried separately because CPUOptions keeps the flag
	// unexported (and so out of the JSON options payload).
	Timing bool
	// Life counts the worker's restarts for a simulated engine (VDevice
	// set): worker-crash and worker-hang faults fire in early lives only.
	Life   int
	Image  *workerImageLoad
	Speech *workerSpeechLoad
}

// remote is the host side of an isolated endpoint.
type remote struct {
	worker   *isolate.Worker
	hang     time.Duration
	pooling  string // descriptor pooling, sent as an expectation
	embedDim int    // descriptor width, sent as an expectation
	mu       sync.Mutex
	child    *Status // latest snapshot, nil while restarting
}

func (r *remote) setStatus(body []byte) {
	var st *Status
	if body != nil {
		st = new(Status)
		if json.Unmarshal(body, st) != nil {
			return
		}
	}
	r.mu.Lock()
	r.child = st
	r.mu.Unlock()
}

// fill adds the worker's cache and batch state to a host status.
func (r *remote) fill(s *Status) {
	stats := r.worker.Stats()
	s.Worker = &stats
	r.mu.Lock()
	c := r.child
	r.mu.Unlock()
	if c == nil {
		return
	}
	s.PrefixCache, s.KVOffload, s.BatchStats = c.PrefixCache, c.KVOffload, c.BatchStats
	s.ToolStats, s.Adapters = c.ToolStats, c.Adapters
	s.SessionLimit, s.Sessions, s.IdleTTL = c.SessionLimit, c.Sessions, c.IdleTTL
	// An image worker owns the sd.cpp context, the eager-load probe included.
	// Copy the snapshot: status readers replace Stats and Probe on their own
	// copy, and the cached child status is shared by every reader.
	if c.Image != nil {
		img := *c.Image
		s.Image = &img
	}
	if c.Speech != nil {
		sp := *c.Speech
		s.Speech = &sp
	}
}

// lost turns a supervisor error into the runtime's sentinels.
func lost(err error) error {
	switch {
	case errors.Is(err, isolate.ErrClosed):
		return fmt.Errorf("%w: %v", ErrClosed, err)
	case errors.Is(err, isolate.ErrLost):
		return fmt.Errorf("%w: %v", ErrWorker, err)
	}
	return err
}

func (r *remote) chat(ctx context.Context, trace *observe.Trace, msgs []contracts.Message, opt contracts.ChatOptions, emit func(string) error, s contracts.SessionRequest) (contracts.Result, error) {
	c, err := r.worker.Client(ctx)
	if err != nil {
		return contracts.Result{}, lost(err)
	}
	req := isolate.NewChatRequest(msgs, opt)
	req.Key, req.Owner = s.Key, s.Owner
	req.RequestID = trace.ID()
	req.Text, req.Tools, req.Blocks = emit != nil, opt.OnToolCall != nil, opt.OnBlock != nil
	sent := time.Now()
	f, err := c.Call(ctx, &isolate.Frame{Method: "chat", Chat: req}, true, func(ev *isolate.Event) error {
		switch {
		case ev.Kind == isolate.EventText && emit != nil:
			return emit(ev.Text)
		case ev.Kind == isolate.EventTool && opt.OnToolCall != nil && ev.Call != nil:
			return opt.OnToolCall(ev.Index, *ev.Call)
		case ev.Kind == isolate.EventBlock && opt.OnBlock != nil && ev.Block != nil:
			return opt.OnBlock(*ev.Block)
		case ev.Kind == isolate.EventStart:
			return contracts.Start(opt)
		}
		return nil
	})
	if f != nil && f.Reply != nil {
		trace.Remote(f.Reply.Sample, sent)
		if f.Reply.Status != nil {
			r.setStatus(f.Reply.Status)
		}
	}
	if err == nil && f.Err != nil {
		err = wireError(f.Err)
	}
	if err != nil {
		if ctx.Err() != nil {
			return contracts.Result{}, ctx.Err()
		}
		return contracts.Result{}, lost(err)
	}
	if s.Key != "" && s.Publish != nil {
		s.Publish(f.Reply.Session)
	}
	return f.Reply.Result, nil
}

// embed sends one embedding batch to the worker. Texts cross verbatim under
// the passthrough policy; the descriptor's pooling and width travel as
// expectations so a mismatched child fails instead of returning vectors of
// the wrong shape.
func (r *remote) embed(ctx context.Context, trace *observe.Trace, texts []string) ([][]float32, contracts.Usage, error) {
	c, err := r.worker.Client(ctx)
	if err != nil {
		return nil, contracts.Usage{}, lost(err)
	}
	req := &isolate.EmbedRequest{Texts: texts, Prefix: isolate.PrefixPassthrough, Pooling: r.pooling, Dim: r.embedDim, RequestID: trace.ID()}
	sent := time.Now()
	f, err := c.Call(ctx, &isolate.Frame{Method: "embed", Embed: req}, true, nil)
	if f != nil && f.Reply != nil {
		if f.Reply.Embed != nil {
			trace.Remote(f.Reply.Embed.Sample, sent)
		}
		if f.Reply.Status != nil {
			r.setStatus(f.Reply.Status)
		}
	}
	if err == nil && f.Err != nil {
		err = wireError(f.Err)
	}
	if err != nil {
		if ctx.Err() != nil {
			return nil, contracts.Usage{}, ctx.Err()
		}
		return nil, contracts.Usage{}, lost(err)
	}
	if f.Reply == nil || f.Reply.Embed == nil {
		return nil, contracts.Usage{}, fmt.Errorf("%w: worker returned no embedding reply", contracts.ErrBackend)
	}
	return f.Reply.Embed.Vectors, contracts.Usage{InputTokens: f.Reply.Embed.PromptTokens}, nil
}

// generateImage sends one image job to the worker. The call is watched:
// every native progress event proves the worker is alive, so HangTimeout must
// exceed the slowest single sampling step plus the VAE decode. The worker
// returns PNG output, so the host neither decodes nor re-encodes it.
func (r *remote) generateImage(ctx context.Context, req ImageRequest, progress func(ImageProgress)) (ImageResult, error) {
	c, err := r.worker.Client(ctx)
	if err != nil {
		return ImageResult{}, lost(err)
	}
	wire := &isolate.ImageRequest{
		Prompt: req.Prompt, NegativePrompt: req.NegativePrompt,
		Width: req.Width, Height: req.Height, Steps: req.Steps,
		CFG: req.CFG, FlowShift: req.FlowShift,
		Sampler: req.Sampler, Scheduler: req.Scheduler, Count: req.Count,
		InitImage: req.InitImage, Mask: req.Mask, Strength: req.Strength,
	}
	if req.Seed != nil {
		wire.SeedSet, wire.Seed = true, *req.Seed
	}
	f, err := c.Call(ctx, &isolate.Frame{Method: "image", Image: wire}, true, func(ev *isolate.Event) error {
		if ev.Kind == isolate.EventImage && ev.Image != nil && progress != nil {
			progress(ImageProgress{
				Stage: ev.Image.Stage, Step: ev.Image.Step, Steps: ev.Image.Steps,
				Pass: ev.Image.Pass, StepSeconds: ev.Image.StepSeconds,
			})
		}
		return nil
	})
	if f != nil && f.Reply != nil && f.Reply.Status != nil {
		r.setStatus(f.Reply.Status)
	}
	if err == nil && f.Err != nil {
		err = wireError(f.Err)
	}
	if err != nil {
		if ctx.Err() != nil {
			return ImageResult{}, ctx.Err()
		}
		return ImageResult{}, lost(err)
	}
	if f.Reply == nil || f.Reply.Image == nil {
		return ImageResult{}, fmt.Errorf("%w: worker returned no image reply", contracts.ErrBackend)
	}
	out := ImageResult{Seed: f.Reply.Image.Seed}
	for _, im := range f.Reply.Image.Images {
		out.Images = append(out.Images, GeneratedImage{PNG: im.PNG, Width: im.Width, Height: im.Height})
	}
	return out, nil
}

// forgetRequest revokes cached KV inside the worker.
type forgetRequest struct {
	Kind, Owner, Key, Scope string
	Identity                cache.Identity
}

// forget does nothing while the worker restarts: its caches are already gone.
func (r *remote) forget(req forgetRequest) error {
	c := r.worker.Current()
	if c == nil {
		return nil
	}
	body, err := json.Marshal(req)
	if err != nil {
		return err
	}
	ctx, cancel := context.WithTimeout(context.Background(), min(r.hang, 10*time.Second))
	defer cancel()
	f, err := c.Call(ctx, &isolate.Frame{Method: "forget", Body: body}, false, nil)
	if errors.Is(err, isolate.ErrLost) {
		return nil
	}
	if err == nil && f.Err != nil {
		err = wireError(f.Err)
	}
	return err
}

// loadIsolated reserves the instance's budgets in the host, then starts a
// worker that loads the model with them removed. Encoder-only embedding
// models run here too: the worker owns the llama.cpp embedding context, so a
// native crash cannot take the host down.
func loadIsolated(path string, spec model.Spec, opts CPUOptions) (*endpoint, error) {
	o, err := opts.resolve(spec)
	if err != nil {
		return nil, err
	}
	iso := *o.Isolation
	cmd, err := iso.command()
	if err != nil {
		return nil, err
	}
	var vram *memory.Reservation
	if o.VRAM != nil {
		if vram, err = reserveIsolated(path, spec, o); err != nil {
			return nil, err
		}
	}
	host, hostBytes := o.OffloadHost, int64(o.OffloadMiB)<<20
	if host == nil {
		host = processHost
	}
	if hostBytes > 0 && !host.TryReserve(hostBytes) {
		vram.Release()
		return nil, fmt.Errorf("%w: KV offload host budget cannot hold %d MiB", ErrBusy, o.OffloadMiB)
	}
	uncharge := func() {}
	var simMemory []backend.DeviceMemory
	release := func() {
		vram.Release()
		if hostBytes > 0 {
			host.Release(hostBytes)
		}
		uncharge()
	}
	child := o
	if o.VDevice != "" {
		// The host's Sim is the authority for simulated memory: charge the
		// placement here; the worker only models time on its own copy.
		var cfg sim.Config
		if cfg, o, err = simConfig(path, spec, o); err == nil {
			uncharge, simMemory, err = sim.Charge(cfg)
		}
		if err == nil {
			child = o
			child.VDevice, err = vdev.Portable(o.VDevice)
		}
		if err != nil {
			release()
			return nil, err
		}
	}
	child.Isolation, child.VRAM, child.OffloadHost = nil, nil, nil
	life := 0
	load := func() ([]byte, error) {
		req := workerLoad{Path: path, SHA256: spec.SHA256, TemplateSHA: spec.TemplateSHA, Identity: spec.Identity, Options: child, Timing: child.timing, Life: life}
		life++
		return json.Marshal(req)
	}
	if _, err := load(); err != nil {
		release()
		return nil, err
	}
	life = 0
	r := &remote{hang: cmp.Or(iso.HangTimeout, isolate.DefaultHangTimeout), pooling: spec.Pooling}
	// llama.cpp's pooled width is authoritative: a decoder chat checkpoint may
	// declare a GGUF embedding_length that differs from n_embd_out, and the
	// in-process loader reconciles it the same way. Only an encoder-only
	// checkpoint has its declared width checked at load, so only there is it
	// safe to send as a wire expectation.
	if spec.EmbeddingOnly {
		r.embedDim = spec.EmbeddingDim
	}
	var first *Status
	cfg := iso.config(cmd)
	cfg.Status = r.setStatus
	cfg.Init = func(ctx context.Context, c *isolate.Client) error {
		// isolate.Start publishes the Worker only after Init returns; track
		// the connection now so a forced shutdown can interrupt the load.
		untrack := trackWorker(o.Isolation, c.Kill)
		defer untrack()
		body, err := load()
		if err != nil {
			return err
		}
		f, err := c.Call(ctx, &isolate.Frame{Method: "load", Body: body}, false, nil)
		if err != nil {
			return err
		}
		if f.Err != nil {
			return wireError(f.Err)
		}
		st := new(Status)
		if err := json.Unmarshal(f.Body, st); err != nil {
			return err
		}
		if first == nil {
			first = st
		}
		r.setStatus(f.Body)
		return nil
	}
	w, err := isolate.Start(cfg)
	if err != nil {
		release()
		return nil, err
	}
	untrack := trackWorker(o.Isolation, w.Kill)
	r.worker = w
	st := first
	adapters := adapterStates(statusAdapterInfos(st.Adapters))
	if len(adapters) == 0 {
		// The worker snapshot may predate status; configured names still give
		// clear unknown/failed answers on the host side.
		adapters = configuredAdapterStates(o.Adapters)
	}
	ep := &endpoint{spec: spec, caps: st.Capabilities, policy: o.Policy, backend: st.Backend, batch: o.Batch, window: st.Context, batchTokens: o.BatchTokens, adapters: adapters,
		digests:   o.digestCache,
		kv:        kvStats(spec, o),
		admission: scheduler.NewAdmission(o.Parallel, o.Queue, o.QueueTimeout),
		quant:     st.Quant, resident: st.Resident, deviceNames: st.Devices, splitWeights: o.Split, splitMode: o.SplitMode, offloadLayers: o.OffloadLayers,
		account: vram.Account(), observations: new(observe.Recorder), placement: st.Placement, remote: r}
	if simMemory != nil {
		// The worker's copy of the Sim did not allocate; the host measured.
		ep.placement = placementStatus(path, spec, o, simMemory)
	}
	ep.close = func() error {
		err := w.Close()
		untrack()
		release()
		return err
	}
	return ep, nil
}

// reserveIsolated charges the worker's largest footprint up front: each
// device's weight share plus a context for every sequence the instance may
// hold. The host cannot see the worker's lazy context leases.
func reserveIsolated(path string, spec model.Spec, o CPUOptions) (*memory.Reservation, error) {
	if o.Devices == "" {
		return nil, errors.New("an isolated VRAM budget requires explicit or automatically placed devices")
	}
	st, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	ratios, err := llamacpp.LayerRatios(o.Devices, o.Split, o.OffloadLayers)
	if err != nil {
		return nil, err
	}
	size := uint64(st.Size())
	if partial := partialWeightBytes(path, spec, o); partial > 0 {
		size = partial
	}
	for _, a := range o.Adapters {
		if as, err := os.Stat(a.Path); err == nil {
			size += uint64(as.Size())
		}
	}
	var total float64
	for _, r := range ratios {
		total += float64(r)
	}
	sequences := o.Parallel + o.Sessions + o.PrefixSlots
	if o.Batch && len(o.Adapters) > 0 {
		sequences += o.Parallel
	}
	contexts := uint64(max(1, sequences)) * o.VRAM.ContextMiB()
	names := strings.Split(o.Devices, ",")
	charges := make([]memory.DeviceCharge, len(names))
	for i, name := range names {
		weights := uint64(math.Ceil(float64(size) * float64(ratios[i]) / total / (1 << 20)))
		charges[i] = memory.DeviceCharge{Name: name, WeightMiB: weights + contexts, FreeBytes: func() uint64 { return math.MaxUint64 }}
	}
	return memory.ReserveDevices(o.VRAM, charges)
}

// DefaultImageHangTimeout bounds an image worker that reports no progress. A
// single Qwen-Image sampling step on CPU can exceed two minutes, and the
// eager-load probe plus VAE decode happen without sampling events.
const DefaultImageHangTimeout = 10 * time.Minute

// workerImageLoad asks a worker to open one image model. The resolved spec
// carries the component digests the worker rechecks before loading.
type workerImageLoad struct {
	Spec    ImageSpec
	Options CPUOptions
}

// loadImageIsolated reserves the instance's whole footprint in the host, then
// starts a worker that loads the sd.cpp context with the budgets removed.
// sd.cpp lives only in that child, so its ggml never shares the host address
// space with llama.cpp.
func loadImageIsolated(spec ImageSpec, o CPUOptions) (*endpoint, error) {
	o, err := imageOptions(o)
	if err != nil {
		return nil, err
	}
	iso := *o.Isolation
	if iso.HangTimeout == 0 {
		iso.HangTimeout = DefaultImageHangTimeout
	}
	cmd, err := iso.command()
	if err != nil {
		return nil, err
	}
	device := imageDevice(spec, o)
	estimated := spec.EstimateMiB(spec.Defaults.MaxWidth, spec.Defaults.MaxHeight)
	var reservation *memory.Reservation
	if o.VRAM != nil && device != "" {
		// The host cannot see the worker's allocations, so charge the whole
		// estimate once and release it at unload. The child gets the same
		// figure as max_vram, as the in-process path does.
		reservation, err = memory.ReserveDevices(o.VRAM, []memory.DeviceCharge{{
			Name: device, FreeBytes: func() uint64 { return ^uint64(0) }, WeightMiB: estimated,
		}})
		if err != nil {
			return nil, err
		}
		if spec.MaxVRAM == "" {
			spec.MaxVRAM = fmt.Sprintf("%dM", estimated)
		}
	}
	release := func() {
		if reservation != nil {
			reservation.Release()
		}
	}
	child := o
	child.Isolation, child.VRAM = nil, nil
	body, err := json.Marshal(workerLoad{Image: &workerImageLoad{Spec: spec, Options: child}})
	if err != nil {
		release()
		return nil, err
	}
	r := &remote{hang: iso.HangTimeout}
	var first *Status
	cfg := iso.config(cmd)
	cfg.Status = r.setStatus
	cfg.Init = func(ctx context.Context, c *isolate.Client) error {
		// isolate.Start publishes the Worker only after Init returns; track
		// the connection now so a forced shutdown can interrupt the load.
		untrack := trackWorker(o.Isolation, c.Kill)
		defer untrack()
		f, err := c.Call(ctx, &isolate.Frame{Method: "load", Body: body}, false, nil)
		if err != nil {
			return err
		}
		if f.Err != nil {
			err := wireError(f.Err)
			// A failed image load carries its probe result for status.
			if len(f.Err.Detail) > 0 {
				var probe ImageProbe
				if json.Unmarshal(f.Err.Detail, &probe) == nil {
					return &imageProbeError{err: err, probe: probe}
				}
			}
			return err
		}
		st := new(Status)
		if err := json.Unmarshal(f.Body, st); err != nil {
			return err
		}
		if first == nil {
			first = st
		}
		r.setStatus(f.Body)
		return nil
	}
	w, err := isolate.Start(cfg)
	if err != nil {
		release()
		return nil, err
	}
	untrack := trackWorker(o.Isolation, w.Kill)
	r.worker = w
	b := &imageBackend{
		spec: spec, device: device, estimated: estimated,
		stats: newImageStatsState(), remoteGenerate: r.generateImage,
	}
	if first != nil && first.Image != nil {
		// Eager loading made the child's weights resident during the probe.
		b.version, b.measured = first.Image.Version, first.Image.MeasuredMiB
		b.probe = first.Image.Probe
	}
	ep := &endpoint{
		spec: model.Spec{Info: model.Info{ID: spec.ID, SHA256: spec.Digest, Architecture: "image"}},
		caps: Capabilities{Image: true}, backend: "sdcpp", image: b,
		digests:      o.digestCache,
		admission:    scheduler.NewAdmission(1, o.Queue, o.QueueTimeout),
		observations: new(observe.Recorder), remote: r, deviceNames: device,
	}
	ep.close = func() error {
		err := w.Close()
		untrack()
		release()
		return err
	}
	return ep, nil
}

// workerSpeechLoad asks a worker to open one whisper model. The resolved spec
// carries the model digest the child rechecks before loading.
type workerSpeechLoad struct {
	Spec    SpeechSpec
	Options CPUOptions
}

// transcribe sends one transcription to the worker. The watched call turns
// the worker's periodic progress frames into watchdog liveness; cancelling
// ctx forwards a cancel frame, which aborts whisper.cpp between decoder steps.
func (r *remote) transcribe(ctx context.Context, req SpeechRequest) (SpeechResult, error) {
	c, err := r.worker.Client(ctx)
	if err != nil {
		return SpeechResult{}, lost(err)
	}
	wire := &isolate.TranscribeRequest{
		Audio: req.Audio, Language: req.Language, Prompt: req.Prompt,
		Temperature: req.Temperature,
	}
	if req.Translate != nil {
		wire.TranslateSet, wire.Translate = true, *req.Translate
	}
	if t := observe.Active(ctx); t != nil {
		wire.RequestID = t.ID()
	}
	f, err := c.Call(ctx, &isolate.Frame{Method: "transcribe", Transcribe: wire}, true, nil)
	if f != nil && f.Reply != nil && f.Reply.Status != nil {
		r.setStatus(f.Reply.Status)
	}
	if err == nil && f.Err != nil {
		err = wireError(f.Err)
	}
	if err != nil {
		if ctx.Err() != nil {
			return SpeechResult{}, ctx.Err()
		}
		return SpeechResult{}, lost(err)
	}
	if f.Reply == nil || f.Reply.Transcribe == nil {
		return SpeechResult{}, fmt.Errorf("%w: worker returned no transcription", contracts.ErrBackend)
	}
	out := SpeechResult{
		Text: f.Reply.Transcribe.Text, Language: f.Reply.Transcribe.Language,
		Task: f.Reply.Transcribe.Task, Audio: f.Reply.Transcribe.Audio,
	}
	for _, s := range f.Reply.Transcribe.Segments {
		out.Segments = append(out.Segments, SpeechSegment{Text: s.Text, Start: s.Start, End: s.End})
	}
	return out, nil
}

// probeDevices enumerates devices in a short-lived worker, so that automatic
// placement of isolated instances never loads llama.cpp into the host.
func probeDevices(lib string, iso *Isolation) ([]llamacpp.Device, error) {
	cmd, err := iso.command()
	if err != nil {
		return nil, err
	}
	w, err := isolate.Start(iso.config(cmd))
	if err != nil {
		return nil, err
	}
	untrack := trackWorker(iso, w.Kill)
	defer untrack()
	defer w.Close()
	ctx, cancel := context.WithTimeout(context.Background(), cmp.Or(iso.LoadTimeout, isolate.DefaultLoadTimeout))
	defer cancel()
	c, err := w.Client(ctx)
	if err != nil {
		return nil, err
	}
	body, _ := json.Marshal(lib)
	f, err := c.Call(ctx, &isolate.Frame{Method: "devices", Body: body}, false, nil)
	if err != nil {
		return nil, err
	}
	if f.Err != nil {
		return nil, wireError(f.Err)
	}
	var out []probedDevice
	if err := json.Unmarshal(f.Body, &out); err != nil {
		return nil, err
	}
	gpus := make([]llamacpp.Device, len(out))
	for i, g := range out {
		gpus[i] = llamacpp.Device{Name: g.Name, Backend: g.Backend, Description: g.Description, FreeBytes: g.FreeBytes, TotalBytes: g.TotalBytes}
	}
	return gpus, nil
}

type probedDevice struct {
	Name, Backend, Description string
	FreeBytes, TotalBytes      uint64
}

// Error codes carry sentinels across the process boundary.
var wireSentinels = []struct {
	code string
	err  error
}{
	{"canceled", context.Canceled},
	{"deadline", context.DeadlineExceeded},
	{"policy", ErrPolicy},
	{"unsupported", ErrUnsupported},
	{"stale", cache.ErrStale},
	{"identity", cache.ErrIdentity},
	{"closed", ErrClosed},
	{"worker", ErrWorker},
	{"busy", scheduler.ErrBusy},
	{"context", contracts.ErrContextOverflow},
	{"backend", contracts.ErrBackend},
}

func errorCode(err error) string {
	// sd.cpp reports request-class failures as statuses, not sentinels. Map
	// them so an isolated image request keeps the in-process HTTP status.
	var se *sdcpp.Error
	if errors.As(err, &se) {
		switch se.Status {
		case sdcpp.StatusInvalidArgument, sdcpp.StatusUnknownKey, sdcpp.StatusTypeMismatch, sdcpp.StatusOutOfRange:
			return "policy"
		case sdcpp.StatusUnsupported:
			return "unsupported"
		}
	}
	if errors.Is(err, sdcpp.ErrInvalidImage) {
		return "policy"
	}
	// whisper.cpp has no sentinels shared with the host beyond these; a bad
	// request (unknown language, impossible duration) is a policy rejection,
	// while a failed model load or native transcription is a backend fault.
	var mismatch *whisper.VersionMismatchError
	switch {
	case errors.Is(err, whisper.ErrInvalidParam):
		return "policy"
	case errors.Is(err, whisper.ErrUnsupportedPlatform), errors.As(err, &mismatch):
		return "unsupported"
	case errors.Is(err, whisper.ErrModelLoad), errors.Is(err, whisper.ErrTranscribe), errors.Is(err, whisper.ErrClosed):
		return "backend"
	}
	for _, s := range wireSentinels {
		if errors.Is(err, s.err) {
			return s.code
		}
	}
	return ""
}

type remoteError struct {
	msg  string
	base error
}

func (e *remoteError) Error() string { return e.msg }
func (e *remoteError) Unwrap() error { return e.base }

func wireError(e *isolate.Error) error {
	for _, s := range wireSentinels {
		if s.code != e.Code {
			continue
		}
		// A context overflow keeps its counted fields so the host can map it
		// back to the same 400 body and errors.As value as an in-process run.
		if errors.Is(s.err, contracts.ErrContextOverflow) && len(e.Detail) > 0 {
			var overflow contracts.ContextOverflowError
			if json.Unmarshal(e.Detail, &overflow) == nil {
				return &overflow
			}
		}
		return &remoteError{e.Message, s.err}
	}
	return errors.New(e.Message)
}

func (o CPUOptions) validateIsolation() error {
	if o.Isolation == nil {
		return nil
	}
	if o.Backend != "llama" {
		return fmt.Errorf("%w: isolation runs llama.cpp workers and requires the llama backend", ErrUnsupported)
	}
	if o.OffloadLayers == metal.Auto {
		return fmt.Errorf("%w: automatic Metal planning cannot run isolated, set GPU layers", ErrUnsupported)
	}
	return o.Isolation.validate()
}
