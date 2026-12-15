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

	"github.com/tingly-dev/tingly-infer/internal/backend/llamacpp"
	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/device/metal"
	"github.com/tingly-dev/tingly-infer/internal/isolate"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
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
	// without progress (a prefill chunk or a token), for this long. Zero
	// selects 2m. It must exceed the slowest single native step.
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
	return isolate.Config{Command: cmd, HangTimeout: i.HangTimeout, LoadTimeout: i.LoadTimeout, MaxBackoff: i.MaxBackoff}
}

// workerLoad asks a worker to open one model. Budgets stay with the host.
type workerLoad struct {
	Path, SHA256, TemplateSHA string
	Options                   CPUOptions
}

// remote is the host side of an isolated endpoint.
type remote struct {
	worker *isolate.Worker
	hang   time.Duration
	mu     sync.Mutex
	child  *Status // latest snapshot, nil while restarting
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
	s.SessionLimit, s.Sessions, s.IdleTTL = c.SessionLimit, c.Sessions, c.IdleTTL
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
// worker that loads the model with them removed.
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
		if vram, err = reserveIsolated(path, o); err != nil {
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
	release := func() {
		vram.Release()
		if hostBytes > 0 {
			host.Release(hostBytes)
		}
	}
	child := o
	child.Isolation, child.VRAM, child.OffloadHost = nil, nil, nil
	body, err := json.Marshal(workerLoad{Path: path, SHA256: spec.SHA256, TemplateSHA: spec.TemplateSHA, Options: child})
	if err != nil {
		release()
		return nil, err
	}
	r := &remote{hang: cmp.Or(iso.HangTimeout, isolate.DefaultHangTimeout)}
	var first *Status
	cfg := iso.config(cmd)
	cfg.Status = r.setStatus
	cfg.Init = func(ctx context.Context, c *isolate.Client) error {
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
	r.worker = w
	st := first
	ep := &endpoint{spec: spec, caps: st.Capabilities, policy: o.Policy, backend: st.Backend, batch: o.Batch, window: st.Context,
		admission: scheduler.NewAdmission(o.Parallel, o.Queue, o.QueueTimeout),
		quant:     st.Quant, resident: st.Resident, gpuDevice: st.GPUDevice, gpuSplit: o.GPUSplit, splitMode: o.GPUSplitMode, gpuLayers: o.GPULayers,
		account: vram.Account(), observations: new(observe.Recorder), placement: st.Placement, remote: r}
	ep.close = func() error {
		err := w.Close()
		release()
		return err
	}
	return ep, nil
}

// reserveIsolated charges the worker's largest footprint up front: each
// device's weight share plus a context for every sequence the instance may
// hold. The host cannot see the worker's lazy context leases.
func reserveIsolated(path string, o CPUOptions) (*memory.Reservation, error) {
	if o.GPUDevice == "" {
		return nil, errors.New("an isolated VRAM budget requires explicit or automatically placed devices")
	}
	st, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	ratios, err := llamacpp.LayerRatios(o.GPUDevice, o.GPUSplit, o.GPULayers)
	if err != nil {
		return nil, err
	}
	var total float64
	for _, r := range ratios {
		total += float64(r)
	}
	contexts := uint64(max(1, o.Parallel+o.Sessions+o.PrefixSlots)) * o.VRAM.ContextMiB()
	names := strings.Split(o.GPUDevice, ",")
	charges := make([]memory.DeviceCharge, len(names))
	for i, name := range names {
		weights := uint64(math.Ceil(float64(st.Size()) * float64(ratios[i]) / total / (1 << 20)))
		charges[i] = memory.DeviceCharge{Name: name, WeightMiB: weights + contexts, FreeBytes: func() uint64 { return math.MaxUint64 }}
	}
	return memory.ReserveDevices(o.VRAM, charges)
}

// probeGPUs enumerates devices in a short-lived worker, so that automatic
// placement of isolated instances never loads llama.cpp into the host.
func probeGPUs(lib string, iso *Isolation) ([]llamacpp.LlamaGPU, error) {
	cmd, err := iso.command()
	if err != nil {
		return nil, err
	}
	w, err := isolate.Start(iso.config(cmd))
	if err != nil {
		return nil, err
	}
	defer w.Close()
	ctx, cancel := context.WithTimeout(context.Background(), cmp.Or(iso.LoadTimeout, isolate.DefaultLoadTimeout))
	defer cancel()
	c, err := w.Client(ctx)
	if err != nil {
		return nil, err
	}
	body, _ := json.Marshal(lib)
	f, err := c.Call(ctx, &isolate.Frame{Method: "gpus", Body: body}, false, nil)
	if err != nil {
		return nil, err
	}
	if f.Err != nil {
		return nil, wireError(f.Err)
	}
	var out []probedGPU
	if err := json.Unmarshal(f.Body, &out); err != nil {
		return nil, err
	}
	gpus := make([]llamacpp.LlamaGPU, len(out))
	for i, g := range out {
		gpus[i] = llamacpp.LlamaGPU{Name: g.Name, Backend: g.Backend, Description: g.Description, FreeBytes: g.FreeBytes, TotalBytes: g.TotalBytes}
	}
	return gpus, nil
}

type probedGPU struct {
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
	{"backend", contracts.ErrBackend},
}

func errorCode(err error) string {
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
		if s.code == e.Code {
			return &remoteError{e.Message, s.err}
		}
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
	if o.GPULayers == metal.Auto {
		return fmt.Errorf("%w: automatic Metal planning cannot run isolated, set GPU layers", ErrUnsupported)
	}
	return o.Isolation.validate()
}
