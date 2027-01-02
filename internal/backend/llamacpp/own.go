package llamacpp

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"math"
	"os"
	"runtime"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/generation"
	applog "github.com/tingly-dev/tingly-infer/internal/log"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/placement"
	"github.com/tingly-dev/tingly-infer/internal/sampling"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	tpl "github.com/tingly-dev/tingly-infer/internal/template"
	llamabind "github.com/tingly-dev/tingly-infer/llama"
	"github.com/tingly-dev/tingly-infer/tokenizer"
)

// ownModel is the llama.cpp engine. It drives the self-owned public llama
// binding through chunked prefill/decode, dynamic batching, KV session state,
// native grammar, device placement, built-in templates, pooled embeddings,
// LoRA adapters, the mtmd media path and tiered KV offload.
type ownModel struct {
	*generation.Model
	lib     *llamabind.Library
	model   *llamabind.Model
	steps   *scheduler.Batcher[int32]
	account *memory.Account
	window  int
	kvType  model.KVType
	offload bool
	kvHost  bool // KV cache and KQV ops stay in host memory
	timing  bool

	// mediaMu serializes mtmd tokenization against eval: both touch the
	// projector's shared preprocessor, and only eval has its own lock.
	mediaMu     sync.Mutex
	adapters    map[string]*ownAdapter
	projector   *llamabind.Projector
	embedding   bool
	encoder     bool
	pooling     string
	embedDim    int
	embedTokens int
}

// ownAdapter keeps one native adapter handle together with its reported state.
// A failed adapter stays in the map with a nil handle so requests that name it
// get a clear error while the base model keeps serving.
type ownAdapter struct {
	handle *llamabind.Adapter
	info   backend.AdapterInfo
}

// Load opens one llama.cpp checkpoint through the self-owned binding.
func Load(path string, spec model.Spec, opts backend.Config) (*backend.Engine, error) {
	return loadOwn(path, spec, opts)
}

func loadOwn(path string, spec model.Spec, opts backend.Config) (*backend.Engine, error) {
	if opts.Library == "" {
		return nil, errors.New("llama requires a trusted library directory")
	}
	if opts.Context <= 0 {
		return nil, errors.New("llama context must be positive")
	}
	lib, err := OpenLibrary(opts.Library)
	if err != nil {
		return nil, err
	}
	params, err := lib.DefaultModelParams()
	if err != nil {
		return nil, err
	}
	// The runtime resolves automatic placement, Metal planning, manual
	// device/split selection and the device ledger before Load. Translate those
	// names to this library's handles and hand the result to llama.cpp.
	var devices []llamabind.Device
	var label string
	var ratios []float32
	var split string
	if opts.OffloadLayers != 0 {
		if !ValidSplitMode(opts.SplitMode) {
			return nil, fmt.Errorf("unknown split mode %q", opts.SplitMode)
		}
		devices, err = ownOffloadDevices(lib, opts.Devices)
		if err != nil {
			return nil, err
		}
		ratios, err = LayerRatios(opts.Devices, opts.Split, opts.OffloadLayers)
		if err != nil {
			return nil, err
		}
		label = strings.Join(deviceNames(devices), ",")
		if params.TensorOverrides, err = ownTensorOverrides(lib, opts.TensorOverrides); err != nil {
			return nil, err
		}
		split = applyOwnPlacement(&params, devices, ratios, opts.OffloadLayers, opts.SplitMode)
	} else {
		// Explicit CPU path (offload-layers 0): clear the placement so a
		// GPU-capable build cannot inherit the library's default devices.
		params.NGpuLayers = 0
		params.Devices = nil
		params.TensorSplit = nil
	}
	var weights *memory.Reservation
	if opts.DeviceBudget != nil && len(devices) > 0 {
		weights, err = ownReserve(path, devices, ratios, opts)
		if err != nil {
			return nil, err
		}
	}
	m := &ownModel{lib: lib, window: opts.Context, kvType: opts.KVType, offload: label != "", kvHost: opts.KVOnHost, timing: opts.Timing}
	gguf, err := lib.LoadModel(path, params)
	if err != nil {
		weights.Release()
		return nil, err
	}
	vocab, err := gguf.VocabSize()
	if err != nil {
		gguf.Free()
		weights.Release()
		return nil, err
	}
	if spec.Tokens != nil && vocab < spec.Tokens.Size() {
		gguf.Free()
		weights.Release()
		return nil, errors.New("llama vocabulary smaller than the tokenizer")
	}
	var encode func([]tokenizer.Segment, bool) ([]int, error)
	if spec.NativeTokenizer {
		encode = m.encodeNative
	}
	if weights != nil {
		m.account = weights.Account()
	}
	// An encoder-only checkpoint has no decoder graph and no chat template, so
	// the Go tokenizer does not cover its vocabulary; llama.cpp tokenizes for
	// Embed. A decoder chat model keeps the prepared chat program.
	if spec.EmbeddingOnly {
		m.Model = &generation.Model{Spec: spec, Window: m.window}
	} else {
		m.Model = generation.Prepare(spec, m.window, encode)
	}
	m.model = gguf
	m.Model.VocabSize = vocab
	m.Model.Decode = m.decodeOwn
	m.Model.Logprobs = true
	// Tool calls use llama.cpp's native grammar sampler, both the full grammar
	// for forced calls and the lazy trigger grammar for auto calls.
	m.Model.NativeGrammar = true
	if spec.Program != nil && spec.Program.Renderer == "llama" {
		// The adapter selected one llama.cpp built-in renderer, so the whole
		// prompt goes through llama_chat_apply_template; the Go and Jinja
		// renderers are not consulted. Validate the name against the loaded
		// build before accepting the model.
		name := spec.Program.Builtin
		builtins, err := lib.ChatBuiltinTemplates()
		if err != nil {
			gguf.Free()
			weights.Release()
			return nil, err
		}
		if !slices.Contains(builtins, name) {
			gguf.Free()
			weights.Release()
			return nil, fmt.Errorf("unknown llama.cpp chat template %q", name)
		}
		m.Model.NativeRender = func(input []tpl.Message) (string, error) {
			messages := make([]llamabind.ChatMessage, len(input))
			for i, message := range input {
				messages[i] = llamabind.ChatMessage{Role: message.Role, Content: message.Content}
			}
			return lib.ChatApplyTemplate(name, messages, true)
		}
	}
	infos := m.loadOwnAdapters(opts.Adapters, spec.Architecture, spec.KV.Blocks)
	if opts.Projector != "" {
		if err := m.loadProjector(opts.Projector); err != nil {
			m.closeOwnAdapters()
			gguf.Free()
			weights.Release()
			return nil, err
		}
	}
	if spec.Embedding {
		if err := m.setupEmbedding(spec, opts); err != nil {
			if m.projector != nil {
				m.projector.Free()
			}
			m.closeOwnAdapters()
			gguf.Free()
			weights.Release()
			return nil, err
		}
	}
	if opts.Batch {
		if err := m.startBatch(opts.Parallel, opts.BatchTokens); err != nil {
			if m.projector != nil {
				m.projector.Free()
			}
			m.closeOwnAdapters()
			gguf.Free()
			weights.Release()
			return nil, err
		}
	}
	engine := &backend.Engine{
		Chat: m.Model, Backend: "llama", Device: label, Quant: "gguf", Adapters: infos, SplitMode: split,
		NewState: func() cache.State { return &ownKV{} },
		Close: func() error {
			if m.steps != nil {
				m.steps.Close()
			}
			if m.projector != nil {
				m.projector.Free()
			}
			m.closeOwnAdapters()
			err := gguf.Free()
			weights.Release()
			return err
		},
	}
	if m.account != nil {
		engine.Account = m.account
	}
	if len(devices) > 0 {
		engine.Memory = ownMeasure(devices)
	}
	if m.steps != nil {
		engine.BatchStats = m.steps.Stats
	}
	if m.embedding {
		engine.Embedder = m
	}
	// The process-wide library is never closed: another model may still use
	// it, and llama.cpp has no safe unload while handles exist.
	return engine, nil
}

// ownOffloadDevices maps the runtime's ordered device names to this library's
// handles. Only local GPU and integrated-GPU devices are eligible; RPC devices
// are excluded because offloading across a network backend is not what the
// placement and ledger code assumes.
func ownOffloadDevices(lib *llamabind.Library, names string) ([]llamabind.Device, error) {
	all, err := lib.Devices()
	if err != nil {
		return nil, err
	}
	return selectOwnDevices(all, names)
}

// selectOwnDevices is the pure part of ownOffloadDevices, split out so the
// CPU-only test host can exercise rejection without a native library. An empty
// name list takes the first eligible device.
func selectOwnDevices(all []llamabind.Device, names string) ([]llamabind.Device, error) {
	byName := make(map[string]llamabind.Device, len(all))
	var eligible []llamabind.Device
	var available []string
	for _, d := range all {
		if d.Type != llamabind.DeviceTypeGPU && d.Type != llamabind.DeviceTypeIGPU {
			continue
		}
		if strings.EqualFold(d.Backend, "RPC") {
			continue
		}
		byName[d.Name] = d
		eligible = append(eligible, d)
		available = append(available, fmt.Sprintf("%s (%s)", d.Name, d.Type))
	}
	if names == "" {
		if len(eligible) == 0 {
			return nil, ownNoGPU("")
		}
		return eligible[:1], nil
	}
	want := strings.Split(names, ",")
	out := make([]llamabind.Device, 0, len(want))
	seen := make(map[string]bool, len(want))
	for _, name := range want {
		if name == "" || seen[name] {
			return nil, fmt.Errorf("empty or duplicate device %q", name)
		}
		seen[name] = true
		d, ok := byName[name]
		if !ok {
			if len(available) == 0 {
				return nil, ownNoGPU(name)
			}
			return nil, fmt.Errorf("no matching local llama GPU (%q); available: %s", name, strings.Join(available, ", "))
		}
		out = append(out, d)
	}
	for _, d := range out[1:] {
		if d.Backend != out[0].Backend {
			return nil, fmt.Errorf("selected devices span multiple backends (%s, %s); use devices from one backend", out[0].Backend, d.Backend)
		}
	}
	return out, nil
}

func ownNoGPU(name string) error {
	if name == "" {
		return errors.New("GPU offload requested, but the llama binding found no local GPU device; this library exposes CPU only")
	}
	return fmt.Errorf("the llama binding found no GPU device matching %q; this library exposes CPU only", name)
}

// applyOwnPlacement fixes the native placement: a single device never splits,
// multiple devices use layer, row or tensor split with the ratios the ledger
// charged (llama.cpp applies tensor_split to layers, rows or tensor slices
// respectively). Row needs a backend split buffer, which llama.cpp only has
// on SYCL; elsewhere it would fail in make_gpu_buft_list ("does not support
// split buffers"), so layer is applied and reported instead. It returns the
// applied mode, empty for one device. loadOwn validates mode before calling
// it.
func applyOwnPlacement(params *llamabind.ModelParams, devices []llamabind.Device, ratios []float32, layers int, mode string) string {
	params.NGpuLayers = int32(layers)
	params.Devices = devices
	params.MainGPU = 0 // index within the selected device list
	params.SplitMode = llamabind.SplitModeNone
	params.TensorSplit = nil
	if len(devices) > 1 {
		params.SplitMode = llamabind.SplitModeLayer
		params.TensorSplit = ratios
		switch {
		case mode == "row" && rowBackend(devices[0].Backend):
			params.SplitMode = llamabind.SplitModeRow
			return "row"
		case mode == "tensor":
			params.SplitMode = llamabind.SplitModeTensor
			return "tensor"
		}
		return "layer"
	}
	return ""
}

// rowBackend reports whether llama.cpp implements the row split on backend
// (ggml_backend_split_buffer_type). Upstream only has it on SYCL, so CUDA
// and the other backends fall back to a layer split instead of asking
// llama.cpp for a split buffer it does not provide.
func rowBackend(backend string) bool {
	return placement.RowSupported(backend)
}

// ownTensorOverrides resolves rule device names against this library: "CPU"
// is the host CPU device, anything else an engine device name.
func ownTensorOverrides(lib *llamabind.Library, rules []backend.TensorOverride) ([]llamabind.TensorOverride, error) {
	if len(rules) == 0 {
		return nil, nil
	}
	all, err := lib.Devices()
	if err != nil {
		return nil, err
	}
	return selectTensorOverrides(all, rules)
}

func selectTensorOverrides(all []llamabind.Device, rules []backend.TensorOverride) ([]llamabind.TensorOverride, error) {
	out := make([]llamabind.TensorOverride, len(rules))
	for i, r := range rules {
		k := slices.IndexFunc(all, func(d llamabind.Device) bool {
			if strings.EqualFold(r.Device, "CPU") {
				return d.Type == llamabind.DeviceTypeCPU
			}
			return d.Name == r.Device
		})
		if k < 0 {
			return nil, fmt.Errorf("tensor override %q: the llama binding found no device %q", r.Pattern, r.Device)
		}
		out[i] = llamabind.TensorOverride{Pattern: r.Pattern, Device: all[k]}
	}
	return out, nil
}

func deviceNames(devices []llamabind.Device) []string {
	out := make([]string, len(devices))
	for i, d := range devices {
		out[i] = d.Name
	}
	return out
}

// ownReserve charges the weights against the shared device ledger using the
// same split proportions llama.cpp receives.
func ownReserve(path string, devices []llamabind.Device, ratios []float32, opts backend.Config) (*memory.Reservation, error) {
	info, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	size := uint64(info.Size())
	if opts.DeviceWeightMiB > 0 {
		size = opts.DeviceWeightMiB << 20
	}
	// Adapter buffers are allocated next to the weights and follow the same
	// layer placement. reserveIsolated and the Metal planner charge them the
	// same way.
	for _, a := range opts.Adapters {
		if as, err := os.Stat(a.Path); err == nil {
			size += uint64(as.Size())
		}
	}
	var total float64
	for _, r := range ratios {
		total += float64(r)
	}
	charges := make([]memory.DeviceCharge, len(devices))
	for i, d := range devices {
		dev := d
		charges[i] = memory.DeviceCharge{
			ID:        placement.GGMLDeviceID(d.BusID, d.Name),
			Name:      d.Name,
			WeightMiB: uint64(math.Ceil(float64(size) * float64(ratios[i]) / total / (1 << 20))),
			FreeBytes: func() uint64 {
				// Refresh the snapshot; a device without a live handle (tests)
				// falls back to the enumeration value.
				if free, _, err := dev.Memory(); err == nil && free > 0 {
					return free
				}
				return dev.FreeBytes
			},
		}
	}
	return memory.ReserveDevices(opts.DeviceBudget, charges)
}

// ownMeasure snapshots each device's free memory after loading. FreeBefore
// comes from the enumeration the placement used.
func ownMeasure(devices []llamabind.Device) []backend.DeviceMemory {
	out := make([]backend.DeviceMemory, len(devices))
	for i, d := range devices {
		out[i] = backend.DeviceMemory{ID: placement.GGMLDeviceID(d.BusID, d.Name), Name: d.Name, FreeBefore: d.FreeBytes, TotalBytes: d.TotalBytes}
		if free, _, err := d.Memory(); err == nil {
			out[i].FreeAfter = free
		}
	}
	return out
}

// loadProjector initializes the multimodal projector against the loaded model.
// The projector decides vision/audio support, and
// media prompts use the checkpoint's native template while text-only prompts
// keep the adapter rendering.
func (m *ownModel) loadProjector(path string) error {
	mtmd, err := m.lib.MTMD()
	if err != nil {
		return err
	}
	params := mtmd.DefaultProjectorParams()
	params.UseGPU = m.offload
	params.NThreads = int32(min(runtime.GOMAXPROCS(0), 8))
	projector, err := mtmd.LoadProjector(m.model, path, params)
	if err != nil {
		return fmt.Errorf("mtmd projector: %w", err)
	}
	if !projector.SupportsVision() && !projector.SupportsAudio() {
		projector.Free()
		return errors.New("projector has no multimodal encoder")
	}
	m.projector = projector
	m.MediaDecode = m.decodeMediaOwn
	m.Vision = projector.SupportsVision()
	m.Audio = projector.SupportsAudio()
	// Media prompts must follow the checkpoint's own template: the adapter
	// metadata often falls back to a generic ChatML that lacks the image/audio
	// markers this model was trained with. Text-only prompts keep the adapter
	// rendering so tools and reasoning survive.
	template, terr := m.model.ChatTemplate("")
	if terr == nil && template != "" {
		m.MediaProgram = &tpl.Program{Renderer: "llama"}
		m.MediaRender = func(input []tpl.Message) (string, error) {
			msgs := make([]llamabind.ChatMessage, len(input))
			for i, msg := range input {
				msgs[i] = llamabind.ChatMessage{Role: msg.Role, Content: msg.Content}
			}
			return m.lib.ChatApplyTemplate(template, msgs, true)
		}
	}
	return nil
}

// encodeNative uses the native vocabulary for every segment, adding BOS only
// at the start and parsing special tokens only in trusted template segments.
func (m *ownModel) encodeNative(parts []tokenizer.Segment, addBOS bool) ([]int, error) {
	var ids []int
	for _, part := range parts {
		if part.Text == "" {
			continue
		}
		tokens, err := m.model.Tokenize(part.Text, addBOS && len(ids) == 0, part.Special)
		if err != nil {
			return nil, err
		}
		if len(tokens) == 0 {
			return nil, errors.New("empty tokenization for nonempty segment")
		}
		for _, token := range tokens {
			ids = append(ids, int(token))
		}
	}
	return ids, nil
}

// decodeOwn is the text decode loop over the self-owned binding. It mirrors
// decodeLlama step for step so the two bindings produce identical greedy
// output and logits on the same library: chunked prefill, the final prompt
// position replayed as a one-token step for persistent KV, the in-house sampler
// hand-off, optional native grammar masking, cancellation between steps and
// the shared decode batcher.
func (m *ownModel) decodeOwn(ctx context.Context, prompt []int, limit int, stateCache cache.State, opts generation.Sampling, yield func(sampling.Result) error) (int, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	lora, err := m.ownAdapter(opts.Adapter)
	if err != nil {
		return 0, err
	}
	ids := make([]int32, len(prompt))
	for i, id := range prompt {
		if id < 0 || id >= m.Model.VocabSize {
			return 0, fmt.Errorf("%w: invalid token", contracts.ErrBackend)
		}
		ids[i] = int32(id)
	}
	kv, persistent := stateCache.(*ownKV)
	var lane *scheduler.Step[int32]
	cached := 0
	// The shared decode batch applies one adapter to the whole context, so
	// adapter requests get a private KV context instead of joining a lane.
	if m.steps != nil && !persistent && lora == nil {
		lane = m.steps.Acquire()
		defer m.steps.Release(lane)
	} else {
		if !persistent {
			kv = &ownKV{}
			defer kv.Dispose()
		}
		if kv.state == nil {
			if err := m.initContext(kv, 1, min(m.window, 256)); err != nil {
				return 0, err
			}
		} else if kv.ctxBatch < min(len(ids), 256) {
			// A session left by a media request has a context sized for its
			// chunks; rebuild it before submitting a larger text chunk.
			kv.release()
			if err := m.initContext(kv, 1, min(m.window, 256)); err != nil {
				return 0, err
			}
		}
		if err := kv.applyPending(); err != nil {
			return 0, fmt.Errorf("%w: restore KV: %v", contracts.ErrBackend, err)
		}
		var err error
		cached, err = m.rewind(kv, ids)
		if err != nil {
			return 0, fmt.Errorf("%w: reset KV: %v", contracts.ErrBackend, err)
		}
		if lora != nil {
			// A cached context only ever sees the adapter named in its cache
			// key. Scale zero leaves the base weights active.
			if err := kv.state.SetAdapters([]*llamabind.Adapter{lora}, []float32{opts.Adapter.Scale}); err != nil {
				return 0, fmt.Errorf("%w: set LoRA adapter %q: %v", contracts.ErrBackend, opts.Adapter.Name, err)
			}
		}
	}
	ids = ids[cached:]

	// A tool call arrives with a GBNF document compiled for this template.
	// llama.cpp's native sampler enforces it token by token (lazily, when the
	// request carries trigger patterns); if the library rejects the grammar,
	// keep decoding through the prompt parser.
	var grammar *llamabind.Sampler
	var tokenData []llamabind.TokenData
	if opts.Grammar != "" {
		var g *llamabind.Sampler
		var gerr error
		if len(opts.Triggers) > 0 {
			g, gerr = m.model.NewGrammarSamplerLazy(opts.Grammar, "root", opts.Triggers)
		} else {
			g, gerr = m.model.NewGrammarSampler(opts.Grammar, "root")
		}
		if gerr != nil || g == nil {
			sum := sha256.Sum256([]byte(opts.Grammar))
			m.NoteGrammarFailure(fmt.Errorf("llama.cpp rejected the generated grammar %x", sum[:8]))
			if opts.OnGrammarFallback != nil {
				opts.OnGrammarFallback()
			}
		} else {
			grammar = g
			defer grammar.Free()
			tokenData = make([]llamabind.TokenData, m.Model.VocabSize)
		}
	}

	params := opts.Params
	sampler := sampling.New(params)
	// Presence and frequency penalties read the history, prompt included.
	sampler.Observe(prompt...)
	generated := make([]int, 0, limit)
	trace := observe.From(ctx)
	trace.StartPrefill(len(ids))
	pos := cached
	for len(generated) < limit {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		n := min(len(ids), 256)
		// Cached prompts always replay the last position as a one-token step.
		// Use the same logits path on the initial fill to reduce rounding drift.
		if persistent && len(ids) > 1 {
			n = min(n, len(ids)-1)
		}
		last := len(ids) == n
		var logits []float32
		var err error
		if lane != nil {
			// The batcher chunks the whole prompt under its step budget.
			n = len(ids)
			logits, err = m.steps.Submit(ctx, lane, ids)
			if err != nil {
				return 0, err
			}
		} else {
			logits, err = m.decodeChunk(kv, ids[:n], pos, last)
			if err != nil {
				return 0, err
			}
			if persistent {
				kv.tokens = append(kv.tokens, ids[:n]...)
			}
		}
		pos += n
		ids = ids[n:]
		if len(ids) > 0 {
			trace.Step()
			continue
		}
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		if err != nil || len(logits) == 0 {
			return 0, fmt.Errorf("%w: logits unavailable (%v)", contracts.ErrBackend, err)
		}
		if len(generated) == 0 {
			trace.FirstLogits()
		}
		if params.LogitProcessor != nil {
			params.LogitProcessor(generated, logits)
		}
		if grammar != nil {
			// The grammar sampler masks logits for tokens that would break the
			// call; the in-house sampler still chooses among the rest.
			n := min(len(logits), len(tokenData))
			for i := 0; i < n; i++ {
				tokenData[i] = llamabind.TokenData{ID: int32(i), Logit: logits[i]}
			}
			if err := grammar.Apply(tokenData[:n]); err != nil {
				return 0, fmt.Errorf("%w: grammar sampler: %v", contracts.ErrBackend, err)
			}
			for i := 0; i < n; i++ {
				logits[i] = tokenData[i].Logit
			}
		}
		info, err := sampler.SampleWithInfo(logits)
		if err != nil {
			return 0, fmt.Errorf("%w: %v", contracts.ErrBackend, err)
		}
		token := info.ID
		eog, err := m.model.IsEOG(int32(token))
		if err != nil {
			return 0, err
		}
		if slices.Contains(params.StopIDs, token) || eog {
			break
		}
		if grammar != nil {
			if err := grammar.Accept(int32(token)); err != nil {
				return 0, err
			}
		}
		if err := yield(info); err != nil {
			if errors.Is(err, contracts.ErrHalt) {
				break
			}
			return 0, err
		}
		generated = append(generated, token)
		ids = []int32{int32(token)}
	}
	return cached, nil
}

// decodeChunk decodes one prompt chunk into the state's reusable batch. The
// batch marks only the final entry for an output row.
func (m *ownModel) decodeChunk(kv *ownKV, ids []int32, pos int, wantLogits bool) ([]float32, error) {
	if len(ids) == 0 {
		return nil, nil
	}
	batch, err := m.batch(kv, len(ids))
	if err != nil {
		return nil, err
	}
	batch.Clear()
	for i, id := range ids {
		if err := batch.Add(id, int32(pos+i), 0, i == len(ids)-1); err != nil {
			return nil, fmt.Errorf("%w: %v", contracts.ErrBackend, err)
		}
	}
	if err := kv.state.Decode(batch); err != nil {
		return nil, fmt.Errorf("%w: decode: %v", contracts.ErrBackend, err)
	}
	if !wantLogits {
		return nil, nil
	}
	logits, err := kv.state.Logits(-1)
	if err != nil || len(logits) == 0 {
		return nil, fmt.Errorf("%w: logits unavailable (%v)", contracts.ErrBackend, err)
	}
	return logits, nil
}

// batch reuses the state's native batch when it is large enough.
func (m *ownModel) batch(kv *ownKV, n int) (*llamabind.Batch, error) {
	if kv.batch != nil && kv.batchCap >= n {
		return kv.batch, nil
	}
	if kv.batch != nil {
		kv.batch.Free()
		kv.batch, kv.batchCap = nil, 0
	}
	b, err := m.lib.NewBatch(n)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", contracts.ErrBackend, err)
	}
	kv.batch, kv.batchCap = b, n
	return b, nil
}

// contextParams mirrors initContext's shape for one bound state.
func (m *ownModel) contextParams(n, batch int) (llamabind.ContextParams, error) {
	p, err := m.lib.DefaultContextParams()
	if err != nil {
		return llamabind.ContextParams{}, err
	}
	p.NSeqMax = uint32(n)
	p.NCtx = uint32(m.window * n)
	p.NBatch = uint32(batch)
	p.NUbatch = p.NBatch
	p.NThreads = int32(min(runtime.GOMAXPROCS(0), 8))
	p.NThreadsBatch = p.NThreads
	// A device-resident model also keeps KQV and host
	// ops on the device. A CPU load leaves both off so a GPU-capable build
	// cannot move work the device account is not tracking. KVOnHost keeps the
	// KV cache (and with it the KQV ops) in host memory.
	p.OffloadKQV = m.offload && !m.kvHost
	p.OpOffload = m.offload
	if m.kvType.Quantized() {
		// K and V share the configured type. llama.cpp requires flash
		// attention for a quantized V cache; AUTO enables it where the
		// backend supports it and NewContext reports the rest.
		kind := ownKVType(m.kvType)
		p.TypeK, p.TypeV = kind, kind
		p.FlashAttnType = llamabind.FlashAttnTypeAuto
	}
	return p, nil
}

// initContext creates the state's native context and charges its device lease.
func (m *ownModel) initContext(kv *ownKV, n, batch int) error {
	p, err := m.contextParams(n, batch)
	if err != nil {
		return err
	}
	lease, err := m.account.Contexts(n)
	if err != nil {
		return err
	}
	started := time.Now()
	state, err := m.lib.NewContext(m.model, p)
	logStage(m.timing, "context_create", time.Since(started))
	if err != nil {
		lease.Release()
		if m.kvType.Quantized() {
			return fmt.Errorf("%w: %v (a %s KV cache requires flash attention support on this backend)", contracts.ErrBackend, err, m.kvType)
		}
		return fmt.Errorf("%w: %v", contracts.ErrBackend, err)
	}
	// llama.cpp may shrink the per-sequence cache when the device cannot hold
	// the requested window (more likely once layers live on a GPU). Refuse it
	// at creation instead of decoding past the usable KV.
	if n > 1 && (state.NSeqMax() < uint32(n) || state.NCtxSeq() < uint32(m.window)) {
		state.Free()
		lease.Release()
		return fmt.Errorf("%w: insufficient context per sequence", contracts.ErrBackend)
	}
	kv.lease, kv.state, kv.ctxBatch = lease, state, batch
	return nil
}

// ownKVType maps the configured KV type to the binding's storage type.
func ownKVType(t model.KVType) llamabind.GgmlType {
	switch t {
	case model.KVTypeQ8_0:
		return llamabind.GgmlTypeQ80
	case model.KVTypeQ4_0:
		return llamabind.GgmlTypeQ40
	}
	return llamabind.GgmlTypeF16
}

// logStage reports a lazy load-time stage. It is emitted at info level when
// -timing is on and debug otherwise, matching the runtime's lazy load stages.
func logStage(timing bool, name string, d time.Duration) {
	level := applog.LevelDebug
	if timing {
		level = applog.LevelInfo
	}
	applog.Log(context.Background(), level, "model_stage", "stage", name, "duration_ms", float64(d)/1e6)
}
