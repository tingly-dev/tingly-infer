package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer"
	"go.yaml.in/yaml/v3"
)

// Keep the versioned file format independent of the Go runtime options.
// Pointer fields distinguish explicit zero values from omitted defaults.
type configFile struct {
	APIVersion string `yaml:"apiVersion"`
	Kind       string `yaml:"kind"`
	Metadata   struct {
		Name        string            `yaml:"name"`
		Labels      map[string]string `yaml:"labels"`
		Annotations map[string]string `yaml:"annotations"`
	} `yaml:"metadata"`
	Spec struct {
		Server struct {
			Port         *int           `yaml:"port"`
			Timeout      *time.Duration `yaml:"timeout"`
			DrainTimeout *time.Duration `yaml:"drainTimeout"`
			Observe      *bool          `yaml:"observe"`
			// RequestRing keeps the most recent request traces for
			// GET /debug/requests. Zero disables the ring; counters stay on.
			RequestRing *int `yaml:"requestRing"`
		} `yaml:"server"`
		Runtime struct {
			Library    *string `yaml:"library"`
			PinnedOnly *bool   `yaml:"pinnedOnly"`
			Context    *int    `yaml:"context"`
			// LlamaBinding is accepted only to reject it: the self-owned llama
			// package is the only binding. Any value fails configuration load.
			LlamaBinding *string `yaml:"llamaBinding"`
			// DefaultMaxTokens caps requests that omit max_tokens.
			DefaultMaxTokens *int `yaml:"defaultMaxTokens"`
			// ContextOverflow is "error" or "truncate" for a prompt that does
			// not fit the window. Omitted keeps the backwards-compatible error.
			ContextOverflow *string `yaml:"contextOverflow"`
			// DigestCacheFile opts into a cross-process digest cache. Empty
			// leaves the persistent cache disabled; only the in-process cache
			// runs. The file must live in a directory only the deployment
			// operator can write.
			DigestCacheFile *string        `yaml:"digestCacheFile"`
			Parallel        *int           `yaml:"parallel"`
			Queue           *int           `yaml:"queue"`
			QueueTimeout    *time.Duration `yaml:"queueTimeout"`
			Batch           *bool          `yaml:"batch"`
			BatchTokens     *int           `yaml:"batchTokens"`
			Sessions        *int           `yaml:"sessions"`
			SessionTTL      *time.Duration `yaml:"sessionTTL"`
			OffloadLayers   *int           `yaml:"offloadLayers"`
			// VDevice runs every model on simulated hardware: a vdevice
			// profile or scenario file. Experimental.
			VDevice *string `yaml:"vdevice"`
			// KVType is the llama.cpp KV cache element type for models that
			// do not override it: f16, q8_0 or q4_0.
			KVType *string `yaml:"kvType"`
			// Isolation is inProcess (default) or worker: one supervised
			// backend process per instance. Models may override it.
			Isolation         *string        `yaml:"isolation"`
			WorkerHangTimeout *time.Duration `yaml:"workerHangTimeout"`
			// MemoryPressure reacts to OS memory pressure. It accepts "off"
			// (or "on") or a mapping of thresholds; see memoryPressureEntry.
			MemoryPressure *memoryPressureEntry `yaml:"memoryPressure"`
		} `yaml:"runtime"`
		Resources struct {
			MaxLoaded        *int    `yaml:"maxLoaded"`
			DeviceMiB        *uint64 `yaml:"deviceMiB"`
			DeviceContextMiB *uint64 `yaml:"deviceContextMiB"`
			// DeviceLimits overrides deviceMiB per device, keyed by stable
			// device ID (local/ggml/0000:01:00.0) or engine name (CUDA0).
			DeviceLimits map[string]uint64 `yaml:"deviceLimits"`
		} `yaml:"resources"`
		// Reload controls how a hot reload finds room for replacements.
		Reload struct {
			Wait    *time.Duration `yaml:"wait"`
			InPlace *bool          `yaml:"inPlace"`
		} `yaml:"reload"`
		// Routing tunes cache-aware replica routing. Omitted values keep the
		// built-in defaults.
		Routing struct {
			CacheWeight *int `yaml:"cacheWeight"`
			PinWeight   *int `yaml:"pinWeight"`
		} `yaml:"routing"`
		Models []modelEntry `yaml:"models"`
	} `yaml:"spec"`
}

// memoryPressureEntry accepts either a scalar mode ("off" disables the monitor,
// "on" keeps defaults) or a mapping of thresholds. Omitted fields keep the
// built-in defaults.
type memoryPressureEntry struct {
	Mode            string
	LowPercent      *float64
	HighPercent     *float64
	CriticalPercent *float64
	Interval        *time.Duration
	Cooldown        *time.Duration
}

func (m *memoryPressureEntry) UnmarshalYAML(node *yaml.Node) error {
	switch node.Kind {
	case yaml.ScalarNode:
		switch strings.ToLower(strings.TrimSpace(node.Value)) {
		case "off", "false", "disabled":
			m.Mode = "off"
		case "on", "true", "auto", "enabled":
			m.Mode = "on"
		default:
			return fmt.Errorf("memoryPressure must be off, on or a mapping, got %q", node.Value)
		}
		return nil
	case yaml.MappingNode:
		seen := map[string]bool{}
		for i := 0; i+1 < len(node.Content); i += 2 {
			key, val := node.Content[i].Value, node.Content[i+1]
			if seen[key] {
				return fmt.Errorf("memoryPressure: duplicate field %q", key)
			}
			seen[key] = true
			percent := func(dst **float64, minOK, maxOK float64) error {
				var f float64
				if err := val.Decode(&f); err != nil {
					return err
				}
				if math.IsNaN(f) || math.IsInf(f, 0) || f < minOK || f > maxOK {
					return fmt.Errorf("memoryPressure.%s out of range: %v", key, f)
				}
				*dst = &f
				return nil
			}
			var err error
			switch key {
			case "lowPercent":
				err = percent(&m.LowPercent, 0, 100)
			case "highPercent":
				err = percent(&m.HighPercent, 0, 100)
			case "criticalPercent":
				err = percent(&m.CriticalPercent, 0, 100)
			case "interval":
				var d time.Duration
				if err = val.Decode(&d); err == nil {
					if d <= 0 || d > time.Hour {
						err = fmt.Errorf("memoryPressure.interval must be in (0, 1h], got %s", d)
					} else {
						m.Interval = &d
					}
				}
			case "cooldown":
				var d time.Duration
				if err = val.Decode(&d); err == nil {
					if d < 0 || d > 24*time.Hour {
						err = fmt.Errorf("memoryPressure.cooldown must be in [0, 24h], got %s", d)
					} else {
						m.Cooldown = &d
					}
				}
			default:
				err = fmt.Errorf("memoryPressure has unknown field %q", key)
			}
			if err != nil {
				return err
			}
		}
		return nil
	default:
		return errors.New("memoryPressure must be off, on or a mapping")
	}
}

// sourceEntry is an optional Hugging Face download plan for one declared
// file. Revision is a branch, tag or commit; a full commit is the only
// revision whose bytes cannot change under the same name. Size, when set, is
// the exact byte count and doubles as the downloader's size limit.
type sourceEntry struct {
	Repo     string `yaml:"repo"`
	Revision string `yaml:"revision"`
	File     string `yaml:"file"`
	SHA256   string `yaml:"sha256"`
	Size     int64  `yaml:"size"`
}

// check rejects descriptors that cannot identify a file. Remote existence and
// content are checked only by pull or the HF resolver.
func (s sourceEntry) check() error {
	if strings.TrimSpace(s.Repo) != s.Repo || s.Repo == "" || len(strings.Split(s.Repo, "/")) != 2 {
		return fmt.Errorf("source.repo must be org/name, got %q", s.Repo)
	}
	for _, part := range strings.Split(s.Repo, "/") {
		if part == "" || part == "." || part == ".." {
			return fmt.Errorf("source.repo must be org/name, got %q", s.Repo)
		}
		for _, r := range part {
			if !(r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' || r == '.' || r == '_' || r == '-') {
				return fmt.Errorf("source.repo has an invalid character %q", r)
			}
		}
	}
	if s.File == "" || strings.HasPrefix(s.File, "/") || strings.Contains(s.File, "\\") {
		return fmt.Errorf("source.file must be a relative repository path, got %q", s.File)
	}
	for _, part := range strings.Split(s.File, "/") {
		if part == "" || part == "." || part == ".." {
			return fmt.Errorf("source.file must be a relative repository path, got %q", s.File)
		}
	}
	if len(s.Revision) > 200 || s.Revision == "." || s.Revision == ".." || strings.ContainsAny(s.Revision, `/\`) || strings.TrimSpace(s.Revision) != s.Revision {
		return fmt.Errorf("invalid source.revision %q", s.Revision)
	}
	for _, r := range s.Revision {
		if r < 0x20 || r == 0x7f {
			return fmt.Errorf("invalid source.revision %q", s.Revision)
		}
	}
	if s.SHA256 != "" {
		b, err := hex.DecodeString(s.SHA256)
		if err != nil || len(b) != sha256.Size {
			return fmt.Errorf("source.sha256 must be 64 hexadecimal characters, got %q", s.SHA256)
		}
		// modelfetch compares the pinned string with the lowercase digest it
		// computes, so an uppercase pin would validate but never match.
		if s.SHA256 != strings.ToLower(s.SHA256) {
			return fmt.Errorf("source.sha256 must be lowercase, got %q", s.SHA256)
		}
	}
	if s.Size < 0 {
		return errors.New("source.size must not be negative")
	}
	return nil
}

type modelEntry struct {
	ID   string `yaml:"id"`
	Path string `yaml:"path"`
	// Source is the optional download plan for Path. Pull fetches it when the
	// file is missing; validate checks it against the local file.
	Source *sourceEntry `yaml:"source"`
	// Adaptors pins LoRA adapters loaded with this text model instance.
	Adapters []adapterRegistration `yaml:"adapters"`
	// MMProj is the trusted multimodal projector for this text model.
	MMProj string `yaml:"mmproj"`
	// MMProjSource is the optional download plan for MMProj.
	MMProjSource *sourceEntry `yaml:"mmprojSource"`
	// Image selects a multi-file diffusion model instead of a text path.
	Image *imageEntry `yaml:"image"`
	// Speech selects a whisper.cpp transcription model instead of a text path.
	Speech    *speechEntry `yaml:"speech"`
	Lifecycle struct {
		KeepAlive  time.Duration `yaml:"keepAlive"`
		Preload    bool          `yaml:"preload"`
		Persistent bool          `yaml:"persistent"`
	} `yaml:"lifecycle"`
	Placement placementEntry `yaml:"placement"`
	// Runtime overrides the subset of spec.runtime this text model can use.
	// An omitted value inherits the service default. Incompatible overrides
	// (for example sessions on an embedding-only model) are rejected when
	// the catalog is resolved, before any instance loads.
	Runtime *modelRuntime `yaml:"runtime"`
	// Isolation overrides spec.runtime.isolation for this model.
	Isolation *string `yaml:"isolation"`
	// KVType overrides spec.runtime.kvType for this text model.
	KVType *string `yaml:"kvType"`
	// Replicas runs several instances of the same model ID. Count alone
	// creates automatically placed instances; placements override the
	// model's placement per instance.
	Replicas struct {
		Count      *int             `yaml:"count"`
		Placements []placementEntry `yaml:"placements"`
	} `yaml:"replicas"`
}

// modelRuntime is the per-model subset of spec.runtime a text model may
// override. Pointer fields keep an omitted option inherited from the service
// default, which is how a chat model can use KV sessions while an
// embedding-only model in the same process leaves them off.
type modelRuntime struct {
	Sessions       *int    `yaml:"sessions" json:"sessions,omitempty"`
	SessionTTL     *string `yaml:"sessionTTL" json:"session_ttl,omitempty"`
	PrefixSlots    *int    `yaml:"prefixSlots" json:"prefix_slots,omitempty"`
	KVType         *string `yaml:"kvType" json:"kv_type,omitempty"`
	OffloadMiB     *int    `yaml:"kvOffloadMiB" json:"kv_offload_mib,omitempty"`
	OffloadDiskMiB *int    `yaml:"kvOffloadDiskMiB" json:"kv_offload_disk_mib,omitempty"`
	OffloadDir     *string `yaml:"kvOffloadDir" json:"kv_offload_dir,omitempty"`
	BatchTokens    *int    `yaml:"batchTokens" json:"batch_tokens,omitempty"`
	Batch          *bool   `yaml:"batch" json:"batch,omitempty"`
	Parallel       *int    `yaml:"parallel" json:"parallel,omitempty"`
}

// check rejects values no backend could honour. Combinations that depend on
// the model kind, such as KV sessions on an embedding checkpoint, are left to
// option resolution, which has the GGUF header. Offload fields are checked
// together by resolve, after the override is layered over the inherited host
// budget.
func (m *modelRuntime) check() error {
	if m == nil {
		return nil
	}
	if m.Sessions != nil && (*m.Sessions < 0 || *m.Sessions > 8) {
		return errors.New("sessions must be 0..8")
	}
	if m.SessionTTL != nil {
		if d, err := time.ParseDuration(*m.SessionTTL); err != nil || d < 0 {
			return errors.New("sessionTTL must be a nonnegative duration")
		}
	}
	if m.PrefixSlots != nil && (*m.PrefixSlots < 0 || *m.PrefixSlots > 8) {
		return errors.New("prefixSlots must be 0..8")
	}
	if m.Parallel != nil && (*m.Parallel < 1 || *m.Parallel > 4) {
		return errors.New("parallel must be 1..4")
	}
	if m.BatchTokens != nil && (*m.BatchTokens < 0 || *m.BatchTokens > 8192) {
		return errors.New("batchTokens must be 0..8192")
	}
	if m.KVType != nil {
		t, err := infer.ParseKVType(*m.KVType)
		if err != nil {
			return err
		}
		*m.KVType = string(t)
	}
	if m.OffloadMiB != nil && (*m.OffloadMiB < 0 || *m.OffloadMiB > 1<<20) {
		return errors.New("kvOffloadMiB must be 0..1048576")
	}
	if m.OffloadDiskMiB != nil && (*m.OffloadDiskMiB < 0 || *m.OffloadDiskMiB > 1<<24) {
		return errors.New("kvOffloadDiskMiB must be 0..16777216")
	}
	if m.OffloadDir != nil && *m.OffloadDir != "" && !filepath.IsAbs(*m.OffloadDir) {
		return errors.New("kvOffloadDir must be an absolute path")
	}
	return nil
}

// apply layers the override over inherited options. check has already
// canonicalised the KV type and rejected malformed values.
func (m *modelRuntime) apply(o *infer.CPUOptions) error {
	if m == nil {
		return nil
	}
	if err := m.check(); err != nil {
		return err
	}
	set := func(dst *int, v *int) {
		if v != nil {
			*dst = *v
		}
	}
	set(&o.Sessions, m.Sessions)
	set(&o.PrefixSlots, m.PrefixSlots)
	set(&o.OffloadMiB, m.OffloadMiB)
	set(&o.OffloadDiskMiB, m.OffloadDiskMiB)
	set(&o.BatchTokens, m.BatchTokens)
	set(&o.Parallel, m.Parallel)
	if m.SessionTTL != nil {
		d, err := time.ParseDuration(*m.SessionTTL)
		if err != nil {
			return err
		}
		o.SessionTTL = d
	}
	if m.Batch != nil {
		o.Batch = *m.Batch
	}
	if m.OffloadDir != nil {
		o.OffloadDir = *m.OffloadDir
	}
	if m.KVType != nil {
		o.KVType = infer.KVType(*m.KVType)
	}
	return nil
}

// speechEntry is the YAML shape of a whisper.cpp transcription model. Path is
// relative to the service file when not absolute. Defaults use pointers so an
// omitted field keeps the built-in default instead of taking the zero value.
type speechEntry struct {
	Path       string `yaml:"path"`
	Library    string `yaml:"library"`
	Threads    *int   `yaml:"threads"`
	Offload    *bool  `yaml:"offload"`
	Language   string `yaml:"language"`
	Translate  *bool  `yaml:"translate"`
	BeamSize   *int   `yaml:"beamSize"`
	MaxTokens  *int   `yaml:"maxTokens"`
	MaxBytes   *int64 `yaml:"maxBytes"`
	MaxSeconds *int   `yaml:"maxSeconds"`
	// Source is the optional download plan for Path; pull fetches it when the
	// file is missing.
	Source *sourceEntry `yaml:"source"`
}

func (e speechEntry) model() *infer.SpeechModel {
	m := &infer.SpeechModel{
		Path: e.Path, Library: e.Library, Language: strings.TrimSpace(e.Language),
	}
	if e.Threads != nil {
		m.Threads = *e.Threads
	}
	if e.Offload != nil {
		m.Offload = *e.Offload
	}
	if e.Translate != nil {
		m.Translate = *e.Translate
	}
	if e.BeamSize != nil {
		m.BeamSize = *e.BeamSize
	}
	if e.MaxTokens != nil {
		m.MaxTokens = *e.MaxTokens
	}
	if e.MaxBytes != nil {
		m.MaxBytes = *e.MaxBytes
	}
	if e.MaxSeconds != nil {
		m.MaxSeconds = *e.MaxSeconds
	}
	return m
}

func (e speechEntry) check() error {
	if strings.TrimSpace(e.Path) == "" {
		return errors.New("speech.path is required")
	}
	if e.Threads != nil && *e.Threads < 0 || e.BeamSize != nil && *e.BeamSize < 0 || e.MaxTokens != nil && *e.MaxTokens < 0 {
		return errors.New("speech thread, beam and max-token counts must not be negative")
	}
	if e.MaxBytes != nil && *e.MaxBytes < 0 || e.MaxSeconds != nil && *e.MaxSeconds < 0 {
		return errors.New("speech size and duration limits must not be negative")
	}
	if e.Source != nil {
		if err := e.Source.check(); err != nil {
			return fmt.Errorf("speech.source: %w", err)
		}
	}
	return nil
}

// imageEntry is the YAML shape of an image model. Components are relative to
// the service file when not absolute. Defaults use pointers so an omitted
// field keeps the built-in default instead of taking the zero value.
type imageEntry struct {
	Diffusion      string            `yaml:"diffusion"`
	TextEncoder    string            `yaml:"textEncoder"`
	Vision         string            `yaml:"vision"`
	VAE            string            `yaml:"vae"`
	Library        string            `yaml:"library"`
	Backend        string            `yaml:"backend"`
	ParamsBackend  string            `yaml:"paramsBackend"`
	MaxVRAM        string            `yaml:"maxVRAM"`
	Threads        *int              `yaml:"threads"`
	FlashAttention *bool             `yaml:"flashAttention"`
	Extra          map[string]string `yaml:"extra"`
	// Source holds one optional download plan per component. Pull writes into
	// the corresponding path; a role without a component is rejected.
	Source   imageSourceEntry `yaml:"source"`
	Defaults struct {
		Steps              *int     `yaml:"steps"`
		Width              *int     `yaml:"width"`
		Height             *int     `yaml:"height"`
		CFG                *float64 `yaml:"cfg"`
		FlowShift          *float64 `yaml:"flowShift"`
		Sampler            string   `yaml:"sampler"`
		Scheduler          string   `yaml:"scheduler"`
		MaxCount           *int     `yaml:"maxCount"`
		MaxWidth           *int     `yaml:"maxWidth"`
		MaxHeight          *int     `yaml:"maxHeight"`
		WorkingSetMiBPerMP *int     `yaml:"workingSetMiBPerMegapixel"`
	} `yaml:"defaults"`
}

func (e imageEntry) model() *infer.ImageModel {
	m := &infer.ImageModel{
		Diffusion: e.Diffusion, TextEncoder: e.TextEncoder, Vision: e.Vision, VAE: e.VAE,
		Library: e.Library, Backend: e.Backend, ParamsBackend: e.ParamsBackend,
		MaxVRAM: e.MaxVRAM, Extra: e.Extra,
	}
	if e.Threads != nil {
		m.Threads = *e.Threads
	}
	if e.FlashAttention != nil {
		m.FlashAttention = *e.FlashAttention
	}
	d := &m.Defaults
	set := func(dst *int, v *int) {
		if v != nil {
			*dst = *v
		}
	}
	set(&d.Steps, e.Defaults.Steps)
	set(&d.Width, e.Defaults.Width)
	set(&d.Height, e.Defaults.Height)
	set(&d.MaxCount, e.Defaults.MaxCount)
	set(&d.MaxWidth, e.Defaults.MaxWidth)
	set(&d.MaxHeight, e.Defaults.MaxHeight)
	set(&d.WorkingSetMiBPerMP, e.Defaults.WorkingSetMiBPerMP)
	if e.Defaults.CFG != nil {
		d.CFG = *e.Defaults.CFG
	}
	if e.Defaults.FlowShift != nil {
		d.FlowShift = *e.Defaults.FlowShift
	}
	d.Sampler, d.Scheduler = e.Defaults.Sampler, e.Defaults.Scheduler
	return m
}

// placementEntry omits devices for automatic placement. splitMode selects
// llama.cpp's layer (default), row or tensor split for multiple devices, or
// auto (placement.ChooseSplit).
type placementEntry struct {
	Devices   []string  `yaml:"devices"`
	Split     []float32 `yaml:"split"`
	SplitMode *string   `yaml:"splitMode"`
	Layers    *int      `yaml:"layers"`
	// CPUExperts keeps MoE routed experts on the host: -1 all, N blocks.
	CPUExperts *int `yaml:"cpuExperts"`
	// TensorOverrides pin tensors by name pattern to a device or CPU.
	TensorOverrides []infer.TensorOverride `yaml:"tensorOverrides"`
	// KV is the KV cache placement: device (default) or host.
	KV *string `yaml:"kv"`
}

func (p placementEntry) override() (placement, error) {
	r := placement{Layers: p.Layers}
	if p.Devices != nil {
		if len(p.Devices) == 0 {
			return r, errors.New("devices must not be empty")
		}
		seen := map[string]bool{}
		for _, name := range p.Devices {
			if name == "" || strings.TrimSpace(name) != name || strings.Contains(name, ",") || seen[name] {
				return r, fmt.Errorf("invalid or duplicate device %q", name)
			}
			seen[name] = true
		}
		devices := strings.Join(p.Devices, ",")
		r.Device = &devices
	}
	if p.Split != nil {
		if len(p.Devices) < 2 || len(p.Split) != len(p.Devices) {
			return r, errors.New("split requires one weight per device and at least two devices")
		}
		weights := make([]string, len(p.Split))
		for i, n := range p.Split {
			if !(n > 0) || math.IsInf(float64(n), 0) {
				return r, errors.New("split weights must be finite and positive")
			}
			weights[i] = strconv.FormatFloat(float64(n), 'g', -1, 32)
		}
		split := strings.Join(weights, ",")
		r.Split = &split
	}
	if p.SplitMode != nil {
		mode := *p.SplitMode
		if mode == "" || !infer.ValidSplitMode(mode) {
			return r, fmt.Errorf("splitMode must be layer, row, tensor or auto, got %q", mode)
		}
		if (mode == infer.SplitRow || mode == infer.SplitTensor) && len(p.Devices) == 1 {
			return r, fmt.Errorf("%s split requires several devices or automatic placement", mode)
		}
		r.Mode = &mode
	}
	if p.CPUExperts != nil {
		if n := *p.CPUExperts; n < -1 || n > 65535 {
			return r, fmt.Errorf("cpuExperts must be -1, 0 or 1..65535, got %d", n)
		}
		r.CPUExperts = p.CPUExperts
	}
	if p.KV != nil {
		if *p.KV != infer.KVPlacementDevice && *p.KV != infer.KVPlacementHost {
			return r, fmt.Errorf("placement.kv must be device or host, got %q", *p.KV)
		}
		r.KV = p.KV
	}
	if p.TensorOverrides != nil {
		if err := infer.ValidTensorOverrides(p.TensorOverrides); err != nil {
			return r, fmt.Errorf("tensorOverrides: %w", err)
		}
		r.TensorOverrides = p.TensorOverrides
	}
	return r, nil
}

// imageSourceEntry names the download plan of each image component. Keys
// follow the component fields; a plan without its component is a config
// error, so pull never fetches a file the deployment would not load.
type imageSourceEntry struct {
	Diffusion   *sourceEntry `yaml:"diffusion"`
	TextEncoder *sourceEntry `yaml:"textEncoder"`
	Vision      *sourceEntry `yaml:"vision"`
	VAE         *sourceEntry `yaml:"vae"`
}

func (s imageSourceEntry) check(c *imageEntry) error {
	for _, part := range []struct {
		role string
		src  *sourceEntry
		path string
	}{
		{"diffusion", s.Diffusion, c.Diffusion},
		{"textEncoder", s.TextEncoder, c.TextEncoder},
		{"vision", s.Vision, c.Vision},
		{"vae", s.VAE, c.VAE},
	} {
		if part.src == nil {
			continue
		}
		if part.path == "" {
			return fmt.Errorf("image.source.%s is set without image.%s", part.role, part.role)
		}
		if err := part.src.check(); err != nil {
			return fmt.Errorf("image.source.%s: %w", part.role, err)
		}
	}
	return nil
}

// adapterRegistration is shared by the YAML and JSON model catalogs. Paths
// resolve relative to the catalog file, digests pin the loaded content.
type adapterRegistration struct {
	Name   string       `yaml:"name" json:"name"`
	Path   string       `yaml:"path" json:"path"`
	SHA256 string       `yaml:"sha256" json:"sha256"`
	Source *sourceEntry `yaml:"source" json:"source,omitempty"`
}

// checkAdapters rejects malformed descriptors before the model is registered.
// File content and base-model metadata are validated when the instance loads,
// so a missing or broken file only disables that adapter.
func checkAdapters(list []adapterRegistration) error {
	seen := make(map[string]bool, len(list))
	for _, a := range list {
		if strings.TrimSpace(a.Path) == "" {
			return fmt.Errorf("adapter %q requires a path", a.Name)
		}
		if seen[a.Name] {
			return fmt.Errorf("duplicate adapter %q", a.Name)
		}
		seen[a.Name] = true
		if b, err := hex.DecodeString(a.SHA256); err != nil || len(b) != sha256.Size {
			return fmt.Errorf("adapter %q requires a 64-character SHA-256", a.Name)
		}
		if a.Source != nil {
			if err := a.Source.check(); err != nil {
				return fmt.Errorf("adapter %q: %w", a.Name, err)
			}
		}
	}
	return nil
}

func (e modelEntry) registration() (registration, error) {
	l, rep := e.Lifecycle, e.Replicas
	if strings.TrimSpace(e.ID) != e.ID {
		return registration{}, errors.New("expected a valid model ID")
	}
	if e.Path != "" && e.Image != nil {
		return registration{}, errors.New("set either path or image, not both")
	}
	if e.Speech != nil {
		switch {
		case e.Path != "":
			return registration{}, errors.New("set either path or speech, not both")
		case e.Image != nil:
			return registration{}, errors.New("set either image or speech, not both")
		case len(e.Adapters) > 0:
			return registration{}, errors.New("adapters are for a text model, not a speech block")
		case e.MMProj != "":
			return registration{}, errors.New("mmproj is for a text model, not a speech block")
		case e.KVType != nil:
			return registration{}, errors.New("kvType is for a text model, not a speech block")
		case e.Runtime != nil:
			return registration{}, errors.New("runtime is for a text model, not a speech block")
		case e.Source != nil:
			return registration{}, errors.New("source is for a text model; use speech.source")
		}
		if err := e.Speech.check(); err != nil {
			return registration{}, err
		}
	}
	if e.Path == "" && e.Image == nil && e.Speech == nil {
		return registration{}, errors.New("expected a path, an image block or a speech block")
	}
	if e.MMProj != "" && e.Image != nil {
		return registration{}, errors.New("mmproj is for a text model, not an image block")
	}
	if e.KVType != nil && e.Image != nil {
		return registration{}, errors.New("kvType is for a text model, not an image block")
	}
	if e.Runtime != nil && e.Image != nil {
		return registration{}, errors.New("runtime is for a text model, not an image block")
	}
	if e.KVType != nil && e.Runtime != nil && e.Runtime.KVType != nil {
		return registration{}, errors.New("set either kvType or runtime.kvType, not both")
	}
	if err := e.Runtime.check(); err != nil {
		return registration{}, fmt.Errorf("runtime: %w", err)
	}
	if e.Source != nil {
		if e.Image != nil {
			return registration{}, errors.New("source is for a text model; use image.source per component")
		}
		if err := e.Source.check(); err != nil {
			return registration{}, err
		}
	}
	if e.MMProjSource != nil {
		if e.MMProj == "" {
			return registration{}, errors.New("mmprojSource requires mmproj")
		}
		if e.Image != nil {
			return registration{}, errors.New("mmprojSource is for a text model, not an image block")
		}
		if err := e.MMProjSource.check(); err != nil {
			return registration{}, fmt.Errorf("mmprojSource: %w", err)
		}
	}
	if e.Image != nil {
		if err := e.Image.Source.check(e.Image); err != nil {
			return registration{}, err
		}
	}
	if e.KVType != nil {
		t, err := infer.ParseKVType(*e.KVType)
		if err != nil {
			return registration{}, err
		}
		*e.KVType = string(t)
	}
	if l.KeepAlive < 0 || l.Persistent && l.KeepAlive != 0 {
		return registration{}, errors.New("invalid keepAlive or conflicting persistent setting")
	}
	if len(e.Adapters) > 0 && e.Image != nil {
		return registration{}, errors.New("adapters are for a text model, not an image block")
	}
	if err := checkAdapters(e.Adapters); err != nil {
		return registration{}, err
	}
	r := registration{ID: e.ID, Path: e.Path, Adapters: e.Adapters, MMProj: e.MMProj, KVType: e.KVType, Preload: l.Preload, Persistent: l.Persistent, KeepAlive: l.KeepAlive.String(), Isolation: e.Isolation, Runtime: e.Runtime}
	if e.Image != nil {
		r.Image = e.Image.model()
	}
	if e.Speech != nil {
		r.Speech = e.Speech.model()
	}
	if e.Isolation != nil && *e.Isolation != "worker" && *e.Isolation != "inProcess" && *e.Isolation != "in-process" {
		return r, fmt.Errorf("isolation must be inProcess or worker, got %q", *e.Isolation)
	}
	var err error
	if r.placement, err = e.Placement.override(); err != nil {
		return r, err
	}
	if rep.Placements != nil && len(rep.Placements) == 0 {
		return r, errors.New("replicas.placements must not be empty")
	}
	count := max(1, len(rep.Placements))
	if rep.Count != nil {
		count = *rep.Count
		if count < 1 || count > infer.MaxReplicas || rep.Placements != nil && len(rep.Placements) != count {
			return r, fmt.Errorf("replicas.count must be 1..%d and match placements", infer.MaxReplicas)
		}
	}
	if count == 1 && rep.Placements == nil {
		return r, nil
	}
	for i := range count {
		var p placement
		if rep.Placements != nil {
			if p, err = rep.Placements[i].override(); err != nil {
				return r, fmt.Errorf("replicas.placements[%d]: %w", i, err)
			}
		}
		r.Replicas = append(r.Replicas, p)
	}
	return r, nil
}

const maxConfigBytes = 1 << 20

func readConfig(path string, fs *flag.FlagSet) ([]registration, error) {
	_, entries, err := readServiceConfig(path, fs)
	return entries, err
}

// readServiceConfig parses and validates one InferenceService file and applies
// every value to fs, keeping command-line overrides. It also returns the raw
// file so operator commands can read fields that resolve to runtime options,
// such as per-model download plans, without a second parser.
func readServiceConfig(path string, fs *flag.FlagSet) (*configFile, []registration, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer f.Close()
	// A service file is small; bound what a reload reads and decodes.
	data, err := io.ReadAll(io.LimitReader(f, maxConfigBytes+1))
	if err != nil {
		return nil, nil, err
	}
	if len(data) > maxConfigBytes {
		return nil, nil, fmt.Errorf("config exceeds %d bytes", maxConfigBytes)
	}
	dec := yaml.NewDecoder(bytes.NewReader(data))
	dec.KnownFields(true)
	var c configFile
	if err := dec.Decode(&c); err != nil {
		return nil, nil, err
	}
	if err := dec.Decode(new(any)); err != io.EOF {
		return nil, nil, errors.New("expected exactly one YAML document")
	}
	if c.APIVersion != "infer.tingly.dev/v1alpha1" || c.Kind != "InferenceService" {
		return nil, nil, errors.New("expected apiVersion infer.tingly.dev/v1alpha1 and kind InferenceService")
	}
	if strings.TrimSpace(c.Metadata.Name) == "" || len(c.Spec.Models) == 0 {
		return nil, nil, errors.New("metadata.name and spec.models are required")
	}
	entries := make([]registration, len(c.Spec.Models))
	ids := make(map[string]bool, len(c.Spec.Models))
	for i, e := range c.Spec.Models {
		if e.ID != "" {
			if ids[e.ID] {
				return nil, nil, fmt.Errorf("spec.models[%d]: duplicate model ID %q", i, e.ID)
			}
			ids[e.ID] = true
		}
		entries[i], err = e.registration()
		if err != nil {
			return nil, nil, fmt.Errorf("spec.models[%d]: %w", i, err)
		}
	}
	s, r, b := c.Spec.Server, c.Spec.Runtime, c.Spec.Resources
	if r.LlamaBinding != nil {
		return nil, nil, fmt.Errorf("spec.runtime.llamaBinding: %w", infer.ErrBindingRemoved)
	}
	if s.Port != nil && (*s.Port < 1 || *s.Port > 65535) {
		return nil, nil, errors.New("spec.server.port must be 1..65535")
	}
	if s.DrainTimeout != nil && (*s.DrainTimeout < 0 || *s.DrainTimeout > time.Hour) {
		return nil, nil, errors.New("spec.server.drainTimeout must be 0..1h")
	}
	if s.RequestRing != nil && *s.RequestRing < 0 {
		return nil, nil, errors.New("spec.server.requestRing must not be negative")
	}
	if rt := c.Spec.Routing; rt.CacheWeight != nil && *rt.CacheWeight < 0 || rt.PinWeight != nil && *rt.PinWeight < 0 {
		return nil, nil, errors.New("spec.routing weights must not be negative")
	}
	if r.Library != nil {
		lib := *r.Library
		if lib == "" {
			return nil, nil, errors.New("empty runtime.library")
		}
		if lib != "auto" && lib != "none" && !filepath.IsAbs(lib) {
			*r.Library = filepath.Join(filepath.Dir(path), lib)
		}
	}
	if r.DigestCacheFile != nil {
		file := strings.TrimSpace(*r.DigestCacheFile)
		if file != "" && !filepath.IsAbs(file) {
			file = filepath.Join(filepath.Dir(path), file)
		}
		*r.DigestCacheFile = file
	}
	// The same flag parsers and validation run for both configuration sources.
	explicit := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { explicit[f.Name] = true })
	values := map[string]string{}
	setDefault(values, "port", s.Port)
	setDefault(values, "timeout", s.Timeout)
	setDefault(values, "drain-timeout", s.DrainTimeout)
	setDefault(values, "observe", s.Observe)
	setDefault(values, "request-ring", s.RequestRing)
	setDefault(values, "lib", r.Library)
	setDefault(values, "digest-cache-file", r.DigestCacheFile)
	setDefault(values, "pinned-only", r.PinnedOnly)
	setDefault(values, "context", r.Context)
	setDefault(values, "default-max-tokens", r.DefaultMaxTokens)
	setDefault(values, "context-overflow", r.ContextOverflow)
	setDefault(values, "parallel", r.Parallel)
	setDefault(values, "queue", r.Queue)
	setDefault(values, "queue-timeout", r.QueueTimeout)
	setDefault(values, "batch", r.Batch)
	setDefault(values, "batch-tokens", r.BatchTokens)
	setDefault(values, "sessions", r.Sessions)
	setDefault(values, "session-ttl", r.SessionTTL)
	setDefault(values, "offload-layers", r.OffloadLayers)
	setDefault(values, "vdevice", r.VDevice)
	setDefault(values, "kv-type", r.KVType)
	setDefault(values, "isolation", r.Isolation)
	setDefault(values, "worker-hang-timeout", r.WorkerHangTimeout)
	setDefault(values, "max-loaded", b.MaxLoaded)
	setDefault(values, "reload-wait", c.Spec.Reload.Wait)
	setDefault(values, "reload-in-place", c.Spec.Reload.InPlace)
	setDefault(values, "route-cache-weight", c.Spec.Routing.CacheWeight)
	setDefault(values, "route-pin-weight", c.Spec.Routing.PinWeight)
	setDefault(values, "device-mib", b.DeviceMiB)
	setDefault(values, "device-context-mib", b.DeviceContextMiB)
	if len(b.DeviceLimits) > 0 {
		values["device-limits"] = formatDeviceLimits(b.DeviceLimits)
	}
	if mp := r.MemoryPressure; mp != nil {
		if mp.Mode != "" {
			values["memory-pressure"] = mp.Mode
		}
		if mp.LowPercent != nil {
			values["memory-pressure-low"] = strconv.FormatFloat(*mp.LowPercent, 'g', -1, 64)
		}
		if mp.HighPercent != nil {
			values["memory-pressure-high"] = strconv.FormatFloat(*mp.HighPercent, 'g', -1, 64)
		}
		if mp.CriticalPercent != nil {
			values["memory-pressure-critical"] = strconv.FormatFloat(*mp.CriticalPercent, 'g', -1, 64)
		}
		if mp.Interval != nil {
			values["memory-pressure-interval"] = mp.Interval.String()
		}
		if mp.Cooldown != nil {
			values["memory-pressure-cooldown"] = mp.Cooldown.String()
		}
	}
	for key, value := range values {
		if !explicit[key] {
			if err := fs.Set(key, value); err != nil {
				return nil, nil, err
			}
		}
	}
	if err := validateMemoryPressureFlags(fs); err != nil {
		return nil, nil, fmt.Errorf("spec.runtime.memoryPressure: %w", err)
	}
	return &c, entries, nil
}

// validateMemoryPressureFlags validates the combined memory pressure values
// after a service file and the command line have been applied.
func validateMemoryPressureFlags(fs *flag.FlagSet) error {
	mode := fs.Lookup("memory-pressure")
	if mode == nil {
		return nil
	}
	p := infer.DefaultMemoryPressurePolicy()
	switch strings.ToLower(strings.TrimSpace(mode.Value.String())) {
	case "off", "false", "disabled":
		p.Enabled = false
	case "", "on", "auto", "true", "enabled":
		p.Enabled = true
	default:
		return fmt.Errorf("memory-pressure must be on or off, got %q", mode.Value.String())
	}
	getFloat := func(name string, dst *float64) error {
		f := fs.Lookup(name)
		if f == nil {
			return nil
		}
		v, err := strconv.ParseFloat(f.Value.String(), 64)
		if err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		*dst = v
		return nil
	}
	for _, field := range []struct {
		name string
		dst  *float64
	}{{"memory-pressure-low", &p.LowPercent}, {"memory-pressure-high", &p.HighPercent}, {"memory-pressure-critical", &p.CriticalPercent}} {
		if err := getFloat(field.name, field.dst); err != nil {
			return err
		}
	}
	for _, field := range []struct {
		name string
		dst  *time.Duration
	}{{"memory-pressure-interval", &p.Interval}, {"memory-pressure-cooldown", &p.Cooldown}} {
		f := fs.Lookup(field.name)
		if f == nil {
			continue
		}
		d, err := time.ParseDuration(f.Value.String())
		if err != nil {
			return fmt.Errorf("%s: %w", field.name, err)
		}
		*field.dst = d
	}
	return p.Validate()
}

func setDefault[T any](values map[string]string, key string, v *T) {
	if v != nil {
		values[key] = fmt.Sprint(*v)
	}
}
