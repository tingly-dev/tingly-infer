// Package artifact defines the shared, self-describing metadata used by every
// evaluation and benchmark artifact in this repository.
//
// Every artifact JSON carries a top-level "schema" naming its kind and format
// version ("tingly-infer/<kind>-v1") and a "fingerprint" object built from
// Fingerprint: UTC timestamp, model identity, engine identity and
// configuration, and machine (hardware + OS) provenance. Producers embed
// Fingerprint (and, where applicable, the detailed Model block) so a saved
// result explains which model, engine build, configuration and machine
// produced it without asking the author for context.
//
// The fingerprint keys reuse the original eval-perf-v1 and eval-baseline-v1
// shape (model_sha256, quant, engine, engine_version, runtime_version, config,
// hardware, os, date) and only add optional fields, so older artifacts remain
// readable by all shared readers.
package artifact

import (
	"encoding/json"
	"fmt"
	"runtime"
	"sort"
	"strings"
	"time"
)

// Artifact schema identifiers. The suffix is the format version of that
// artifact kind; the shared "fingerprint" object inside each one is described
// by Fingerprint.
const (
	EvalPerfSchema       = "tingly-infer/eval-perf-v1"
	EvalBaselineSchema   = "tingly-infer/eval-baseline-v1"
	EvalReportSchema     = "tingly-infer/eval-report-v1"
	EvalComparisonSchema = "tingly-infer/eval-comparison-v1"
	BenchMLXSchema       = "tingly-infer/bench-mlx-v1"
	BenchBackendsSchema  = "tingly-infer/backends-v1"
	BenchSuiteSchema     = "tingly-infer/suite-v1"
	BenchCapitalsSchema  = "tingly-infer/capitals-v1"
	TokenizerBenchSchema = "tingly-infer/tokenizer-bench-v1"
	ASRBenchSchema       = "tingly-infer/asr-bench-v1"
)

// Kind returns the artifact kind encoded in a schema string, for example
// "bench-mlx" for "tingly-infer/bench-mlx-v1".
func Kind(schema string) string {
	s := strings.TrimPrefix(schema, "tingly-infer/")
	if i := strings.LastIndex(s, "-v"); i > 0 {
		if isDigits(s[i+2:]) {
			return s[:i]
		}
	}
	return s
}

func isDigits(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if r < '0' || r > '9' {
			return false
		}
	}
	return true
}

// Hardware is the machine block of a fingerprint. Load average is sampled
// around a run when the producer supports it; it is provenance, not a
// comparability key.
type Hardware struct {
	CPUModel     string    `json:"cpu_model"`
	Cores        int       `json:"cores"`
	RAMBytes     uint64    `json:"ram_bytes"`
	GPU          string    `json:"gpu"`
	LoadAvgStart []float64 `json:"loadavg_start,omitempty"`
	LoadAvgEnd   []float64 `json:"loadavg_end,omitempty"`
	SharedHost   bool      `json:"shared_host,omitempty"`
}

// Model is the detailed, human-readable model description stored in the
// top-level "model" section of artifacts that carry one. The identity keys
// mirrored in Fingerprint are model_sha256, quant, and the model_* fields.
type Model struct {
	Name            string  `json:"name"`
	ID              string  `json:"id"`
	Architecture    string  `json:"architecture"`
	SHA256          string  `json:"sha256"`
	Quantization    string  `json:"quantization"`
	FileBytes       int64   `json:"file_bytes"`
	FileMiB         float64 `json:"file_mib"`
	Repo            string  `json:"repo,omitempty"`
	Revision        string  `json:"revision,omitempty"`
	Family          string  `json:"family,omitempty"`
	ProjectorSHA256 string  `json:"projector_sha256,omitempty"`
	AdapterSHA256   string  `json:"adapter_sha256,omitempty"`
	File            string  `json:"file,omitempty"`
}

// Fingerprint is the unified provenance block embedded in every eval and
// benchmark artifact. The top-level keys model_sha256, quant, engine,
// engine_version, runtime_version, config, hardware, os and date are the
// original eval-perf-v1/eval-baseline-v1 fields; the remaining fields are
// optional self-describing additions that older files simply omit.
type Fingerprint struct {
	// Model identity.
	ModelName       string `json:"model_name,omitempty"`
	ModelRevision   string `json:"model_revision,omitempty"`
	ModelFamily     string `json:"model_family,omitempty"`
	ModelFile       string `json:"model_file,omitempty"`
	ModelSHA256     string `json:"model_sha256,omitempty"`
	ProjectorSHA256 string `json:"projector_sha256,omitempty"`
	AdapterSHA256   string `json:"adapter_sha256,omitempty"`
	Quant           string `json:"quant,omitempty"`

	// Engine identity and run configuration.
	Engine         string         `json:"engine"`
	EngineVersion  string         `json:"engine_version"`
	GoVersion      string         `json:"go_version,omitempty"`
	ModuleVersion  string         `json:"module_version,omitempty"`
	RuntimeVersion string         `json:"runtime_version"`
	Config         map[string]any `json:"config"`

	// Machine provenance.
	Hardware  Hardware `json:"hardware"`
	OS        string   `json:"os"`
	OSVersion string   `json:"os_version,omitempty"`
	Arch      string   `json:"arch,omitempty"`

	// Date is the run timestamp in UTC, RFC3339.
	Date string `json:"date"`
}

// IsZero reports whether no fingerprint information was recorded.
func (f Fingerprint) IsZero() bool {
	return f.ModelName == "" && f.ModelRevision == "" && f.ModelFamily == "" && f.ModelFile == "" &&
		f.ModelSHA256 == "" && f.ProjectorSHA256 == "" && f.AdapterSHA256 == "" && f.Quant == "" &&
		f.Engine == "" && f.EngineVersion == "" && f.GoVersion == "" && f.ModuleVersion == "" &&
		f.RuntimeVersion == "" && len(f.Config) == 0 && f.Hardware.isZero() && f.OS == "" && f.OSVersion == "" && f.Arch == "" && f.Date == ""
}

func (h Hardware) isZero() bool {
	return h.CPUModel == "" && h.Cores == 0 && h.RAMBytes == 0 && h.GPU == "" &&
		len(h.LoadAvgStart) == 0 && len(h.LoadAvgEnd) == 0 && !h.SharedHost
}

// Validate checks the fields every artifact fingerprint must carry. Optional
// self-describing fields (os_version, go_version, model_revision, ...) are
// never required so legacy artifacts stay readable.
func (f Fingerprint) Validate() error {
	var missing []string
	if f.ModelSHA256 != "" && len(f.ModelSHA256) != 64 {
		return fmt.Errorf("fingerprint model_sha256 must be 64 hex characters, got %d", len(f.ModelSHA256))
	}
	if f.ModelSHA256 == "" && f.ModelName == "" && f.ModelRevision == "" {
		missing = append(missing, "model_sha256")
	}
	if f.Quant == "" {
		missing = append(missing, "quant")
	}
	if f.Engine == "" {
		missing = append(missing, "engine")
	}
	if f.RuntimeVersion == "" {
		missing = append(missing, "runtime_version")
	}
	if f.Config == nil {
		missing = append(missing, "config")
	}
	if f.Hardware.CPUModel == "" && f.Hardware.Cores == 0 {
		missing = append(missing, "hardware")
	}
	if f.OS == "" {
		missing = append(missing, "os")
	}
	if f.Date == "" {
		missing = append(missing, "date")
	}
	if len(missing) > 0 {
		return fmt.Errorf("fingerprint is missing %s", strings.Join(missing, ", "))
	}
	return nil
}

// Mismatches lists fingerprint differences that make two runs less comparable.
// Date, load average and the shared-host note are provenance and are ignored.
// Optional self-describing fields added after v1 only mismatch when both
// sides recorded a value, so older artifacts still compare cleanly.
func (f Fingerprint) Mismatches(o Fingerprint) []string {
	var out []string
	cmp := func(name, a, b string) {
		if a != b {
			out = append(out, fmt.Sprintf("%s: %q != %q", name, a, b))
		}
	}
	optional := func(name, a, b string) {
		if a != "" && b != "" && a != b {
			out = append(out, fmt.Sprintf("%s: %q != %q", name, a, b))
		}
	}
	cmp("model_sha256", f.ModelSHA256, o.ModelSHA256)
	optional("model_revision", f.ModelRevision, o.ModelRevision)
	optional("model_family", f.ModelFamily, o.ModelFamily)
	cmp("quant", f.Quant, o.Quant)
	cmp("engine", f.Engine, o.Engine)
	cmp("engine_version", f.EngineVersion, o.EngineVersion)
	cmp("runtime_version", f.RuntimeVersion, o.RuntimeVersion)
	cmp("os", f.OS, o.OS)
	optional("os_version", f.OSVersion, o.OSVersion)
	optional("arch", f.Arch, o.Arch)
	if f.ProjectorSHA256 != o.ProjectorSHA256 {
		out = append(out, fmt.Sprintf("projector_sha256: %q != %q", f.ProjectorSHA256, o.ProjectorSHA256))
	}
	if f.AdapterSHA256 != o.AdapterSHA256 {
		out = append(out, fmt.Sprintf("adapter_sha256: %q != %q", f.AdapterSHA256, o.AdapterSHA256))
	}
	if f.Hardware.CPUModel != o.Hardware.CPUModel {
		out = append(out, fmt.Sprintf("hardware.cpu_model: %q != %q", f.Hardware.CPUModel, o.Hardware.CPUModel))
	}
	if f.Hardware.Cores != o.Hardware.Cores {
		out = append(out, fmt.Sprintf("hardware.cores: %d != %d", f.Hardware.Cores, o.Hardware.Cores))
	}
	// Zero RAM is treated as unknown (for example older macOS reports
	// recorded ram_bytes: 0 before the probes were fixed) so it does not
	// produce a spurious mismatch against newly measured values.
	if f.Hardware.RAMBytes != 0 && o.Hardware.RAMBytes != 0 && f.Hardware.RAMBytes != o.Hardware.RAMBytes {
		out = append(out, fmt.Sprintf("hardware.ram_bytes: %d != %d", f.Hardware.RAMBytes, o.Hardware.RAMBytes))
	}
	if f.Hardware.GPU != o.Hardware.GPU {
		out = append(out, fmt.Sprintf("hardware.gpu: %q != %q", f.Hardware.GPU, o.Hardware.GPU))
	}
	out = append(out, configMismatches(f.Config, o.Config)...)
	return out
}

func configMismatches(a, b map[string]any) []string {
	keys := map[string]bool{}
	for k := range a {
		keys[k] = true
	}
	for k := range b {
		keys[k] = true
	}
	names := make([]string, 0, len(keys))
	for k := range keys {
		names = append(names, k)
	}
	sort.Strings(names)
	var out []string
	for _, k := range names {
		av, aok := a[k]
		bv, bok := b[k]
		if aok == bok && CanonicalJSON(av) == CanonicalJSON(bv) {
			continue
		}
		if !aok {
			out = append(out, fmt.Sprintf("config.%s: <absent> != %s", k, CanonicalJSON(bv)))
		} else if !bok {
			out = append(out, fmt.Sprintf("config.%s: %s != <absent>", k, CanonicalJSON(av)))
		} else {
			out = append(out, fmt.Sprintf("config.%s: %s != %s", k, CanonicalJSON(av), CanonicalJSON(bv)))
		}
	}
	return out
}

// CanonicalJSON renders v as compact JSON for stable comparisons and
// diagnostics, falling back to fmt.Sprint on marshal errors.
func CanonicalJSON(v any) string {
	data, err := json.Marshal(v)
	if err != nil {
		return fmt.Sprint(v)
	}
	return string(data)
}

// BuildInput describes the provenance of one run. Producers fill what they
// know; Build probes the machine, fills defaults, and produces a Fingerprint.
type BuildInput struct {
	Model          Model
	Engine         string
	EngineVersion  string
	ModuleVersion  string
	RuntimeVersion string
	GoVersion      string
	Config         map[string]any
	// GPU is the device used by the engine ("none" when CPU only, or a device
	// name such as "Apple M2 Max" / "cuda:0"). Empty normalizes to "none".
	GPU          string
	SharedHost   bool
	Date         time.Time
	LoadAvgStart []float64
	LoadAvgEnd   []float64
	// Host overrides the live machine probe. Tests use it for deterministic
	// output; nil probes the current host.
	Host *Host
}

// Build assembles a fingerprint for one run with the shared defaults and
// current host probes.
func Build(in BuildInput) Fingerprint {
	host := in.Host
	if host == nil {
		h := DetectHost()
		host = &h
	}
	date := in.Date
	if date.IsZero() {
		date = time.Now()
	}
	goVersion := in.GoVersion
	if goVersion == "" {
		goVersion = runtime.Version()
	}
	runtimeVersion := in.RuntimeVersion
	if runtimeVersion == "" {
		runtimeVersion = goVersion
	}
	cfg := make(map[string]any, len(in.Config))
	for k, v := range in.Config {
		cfg[k] = v
	}
	modelName := firstNonEmpty(in.Model.Name, in.Model.Repo, in.Model.ID)
	family := firstNonEmpty(in.Model.Family, in.Model.Architecture)
	gpu := strings.TrimSpace(in.GPU)
	if gpu == "" {
		gpu = "none"
	}
	osName := host.OS
	if host.Arch != "" {
		if osName == "" {
			osName = host.Arch
		} else {
			osName += "/" + host.Arch
		}
	}
	start := copyFloats(in.LoadAvgStart)
	end := copyFloats(in.LoadAvgEnd)
	if start == nil {
		start = copyFloats(host.LoadAvg)
	}
	if end == nil {
		end = copyFloats(start)
	}
	return Fingerprint{
		ModelName:       modelName,
		ModelRevision:   in.Model.Revision,
		ModelFamily:     family,
		ModelFile:       in.Model.File,
		ModelSHA256:     in.Model.SHA256,
		ProjectorSHA256: in.Model.ProjectorSHA256,
		AdapterSHA256:   in.Model.AdapterSHA256,
		Quant:           in.Model.Quantization,
		Engine:          in.Engine,
		EngineVersion:   in.EngineVersion,
		GoVersion:       goVersion,
		ModuleVersion:   in.ModuleVersion,
		RuntimeVersion:  runtimeVersion,
		Config:          cfg,
		Hardware: Hardware{
			CPUModel:     host.CPUModel,
			Cores:        host.Cores,
			RAMBytes:     host.RAMBytes,
			GPU:          gpu,
			LoadAvgStart: start,
			LoadAvgEnd:   end,
			SharedHost:   in.SharedHost,
		},
		OS:        osName,
		OSVersion: host.OSVersion,
		Arch:      host.Arch,
		Date:      date.UTC().Format(time.RFC3339),
	}
}

func firstNonEmpty(values ...string) string {
	for _, v := range values {
		if strings.TrimSpace(v) != "" {
			return v
		}
	}
	return ""
}

func copyFloats(in []float64) []float64 {
	if in == nil {
		return nil
	}
	out := make([]float64, len(in))
	copy(out, in)
	return out
}

// SafeName cleans s into a short lowercase filename component. Model names,
// hardware labels, engine names and engine versions all use this rule.
func SafeName(s string) string {
	var b strings.Builder
	for _, r := range strings.ToLower(strings.TrimSpace(s)) {
		switch {
		case r >= 'a' && r <= 'z', r >= '0' && r <= '9', r == '.', r == '-', r == '_':
			b.WriteRune(r)
		default:
			b.WriteByte('-')
		}
	}
	return strings.Trim(b.String(), "-.")
}

// FileModelName shortens a model identifier for filenames: an HF repo id
// ("org/name") becomes its final path component, and a local path its base
// name.
func FileModelName(name string) string {
	s := strings.TrimSpace(strings.ReplaceAll(name, "\\", "/"))
	s = strings.TrimRight(s, "/")
	if i := strings.LastIndex(s, "/"); i >= 0 && i+1 < len(s) {
		s = s[i+1:]
	}
	return s
}

// HardwareSlug builds the filename-safe hardware-engine-version-threads label
// used by eval/perf report filenames.
func HardwareSlug(cpu, engine, engineVersion string, threads int) string {
	base := cpu
	if i := strings.Index(base, "@"); i >= 0 {
		base = base[:i]
	}
	base = strings.ToLower(base)
	for _, word := range []string{"(r)", "(tm)", "(c)"} {
		base = strings.ReplaceAll(base, word, " ")
	}
	fields := strings.FieldsFunc(base, func(r rune) bool {
		return !(r >= 'a' && r <= 'z' || r >= '0' && r <= '9')
	})
	var keep []string
	for _, f := range fields {
		switch f {
		case "intel", "amd", "cpu", "processor", "mobile":
			continue
		}
		keep = append(keep, f)
	}
	if len(keep) == 0 {
		keep = []string{"unknown"}
	}
	eng := strings.TrimSpace(engine)
	switch eng {
	case "", "cpu", "goinfer-cpu":
		eng = "goinfer-cpu"
	case "llama":
		eng = "llama"
	default:
		eng = SafeName(eng)
		if eng == "" {
			eng = "unknown"
		}
	}
	ver := SafeName(engineVersion)
	if ver == "" {
		ver = "unknown"
	}
	return fmt.Sprintf("%s-%s-%s-%dt", strings.Join(keep, "-"), eng, ver, threads)
}

// PerfOutputPath returns the shared performance-report location
// eval/perf/<model>.<hardware>-<engine>-<version>-<threads>t.json for the
// given model name and fingerprint.
func PerfOutputPath(modelName string, fp Fingerprint, threads int) string {
	name := SafeName(FileModelName(modelName))
	if name == "" {
		name = "model"
	}
	slug := HardwareSlug(fp.Hardware.CPUModel, fp.Engine, fp.EngineVersion, threads)
	return "eval/perf/" + name + "." + slug + ".json"
}
