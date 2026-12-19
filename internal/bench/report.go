package bench

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"os"
	"slices"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/internal/artifact"
)

type series struct {
	first                        record
	seen                         map[int]bool
	ttft, total, decode, prefill []float64
}

type dataset map[string]*series

func (r record) key() string { return r.Label + "/" + r.Case + "/" + r.Phase }

// Keep revision out of the comparison key so builds can be compared.
func (r record) sameEnvironment(o record) bool {
	return r.Schema == o.Schema && r.Host == o.Host && r.OS == o.OS && r.Arch == o.Arch && r.Go == o.Go && r.Threads == o.Threads
}

func (r record) comparable(o record) bool {
	a, b := r.Status, o.Status
	// Records written before the KV type was reported predate quantization,
	// so a llama record without Status.KV is implicitly f16. Without this an
	// old baseline would look incompatible with an unchanged configuration.
	kv := func(s infer.Status) infer.KVType {
		if s.KV == nil {
			if s.Backend == "llama" {
				return infer.KVTypeF16
			}
			return ""
		}
		return infer.KVType(s.KV.Type)
	}
	return r.sameEnvironment(o) && r.sameHardware(o) && r.Model.TemplateSHA == o.Model.TemplateSHA && r.Model.Renderer == o.Model.Renderer && r.Model.SHA256 == o.Model.SHA256 && r.CaseSHA == o.CaseSHA &&
		r.MaxTokens == o.MaxTokens && r.Rounds == o.Rounds && (r.Metal == nil) == (o.Metal == nil) &&
		a.Backend == b.Backend && a.Quant == b.Quant && kv(a) == kv(b) && a.GPUSplit == b.GPUSplit && a.GPUDevice == b.GPUDevice && a.GPULayers == b.GPULayers &&
		a.Context == b.Context && a.Parallel == b.Parallel && a.Resident == b.Resident && a.SessionLimit == b.SessionLimit &&
		a.Capabilities.DynamicBatch == b.Capabilities.DynamicBatch && a.Capabilities.CPUBatch == b.Capabilities.CPUBatch
}

func (r record) sameOutput(o record) bool {
	return r.TextSHA == o.TextSHA && r.Finish == o.Finish && r.Sample.Output == o.Sample.Output && r.Sample.Prompt == o.Sample.Prompt
}

// sameHardware compares the host fields recorded in the unified fingerprint
// when both rows carry one. Unknown/zero values (older rows and legacy files)
// are tolerated so comparisons still work across mixed generations.
func (r record) sameHardware(o record) bool {
	if r.Fingerprint == nil || o.Fingerprint == nil {
		return true
	}
	a, b := r.Fingerprint.Hardware, o.Fingerprint.Hardware
	if a.CPUModel != "" && b.CPUModel != "" && a.CPUModel != b.CPUModel {
		return false
	}
	if a.Cores != 0 && b.Cores != 0 && a.Cores != b.Cores {
		return false
	}
	if a.RAMBytes != 0 && b.RAMBytes != 0 && a.RAMBytes != b.RAMBytes {
		return false
	}
	if a.GPU != "" && b.GPU != "" && a.GPU != b.GPU {
		return false
	}
	if r.Fingerprint.OSVersion != "" && o.Fingerprint.OSVersion != "" && r.Fingerprint.OSVersion != o.Fingerprint.OSVersion {
		return false
	}
	return true
}

// sameFingerprint reports whether two rows in the same group carry compatible
// fingerprint metadata. Rows without a fingerprint (older JSONL) are accepted.
func sameFingerprint(a, b *artifact.Fingerprint) bool {
	if a == nil || b == nil {
		return true
	}
	return len(a.Mismatches(*b)) == 0
}

func (r record) validate() error {
	s := r.Sample
	if (r.Schema != artifact.BenchSuiteSchema && r.Schema != artifact.BenchCapitalsSchema) || !label.MatchString(r.Label) || !label.MatchString(r.Case) || !digest.MatchString(r.CaseSHA) || !digest.MatchString(r.Model.SHA256) || !digest.MatchString(r.TextSHA) || r.OS == "" || r.Arch == "" || r.Go == "" || r.Threads <= 0 || r.Status.Backend == "" || r.Status.Context <= 0 {
		return errors.New("missing or unsupported benchmark metadata")
	}
	if r.Fingerprint != nil {
		if err := r.Fingerprint.Validate(); err != nil {
			return fmt.Errorf("invalid fingerprint: %w", err)
		}
	}
	if r.Rounds < 1 || r.Rounds > 10000 || r.Iteration < 1 || r.Iteration > r.Rounds || r.Workloads < 1 {
		return errors.New("invalid iteration or workload count")
	}
	if s.Outcome != "ok" || s.Model != r.Model.ID || s.Backend != r.Status.Backend || r.Finish == "" || s.Output <= 0 || s.Output > r.MaxTokens || s.Prompt <= 0 || s.TTFT <= 0 || s.Total < s.TTFT || s.DecodeRate < 0 || s.Prefill < 0 || (s.Output > 1 && s.DecodeRate == 0) || (r.Status.Backend == "llama" && s.Prefill <= 0) {
		return errors.New("invalid timings or failed generation")
	}
	switch r.Phase {
	case "cold", "warm":
		if s.Cached < 0 || s.Cached >= s.Prompt || s.Written != s.Prompt-s.Cached || (r.Phase == "warm") != (s.Cached > 0) {
			return errors.New("invalid cache accounting")
		}
	case "uncached":
		if s.Cached != 0 || s.Written != 0 {
			return errors.New("unexpected cache use")
		}
	default:
		return errors.New("invalid cache phase")
	}
	return nil
}

func readRows(in io.Reader) (dataset, error) {
	groups := dataset{}
	scan := bufio.NewScanner(in)
	scan.Buffer(nil, 1<<20)
	var first record
	n := 0
	for scan.Scan() {
		n++
		var r record
		if err := json.Unmarshal(scan.Bytes(), &r); err != nil {
			return nil, fmt.Errorf("row %d: %w", n, err)
		}
		if err := r.validate(); err != nil {
			return nil, fmt.Errorf("row %d: %w", n, err)
		}
		if n == 1 {
			first = r
		}
		if !r.sameEnvironment(first) || r.Revision != first.Revision || r.Modified != first.Modified || r.Rounds != first.Rounds || r.Workloads != first.Workloads {
			return nil, fmt.Errorf("row %d: inconsistent run metadata", n)
		}
		k := r.key()
		g := groups[k]
		if g == nil {
			g = &series{first: r, seen: map[int]bool{}}
			groups[k] = g
		}
		if g.seen[r.Iteration] || !g.first.comparable(r) || !g.first.sameOutput(r) || g.first.Sample.Cached != r.Sample.Cached || !sameFingerprint(g.first.Fingerprint, r.Fingerprint) {
			return nil, fmt.Errorf("%s: duplicate or inconsistent sample at round %d", k, r.Iteration)
		}
		g.seen[r.Iteration] = true
		s := r.Sample
		g.ttft = append(g.ttft, s.TTFT)
		g.total = append(g.total, s.Total)
		if s.DecodeRate > 0 {
			g.decode = append(g.decode, s.DecodeRate)
		}
		if s.Prefill > 0 {
			g.prefill = append(g.prefill, s.Prefill)
		}
	}
	if err := scan.Err(); err != nil {
		return nil, err
	}
	if n == 0 {
		return nil, errors.New("empty benchmark")
	}
	workloads := map[string]bool{}
	for k, g := range groups {
		r := g.first
		if len(g.seen) != r.Rounds {
			return nil, fmt.Errorf("%s: incomplete rounds", k)
		}
		prefix := r.Label + "/" + r.Case + "/"
		workloads[prefix] = true
		if r.Phase != "uncached" {
			other := "warm"
			if r.Phase == "warm" {
				other = "cold"
			}
			peer := groups[prefix+other]
			if peer == nil || groups[prefix+"uncached"] != nil || !r.comparable(peer.first) || !r.sameOutput(peer.first) {
				return nil, fmt.Errorf("%s: incomplete or inconsistent cache pair", k)
			}
		}
	}
	if len(workloads) != first.Workloads {
		return nil, fmt.Errorf("expected %d workloads, got %d", first.Workloads, len(workloads))
	}
	return groups, nil
}

func readFile(path string) (dataset, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return readRows(f)
}

// nearest-rank, with no interpolation between actual measurements.
func percentile(values []float64, p int) float64 {
	slices.Sort(values)
	return values[(len(values)*p+99)/100-1]
}

func (g *series) metrics() map[string]float64 {
	m := map[string]float64{"ttft_p50_ms": percentile(g.ttft, 50), "ttft_p95_ms": percentile(g.ttft, 95), "total_p50_ms": percentile(g.total, 50), "total_p95_ms": percentile(g.total, 95)}
	if len(g.decode) > 0 {
		m["decode_p50_tps"] = percentile(g.decode, 50)
	}
	if len(g.prefill) > 0 {
		m["prefill_p50_ms"] = percentile(g.prefill, 50)
	}
	return m
}

type summary struct {
	Modified         bool                  `json:"modified"`
	BaselineModified bool                  `json:"baseline_modified,omitempty"`
	Revision         string                `json:"revision,omitempty"`
	BaselineRevision string                `json:"baseline_revision,omitempty"`
	Host             string                `json:"host"`
	ModelSHA         string                `json:"model_sha256"`
	ModelName        string                `json:"model_name,omitempty"`
	ModelRevision    string                `json:"model_revision,omitempty"`
	Engine           string                `json:"engine,omitempty"`
	EngineVersion    string                `json:"engine_version,omitempty"`
	RuntimeVersion   string                `json:"runtime_version,omitempty"`
	Quant            string                `json:"quant,omitempty"`
	OSVersion        string                `json:"os_version,omitempty"`
	CPUModel         string                `json:"cpu_model,omitempty"`
	RAMBytes         uint64                `json:"ram_bytes,omitempty"`
	GPU              string                `json:"gpu,omitempty"`
	OpenMS           float64               `json:"open_ms"`
	Group            string                `json:"group"`
	Rounds           int                   `json:"rounds"`
	Prompt           int                   `json:"prompt_tokens"`
	Cached           int                   `json:"cached_tokens"`
	Output           int                   `json:"output_tokens"`
	Metrics          map[string]float64    `json:"metrics"`
	Change           map[string]float64    `json:"change_percent,omitempty"`
	Failures         []string              `json:"failures,omitempty"`
	Fingerprint      *artifact.Fingerprint `json:"fingerprint,omitempty"`
}

func compare(out io.Writer, current, base dataset, tolerance float64) error {
	if tolerance < 0 || tolerance > 100 || math.IsNaN(tolerance) {
		return errors.New("tolerance must be 0..100 percent")
	}
	keys := slices.Sorted(maps.Keys(current))
	if base != nil && !slices.Equal(keys, slices.Sorted(maps.Keys(base))) {
		return errors.New("baseline and current workload groups differ")
	}
	var results []summary
	failed := false
	for _, k := range keys {
		g := current[k]
		r := g.first
		s := summary{Modified: r.Modified, Revision: r.Revision, Host: r.Host, ModelSHA: r.Model.SHA256, OpenMS: r.LoadMS, Group: k, Rounds: r.Rounds, Prompt: r.Sample.Prompt, Cached: r.Sample.Cached, Output: r.Sample.Output, Metrics: g.metrics(), Fingerprint: r.Fingerprint}
		if fp := r.Fingerprint; fp != nil {
			s.ModelName = fp.ModelName
			s.ModelRevision = fp.ModelRevision
			s.Engine = fp.Engine
			s.EngineVersion = fp.EngineVersion
			s.RuntimeVersion = fp.RuntimeVersion
			s.Quant = fp.Quant
			s.OSVersion = fp.OSVersion
			s.CPUModel = fp.Hardware.CPUModel
			s.RAMBytes = fp.Hardware.RAMBytes
			s.GPU = fp.Hardware.GPU
		}
		if b := base[k]; b != nil {
			s.BaselineRevision = b.first.Revision
			s.BaselineModified = b.first.Modified
			if !b.first.comparable(r) {
				return fmt.Errorf("%s: incompatible environment, model, case, options or round count", k)
			}
			if !r.sameOutput(b.first) {
				s.Failures = append(s.Failures, "output_changed")
			}
			if r.Sample.Cached != b.first.Sample.Cached {
				s.Failures = append(s.Failures, "cache_changed")
			}
			s.Change = map[string]float64{}
			previous := b.metrics()
			for _, name := range slices.Sorted(maps.Keys(previous)) {
				old := previous[name]
				v, ok := s.Metrics[name]
				if !ok {
					s.Failures = append(s.Failures, name+"_missing")
					continue
				}
				s.Change[name] = (v - old) / old * 100
				slower := v > old*(1+tolerance/100)
				if name == "decode_p50_tps" {
					slower = v < old*(1-tolerance/100)
				}
				if slower {
					s.Failures = append(s.Failures, name)
				}
			}
		}
		failed = failed || len(s.Failures) > 0
		results = append(results, s)
	}
	enc := json.NewEncoder(out)
	enc.SetIndent("", "  ")
	if err := enc.Encode(results); err != nil {
		return err
	}
	if failed {
		return errors.New("benchmark regression detected")
	}
	return nil
}

func Report(out io.Writer, input, baseline string, tolerance float64) error {
	current, err := readFile(input)
	if err != nil {
		return fmt.Errorf("current: %w", err)
	}
	var base dataset
	if baseline != "" {
		base, err = readFile(baseline)
		if err != nil {
			return fmt.Errorf("baseline: %w", err)
		}
	}
	return compare(out, current, base, tolerance)
}
