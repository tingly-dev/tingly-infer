package bench

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"math"
	"os"
	"runtime"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/internal/artifact"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/engineversion"
	"github.com/tingly-dev/tingly-infer/internal/llamapack"
)

// BackendsSchema identifies the backend comparison report.
const BackendsSchema = artifact.BenchBackendsSchema

// Engine kinds in a backend comparison.
const (
	KindCPU   = "cpu"
	KindLlama = "llama"
)

// Status values for one engine run.
const (
	StatusOK          = "ok"
	StatusUnavailable = "unavailable"
	StatusFailed      = "failed"
)

// Engine names accepted on the command line.
const (
	EngineLlama = "llama"
	EngineCPU   = "cpu"
)

// EngineSpec names one comparable engine. Kind selects the GoInfer CPU path
// or the self-owned llama.cpp path.
type EngineSpec struct {
	Name string `json:"name"`
	Kind string `json:"kind"`
}

// ParseEngines turns "llama,cpu" into engine specs. "own" is accepted as an
// alias for the one llama.cpp binding so older invocations keep working.
func ParseEngines(list string) ([]EngineSpec, error) {
	var engines []EngineSpec
	seen := map[string]bool{}
	for _, name := range strings.Split(list, ",") {
		name = strings.TrimSpace(name)
		if name == "" {
			continue
		}
		canonical := name
		if canonical == "own" {
			canonical = EngineLlama
		}
		if seen[canonical] {
			return nil, fmt.Errorf("duplicate engine %q", canonical)
		}
		seen[canonical] = true
		switch canonical {
		case EngineLlama:
			engines = append(engines, EngineSpec{Name: EngineLlama, Kind: KindLlama})
		case EngineCPU:
			engines = append(engines, EngineSpec{Name: EngineCPU, Kind: KindCPU})
		default:
			return nil, fmt.Errorf("unknown engine %q: use llama or cpu", name)
		}
	}
	if len(engines) == 0 {
		return nil, errors.New("no engines selected")
	}
	return engines, nil
}

// PromptCase is one fixed prompt. Text is shared verbatim by every engine so
// the comparison does not depend on per-engine prompt construction.
type PromptCase struct {
	Name           string `json:"name"`
	TargetTokens   int    `json:"target_tokens"`
	MeasuredTokens int    `json:"measured_tokens,omitempty"`
	Text           string `json:"text"`
}

// Config is one engine measurement, executed in a dedicated child process.
type Config struct {
	Model       string       `json:"model"`
	Library     string       `json:"library,omitempty"`
	Engine      EngineSpec   `json:"engine"`
	Prompts     []PromptCase `json:"prompts"`
	Repetitions int          `json:"repetitions"`
	Tokens      int          `json:"tokens"`
	Context     int          `json:"context"`
	TimeoutMS   int          `json:"timeout_ms"`
	// Calibrate makes this run adjust the prompt texts to the target token
	// counts and return them, without recording samples. The caller then
	// sends the adjusted texts to every engine.
	Calibrate bool `json:"calibrate,omitempty"`
}

// Rep is one recorded request.
type Rep struct {
	WallMS        float64 `json:"wall_ms"`
	TTFTMS        float64 `json:"ttft_ms"`
	PrefillTPS    float64 `json:"prefill_tokens_per_second"`
	NativePrefill float64 `json:"backend_prefill_tokens_per_second,omitempty"`
	DecodeTPS     float64 `json:"decode_tokens_per_second"`
	PromptTokens  int     `json:"prompt_tokens"`
	OutputTokens  int     `json:"output_tokens"`
	OutputSHA256  string  `json:"output_sha256"`
}

// Stat is a median with the observed range.
type Stat struct {
	Median float64 `json:"median"`
	Min    float64 `json:"min"`
	Max    float64 `json:"max"`
	N      int     `json:"n"`
}

// PromptResult aggregates the repetitions of one prompt for one engine.
type PromptResult struct {
	Name         string `json:"name"`
	TargetTokens int    `json:"target_tokens"`
	PromptTokens int    `json:"prompt_tokens"`
	Reps         []Rep  `json:"reps"`
	TTFT         Stat   `json:"ttft_ms"`
	Prefill      Stat   `json:"prefill_tokens_per_second"`
	Decode       Stat   `json:"decode_tokens_per_second"`
	Wall         Stat   `json:"wall_ms"`
}

// EngineResult is one row of the comparison. A clean refusal carries Status
// unavailable and Reason instead of measurements.
type EngineResult struct {
	Engine        string         `json:"engine"`
	Kind          string         `json:"kind"`
	EngineVersion string         `json:"engine_version,omitempty"`
	Status        string         `json:"status"`
	Reason        string         `json:"reason,omitempty"`
	LoadMS        float64        `json:"load_ms,omitempty"`
	PeakRSSMiB    float64        `json:"peak_rss_mib,omitempty"`
	Reps          int            `json:"reps"`
	Prompts       []PromptResult `json:"prompts,omitempty"`
	// Adjusted carries the calibrated texts of a Calibrate run.
	Adjusted []PromptCase `json:"adjusted_prompts,omitempty"`
}

// Machine describes the host so a baseline is never compared across hosts by
// accident. Load is sampled before and after the run because the host is
// shared with other work.
type Machine struct {
	Host         string    `json:"host"`
	OS           string    `json:"os"`
	OSVersion    string    `json:"os_version,omitempty"`
	Arch         string    `json:"arch"`
	Go           string    `json:"go"`
	CPU          string    `json:"cpu"`
	Cores        int       `json:"cores"`
	RAMBytes     uint64    `json:"ram_bytes,omitempty"`
	GPU          string    `json:"gpu,omitempty"`
	LoadAvgStart []float64 `json:"loadavg_start"`
	LoadAvgEnd   []float64 `json:"loadavg_end"`
}

// Report is the complete comparison: the table is derived from it and the
// JSON is this value. Fingerprint is the shared self-describing metadata
// block (model, engines, config and machine provenance).
type BackendsReport struct {
	Schema      string               `json:"schema"`
	GeneratedAt string               `json:"generated_at"`
	Fingerprint artifact.Fingerprint `json:"fingerprint"`
	Machine     Machine              `json:"machine"`
	Model       infer.ModelInfo      `json:"model"`
	Library     string               `json:"library,omitempty"`
	Context     int                  `json:"context"`
	Tokens      int                  `json:"tokens"`
	Repetitions int                  `json:"repetitions"`
	Threads     int                  `json:"threads"`
	Engines     []EngineResult       `json:"engines"`
}

// BuildBackendsFingerprint assembles the unified metadata block for a backend
// comparison report from its model, engines, configuration and machine
// description.
func BuildBackendsFingerprint(r BackendsReport, loadStart, loadEnd []float64, date time.Time) artifact.Fingerprint {
	var names, versions, labels []string
	seenName := map[string]bool{}
	targets := []int{}
	seenTarget := map[int]bool{}
	for _, e := range r.Engines {
		name := e.Engine
		if e.Kind == KindCPU {
			name = "goinfer-cpu"
		}
		if !seenName[name] {
			seenName[name] = true
			names = append(names, name)
		}
		labels = append(labels, e.Engine)
		if e.EngineVersion != "" {
			versions = append(versions, e.EngineVersion)
		}
		for _, p := range e.Prompts {
			if p.TargetTokens > 0 && !seenTarget[p.TargetTokens] {
				seenTarget[p.TargetTokens] = true
				targets = append(targets, p.TargetTokens)
			}
		}
	}
	sort.Ints(targets)
	if len(loadStart) == 0 {
		loadStart = r.Machine.LoadAvgStart
	}
	if len(loadEnd) == 0 {
		loadEnd = r.Machine.LoadAvgEnd
	}
	osVersion := r.Machine.OSVersion
	host := artifact.Host{
		OS:        r.Machine.OS,
		OSVersion: osVersion,
		Arch:      r.Machine.Arch,
		CPUModel:  r.Machine.CPU,
		Cores:     r.Machine.Cores,
		RAMBytes:  r.Machine.RAMBytes,
		LoadAvg:   loadStart,
		GPU:       r.Machine.GPU,
	}
	quant := r.Model.Quantization
	if quant == "" {
		quant = "unknown"
	}
	model := artifact.Model{
		Name:         r.Model.ID,
		ID:           r.Model.ID,
		Architecture: r.Model.Architecture,
		Family:       r.Model.Architecture,
		SHA256:       r.Model.SHA256,
		Quantization: quant,
	}
	cfg := map[string]any{
		"threads":     r.Threads,
		"context":     r.Context,
		"tokens":      r.Tokens,
		"repetitions": r.Repetitions,
		"engines":     labels,
	}
	if len(targets) > 0 {
		cfg["prompts"] = targets
	}
	if r.Library != "" {
		cfg["library"] = r.Library
	}
	goVersion := r.Machine.Go
	if goVersion == "" {
		goVersion = runtime.Version()
	}
	runtimeVersion := goVersion
	if mv := engineversion.GoInfer(); mv != "" {
		runtimeVersion += " goinfer=" + mv
	}
	engineVersion := strings.Join(versions, "+")
	if engineVersion == "" {
		engineVersion = "unknown"
	}
	return artifact.Build(artifact.BuildInput{
		Model:          model,
		Engine:         strings.Join(names, "+"),
		EngineVersion:  engineVersion,
		ModuleVersion:  engineversion.GoInfer(),
		RuntimeVersion: runtimeVersion,
		GoVersion:      goVersion,
		Config:         cfg,
		GPU:            r.Machine.GPU,
		SharedHost:     true,
		Date:           date,
		LoadAvgStart:   loadStart,
		LoadAvgEnd:     loadEnd,
		Host:           &host,
	})
}

// BuildPrompt builds a deterministic filler prompt of roughly target tokens.
// charsPerToken is only the first estimate; Measure's calibration run
// resizes it against the real tokenizer and reports the measured size.
func BuildPrompt(target int, charsPerToken float64) string {
	if target < 1 {
		target = 1
	}
	if charsPerToken <= 0 {
		charsPerToken = 4
	}
	// The final instruction and chat framing are not counted in the filler;
	// subtracting a constant keeps the first estimate close for both sizes.
	filler := max(1, int(math.Round(float64(target-40)*charsPerToken)))
	var b strings.Builder
	b.Grow(filler + len(promptInstruction))
	for b.Len() < filler {
		b.WriteString(promptFiller)
	}
	text := b.String()[:filler]
	return text + promptInstruction
}

const promptFiller = "The quick brown fox jumps over the lazy dog while the calm river flows past the old stone bridge and the distant hills fade into evening light. "

const promptInstruction = "\n\nWrite a very long, detailed essay about the history of computing. Do not stop early; keep writing until you have covered many decades in depth."

// AdjustTarget moves the filler target by the difference between the wanted
// and measured prompt tokens. BuildPrompt is not exactly linear in the target
// because the tokenizer converts the repeated filler at its own ratio, so
// calibration repeats until it is within tolerance.
func AdjustTarget(fillerTarget, target, measured int) int {
	adjusted := fillerTarget + (target - measured)
	if adjusted < 16 {
		return 16
	}
	return adjusted
}

// calibratePrompt resizes one prompt until its measured token count is close
// to the target. Every probe is a real prefill, which also warms the engine.
func calibratePrompt(chat chatRuntime, prompt PromptCase, timeout time.Duration) (PromptCase, error) {
	adjusted := prompt
	fillerTarget := prompt.TargetTokens
	tolerance := max(2, prompt.TargetTokens/200)
	for pass := 0; pass < 6; pass++ {
		rep, err := request(chat, adjusted.Text, 1, timeout)
		if err != nil {
			return adjusted, err
		}
		adjusted.MeasuredTokens = rep.PromptTokens
		if delta := rep.PromptTokens - prompt.TargetTokens; delta >= -tolerance && delta <= tolerance {
			break
		}
		// Keep Text paired with its measurement: the final pass must not
		// rebuild a prompt that is then reported as calibrated.
		if pass == 5 {
			break
		}
		fillerTarget = AdjustTarget(fillerTarget, prompt.TargetTokens, rep.PromptTokens)
		adjusted.Text = BuildPrompt(fillerTarget, 4)
	}
	return adjusted, nil
}

// StatOf summarizes values with the median and the observed range.
func StatOf(values []float64) Stat {
	s := Stat{N: len(values)}
	if len(values) == 0 {
		return s
	}
	sorted := slices.Clone(values)
	sort.Float64s(sorted)
	s.Min, s.Max = sorted[0], sorted[len(sorted)-1]
	mid := len(sorted) / 2
	if len(sorted)%2 == 1 {
		s.Median = sorted[mid]
	} else {
		s.Median = (sorted[mid-1] + sorted[mid]) / 2
	}
	return s
}

// chatRuntime is the common surface of infer.Runtime and infer.CPU.
type chatRuntime interface {
	Chat(context.Context, []contracts.Message, contracts.ChatOptions, func(string) error) (contracts.Result, error)
	Close() error
}

// Measure runs one engine and returns its comparison row. It opens the model
// (load time), discards one warm-up request per prompt, then records the
// configured repetitions. Errors that mean the engine cannot run at all are
// reported as unavailable so the caller can continue with the others.
func Measure(cfg Config) EngineResult {
	res := EngineResult{Engine: cfg.Engine.Name, Kind: cfg.Engine.Kind, EngineVersion: engineVersionOf(cfg), Reps: cfg.Repetitions}
	if cfg.Engine.Kind == KindLlama && cfg.Library == "" {
		res.Status, res.Reason = StatusUnavailable, "no llama.cpp library: pass -lib or set YZMA_LIB"
		return res
	}
	if cfg.Tokens < 1 || cfg.Context <= 0 || len(cfg.Prompts) == 0 || (!cfg.Calibrate && cfg.Repetitions < 1) {
		res.Status, res.Reason = StatusFailed, "invalid benchmark configuration"
		return res
	}
	timeout := time.Duration(cfg.TimeoutMS) * time.Millisecond
	if timeout <= 0 {
		timeout = 3 * time.Minute
	}

	start := time.Now()
	chat, err := openEngine(cfg)
	res.LoadMS = float64(time.Since(start)) / float64(time.Millisecond)
	if err != nil {
		// A missing library directory is an environment limit; once it is
		// present, a model, memory or binding error is a real failure.
		missingLib := false
		if cfg.Engine.Kind == KindLlama {
			st, statErr := os.Stat(cfg.Library)
			missingLib = statErr != nil || !st.IsDir()
		}
		if missingLib {
			res.Status, res.Reason = StatusUnavailable, err.Error()
		} else {
			res.Status, res.Reason = StatusFailed, err.Error()
		}
		return res
	}
	defer chat.Close()

	if cfg.Calibrate {
		for _, prompt := range cfg.Prompts {
			adjusted, err := calibratePrompt(chat, prompt, timeout)
			if err != nil {
				res.Status, res.Reason = StatusFailed, fmt.Sprintf("calibrate %s: %v", prompt.Name, err)
				return res
			}
			res.Adjusted = append(res.Adjusted, adjusted)
		}
		res.Status = StatusOK
		res.PeakRSSMiB = peakRSSMiB()
		return res
	}

	for _, prompt := range cfg.Prompts {
		if _, err := request(chat, prompt.Text, cfg.Tokens, timeout); err != nil {
			res.Status, res.Reason = StatusFailed, fmt.Sprintf("warm-up %s: %v", prompt.Name, err)
			return res
		}
		result := PromptResult{Name: prompt.Name, TargetTokens: prompt.TargetTokens}
		for i := 0; i < cfg.Repetitions; i++ {
			rep, err := request(chat, prompt.Text, cfg.Tokens, timeout)
			if err != nil {
				res.Status, res.Reason = StatusFailed, fmt.Sprintf("%s repetition %d: %v", prompt.Name, i+1, err)
				return res
			}
			result.Reps = append(result.Reps, rep)
		}
		result.PromptTokens = int(math.Round(StatOf(floats(result.Reps, func(r Rep) float64 { return float64(r.PromptTokens) })).Median))
		result.TTFT = StatOf(floats(result.Reps, func(r Rep) float64 { return r.TTFTMS }))
		result.Prefill = StatOf(floats(result.Reps, func(r Rep) float64 { return r.PrefillTPS }))
		result.Decode = StatOf(floats(result.Reps, func(r Rep) float64 { return r.DecodeTPS }))
		result.Wall = StatOf(floats(result.Reps, func(r Rep) float64 { return r.WallMS }))
		res.Prompts = append(res.Prompts, result)
	}
	res.Status = StatusOK
	res.PeakRSSMiB = peakRSSMiB()
	return res
}

func openEngine(cfg Config) (chatRuntime, error) {
	switch cfg.Engine.Kind {
	case KindCPU:
		return infer.OpenCPUWithOptions(cfg.Model, infer.CPUOptions{Context: cfg.Context})
	case KindLlama:
		return infer.Open(cfg.Model, infer.CPUOptions{Backend: "llama", Library: cfg.Library, Context: cfg.Context})
	default:
		return nil, fmt.Errorf("unknown engine kind %q", cfg.Engine.Kind)
	}
}

// request performs one greedy generation and returns its timings. The fixed
// token budget must be honoured exactly; an early EOS would make the decode
// rate incomparable.
func request(chat chatRuntime, text string, tokens int, timeout time.Duration) (Rep, error) {
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	var sample infer.Sample
	wall := time.Now()
	result, err := chat.Chat(infer.WithObserver(ctx, func(s infer.Sample) { sample = s }),
		[]contracts.Message{{Role: "user", Content: text}},
		contracts.ChatOptions{MaxTokens: tokens, Temperature: 0}, nil)
	elapsed := float64(time.Since(wall)) / float64(time.Millisecond)
	if err != nil {
		return Rep{}, err
	}
	if sample.Outcome != "ok" {
		return Rep{}, fmt.Errorf("outcome %q", sample.Outcome)
	}
	if result.CompletionTokens != tokens {
		return Rep{}, fmt.Errorf("generated %d of %d tokens (%s)", result.CompletionTokens, tokens, result.FinishReason)
	}
	if result.CachedTokens != 0 {
		return Rep{}, fmt.Errorf("unexpected cached tokens %d", result.CachedTokens)
	}
	if sample.TTFT <= 0 {
		return Rep{}, errors.New("missing TTFT sample")
	}
	rep := Rep{
		WallMS:        elapsed,
		TTFTMS:        sample.TTFT,
		PrefillTPS:    float64(result.PromptTokens) / (sample.TTFT / 1000),
		NativePrefill: sample.PrefillRate,
		DecodeTPS:     sample.DecodeRate,
		PromptTokens:  result.PromptTokens,
		OutputTokens:  result.CompletionTokens,
		OutputSHA256:  fmt.Sprintf("%x", sha256.Sum256([]byte(result.Text))),
	}
	return rep, nil
}

func floats(reps []Rep, pick func(Rep) float64) []float64 {
	out := make([]float64, len(reps))
	for i, r := range reps {
		out[i] = pick(r)
	}
	return out
}

func peakRSSMiB() float64 {
	if bytes := artifact.ProcessPeakRSS(); bytes > 0 {
		return float64(bytes) / (1 << 20)
	}
	return 0
}

func engineVersionOf(cfg Config) string {
	switch cfg.Engine.Kind {
	case KindLlama:
		if v := engineversion.Llama(cfg.Library, llamapack.Version); v != "" {
			return v
		}
	case KindCPU:
		if v := engineversion.GoInfer(); v != "" {
			return v
		}
	}
	return "unknown"
}

// FormatTable renders the comparison for a terminal: one summary table and
// one table per prompt size. Values are median (min-max); the JSON carries
// the same numbers for scripts.
func FormatTable(r BackendsReport) string {
	var b strings.Builder
	fmt.Fprintf(&b, "backend comparison  model=%s  tokens=%d  reps=%d  threads=%d  host=%s  lib=%s\n",
		r.Model.ID, r.Tokens, r.Repetitions, r.Threads, r.Machine.Host, orNone(r.Library))
	fmt.Fprintf(&b, "cpu=%s  cores=%d  load=%s -> %s\n\n",
		r.Machine.CPU, r.Machine.Cores, loadString(r.Machine.LoadAvgStart), loadString(r.Machine.LoadAvgEnd))

	rows := make([][]string, 0, len(r.Engines))
	for _, e := range r.Engines {
		status := e.Status
		if e.Status != StatusOK {
			status = fmt.Sprintf("%s: %s", e.Status, e.Reason)
		}
		if e.Status != StatusOK {
			rows = append(rows, []string{e.Engine, status, "-", "-", "-"})
			continue
		}
		rows = append(rows, []string{
			e.Engine, status,
			fmt.Sprintf("%.2f", e.LoadMS/1000),
			rssCell(e.PeakRSSMiB),
			medianRange(StatOf(decodeAll(e.Prompts))),
		})
	}
	writeTable(&b, []string{"engine", "status", "load_s", "peak_rss_mib", "decode_tok/s"}, rows)

	// One table per prompt size keeps engines side by side, which is the
	// comparison the benchmark exists for.
	for _, prompt := range promptNames(r.Engines) {
		rows := make([][]string, 0, len(r.Engines))
		var target int
		for _, e := range r.Engines {
			if e.Status != StatusOK {
				continue
			}
			for _, p := range e.Prompts {
				if p.Name != prompt {
					continue
				}
				target = p.TargetTokens
				rows = append(rows, []string{
					e.Engine,
					fmt.Sprintf("%d", p.PromptTokens),
					medianRange(p.TTFT),
					medianRange(p.Prefill),
					medianRange(p.Decode),
					medianRange(p.Wall),
				})
			}
		}
		if len(rows) == 0 {
			continue
		}
		fmt.Fprintf(&b, "\nprompt %s (target %d tokens)\n", prompt, target)
		writeTable(&b, []string{"engine", "prompt_tok", "ttft_ms", "prefill_tok/s", "decode_tok/s", "wall_ms"}, rows)
	}
	return b.String()
}

// promptNames lists prompt sizes in report order, de-duplicated.
func promptNames(engines []EngineResult) []string {
	var names []string
	seen := map[string]bool{}
	for _, e := range engines {
		for _, p := range e.Prompts {
			if !seen[p.Name] {
				seen[p.Name] = true
				names = append(names, p.Name)
			}
		}
	}
	return names
}

func decodeAll(prompts []PromptResult) []float64 {
	var out []float64
	for _, p := range prompts {
		out = append(out, floats(p.Reps, func(r Rep) float64 { return r.DecodeTPS })...)
	}
	return out
}

func medianRange(s Stat) string {
	if s.N == 0 {
		return "-"
	}
	return fmt.Sprintf("%.1f (%.1f-%.1f)", s.Median, s.Min, s.Max)
}

// rssCell renders an unavailable peak RSS as "-" rather than a measured zero.
func rssCell(mib float64) string {
	if mib <= 0 {
		return "-"
	}
	return fmt.Sprintf("%.0f", mib)
}

func writeTable(b *strings.Builder, header []string, rows [][]string) {
	widths := make([]int, len(header))
	for i, h := range header {
		widths[i] = len(h)
	}
	for _, row := range rows {
		for i, cell := range row {
			if i < len(widths) && len(cell) > widths[i] {
				widths[i] = len(cell)
			}
		}
	}
	writeRow := func(row []string) {
		for i, cell := range row {
			if i > 0 {
				b.WriteString("  ")
			}
			b.WriteString(cell)
			if i < len(row)-1 {
				b.WriteString(strings.Repeat(" ", widths[i]-len(cell)))
			}
		}
		b.WriteByte('\n')
	}
	writeRow(header)
	for _, row := range rows {
		writeRow(row)
	}
}

func loadString(load []float64) string {
	if len(load) < 3 {
		return "-"
	}
	return fmt.Sprintf("%.2f/%.2f/%.2f", load[0], load[1], load[2])
}

func orNone(s string) string {
	if s == "" {
		return "none"
	}
	return s
}

// ReadLoadAvg returns the host's 1/5/15-minute load averages through the
// shared artifact host probe, or nil when the platform does not expose them.
func ReadLoadAvg() []float64 { return artifact.LoadAvg() }
