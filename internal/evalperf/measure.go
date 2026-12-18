package evalperf

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/catalog"
	"github.com/tingly-dev/tingly-infer/internal/bench"
	"github.com/tingly-dev/tingly-infer/internal/engineversion"
	"github.com/tingly-dev/tingly-infer/internal/llamapack"
)

// Engine identifiers used in the fingerprint.
const (
	EngineCPU   = "cpu"
	EngineLlama = "llama"
	EngineAuto  = "auto"

	engineNameCPU   = "goinfer-cpu"
	engineNameLlama = "llama"
)

const (
	// shortSystemPrompt is the shortest system prompt that keeps Qwen2.5
	// generating for the whole fixed token budget. ChatML framing plus this
	// prompt and the one-token user turn measures 21 tokens on Qwen2.5, the
	// closest a chat request gets to the 16-token target; the measured count
	// is always recorded next to the target.
	shortSystemPrompt = "Write a long essay about computing."
	shortUserPrompt   = "Hi"
	// concurrencyPromptTarget is smaller than the 128-token TTFT prompt to keep
	// the 1/2/4 concurrency sweep short while still exercising prefill + decode.
	concurrencyPromptTarget = 64
	cachePromptTarget       = 128
	cacheMaxTokens          = 8
	stabilityMaxTokens      = 8
	switchRequestMaxTokens  = 1
)

// Options configures one local performance evaluation run.
type Options struct {
	Model             string        `json:"model"`
	Engine            string        `json:"engine"` // cpu or llama
	Library           string        `json:"library,omitempty"`
	Threads           int           `json:"threads"`
	Context           int           `json:"context"`
	Parallel          int           `json:"parallel"`
	CacheParallel     int           `json:"cache_parallel"`
	PrefixSlots       int           `json:"prefix_slots"`
	Reps              int           `json:"reps"`
	LongReps          int           `json:"long_reps"`
	DecodeTokens      int           `json:"decode_tokens"`
	TTFTMaxTokens     int           `json:"ttft_max_tokens"`
	Concurrency       []int         `json:"concurrency"`
	ConcurrencyRounds int           `json:"concurrency_rounds"`
	StabilityDuration time.Duration `json:"stability_duration"`
	SwitchColdReps    int           `json:"switch_cold_reps"`
	ColdStartReps     int           `json:"cold_start_reps"`
	Timeout           time.Duration `json:"timeout"`
	// MeasurementTimeout, when positive, overrides the workload-derived
	// overall deadline shared by the measure child and cold-start probe
	// children (explicit values 10s..24h are not subject to the 30m derived
	// cap). Zero derives it from the other options.
	MeasurementTimeout time.Duration `json:"measurement_timeout,omitempty"`
	Scope              string        `json:"scope,omitempty"`
	Name               string        `json:"name,omitempty"`
	HardwareLabel      string        `json:"hardware_label,omitempty"`
	SharedHost         bool          `json:"shared_host"`
}

// DefaultOptions returns the baseline configuration: Qwen2.5-0.5B on GoInfer
// CPU, 8 threads, greedy decoding, 2048-token context, parallel 4 for the
// concurrency sweep and two prefix-cache slots.
func DefaultOptions() Options {
	return Options{
		Model:             ".local/qwen.gguf",
		Engine:            EngineAuto,
		Threads:           8,
		Context:           2048,
		Parallel:          4,
		CacheParallel:     1,
		PrefixSlots:       2,
		Reps:              3,
		LongReps:          2,
		DecodeTokens:      32,
		TTFTMaxTokens:     16,
		Concurrency:       []int{1, 2, 4},
		ConcurrencyRounds: 2,
		StabilityDuration: 6 * time.Second,
		SwitchColdReps:    2,
		ColdStartReps:     2,
		Timeout:           3 * time.Minute,
		Scope:             "eval-perf",
		SharedHost:        true,
	}
}

// normalize fills unset fields with defaults and validates bounds.
func (o *Options) normalize() error {
	d := DefaultOptions()
	if o.Threads == 0 {
		o.Threads = d.Threads
	}
	if o.Context == 0 {
		o.Context = d.Context
	}
	if o.Parallel == 0 {
		o.Parallel = d.Parallel
	}
	if o.CacheParallel == 0 {
		o.CacheParallel = d.CacheParallel
	}
	if o.PrefixSlots == 0 {
		o.PrefixSlots = d.PrefixSlots
	}
	if o.Reps == 0 {
		o.Reps = d.Reps
	}
	if o.LongReps == 0 {
		o.LongReps = d.LongReps
	}
	if o.DecodeTokens == 0 {
		o.DecodeTokens = d.DecodeTokens
	}
	if o.TTFTMaxTokens == 0 {
		o.TTFTMaxTokens = d.TTFTMaxTokens
	}
	if len(o.Concurrency) == 0 {
		o.Concurrency = d.Concurrency
	}
	if o.ConcurrencyRounds == 0 {
		o.ConcurrencyRounds = d.ConcurrencyRounds
	}
	if o.StabilityDuration == 0 {
		o.StabilityDuration = d.StabilityDuration
	}
	if o.SwitchColdReps == 0 {
		o.SwitchColdReps = d.SwitchColdReps
	}
	if o.ColdStartReps == 0 {
		o.ColdStartReps = d.ColdStartReps
	}
	if o.Timeout == 0 {
		o.Timeout = d.Timeout
	}
	if o.Scope == "" {
		o.Scope = d.Scope
	}
	if o.Engine == "" || o.Engine == EngineAuto {
		if o.Library != "" {
			o.Engine = EngineLlama
		} else {
			o.Engine = EngineCPU
		}
	}
	switch o.Engine {
	case EngineCPU, EngineLlama:
	default:
		return fmt.Errorf("unknown engine %q: use cpu, llama or auto", o.Engine)
	}
	if o.Threads < 1 || o.Threads > 8 {
		return errors.New("threads must be 1..8 (llama.cpp caps native threads at 8)")
	}
	if o.Context < 128 || o.Context > 8192 {
		return errors.New("context must be 128..8192")
	}
	if o.Parallel < 1 || o.Parallel > 4 {
		return errors.New("parallel must be 1..4")
	}
	if o.CacheParallel < 1 || o.CacheParallel > 4 {
		return errors.New("cache parallel must be 1..4")
	}
	if o.PrefixSlots < 1 || o.PrefixSlots > 8 {
		return errors.New("prefix slots must be 1..8")
	}
	if o.Parallel*o.Context > 8192 {
		return fmt.Errorf("context %d with parallel %d exceeds the 8192 per-model token-position budget; lower -context or -parallel", o.Context, o.Parallel)
	}
	if (o.CacheParallel+o.PrefixSlots)*o.Context > 8192 {
		return fmt.Errorf("context %d with cache parallel %d and %d prefix slots exceeds the 8192 per-model token-position budget", o.Context, o.CacheParallel, o.PrefixSlots)
	}
	if o.Reps < 1 || o.LongReps < 1 {
		return errors.New("repetitions must be at least 1")
	}
	if o.DecodeTokens < 2 {
		return errors.New("decode tokens must be at least 2")
	}
	if o.DecodeTokens > o.Context-16-64 {
		return fmt.Errorf("context %d is too small for a 16-token prompt and %d decode tokens; lower -decode-tokens or raise -context", o.Context, o.DecodeTokens)
	}
	if o.TTFTMaxTokens < 1 || o.TTFTMaxTokens > o.Context-1024-64 {
		return fmt.Errorf("context %d is too small for a 1024-token prompt and %d output tokens", o.Context, o.TTFTMaxTokens)
	}
	if o.ConcurrencyRounds < 1 {
		return errors.New("concurrency rounds must be at least 1")
	}
	if o.SwitchColdReps < 1 {
		return errors.New("switch cold reps must be at least 1")
	}
	if o.ColdStartReps < 1 || o.ColdStartReps > maxColdStartReps {
		return fmt.Errorf("cold start reps must be 1..%d", maxColdStartReps)
	}
	seenLevels := map[int]bool{}
	hasOne := false
	for _, c := range o.Concurrency {
		if c < 1 || c > o.Parallel {
			return fmt.Errorf("concurrency %d must be 1..parallel (%d)", c, o.Parallel)
		}
		if seenLevels[c] {
			return fmt.Errorf("duplicate concurrency level %d", c)
		}
		seenLevels[c] = true
		if c == 1 {
			hasOne = true
		}
	}
	if !hasOne {
		return errors.New("concurrency levels must include 1 as the degradation baseline")
	}
	sort.Ints(o.Concurrency)
	if o.StabilityDuration < 0 {
		return errors.New("stability duration must not be negative")
	}
	if o.Timeout < 10*time.Second {
		return errors.New("request timeout must be at least 10s")
	}
	if o.MeasurementTimeout < 0 {
		return errors.New("measurement timeout must not be negative")
	}
	if o.MeasurementTimeout > 0 {
		if o.MeasurementTimeout < minMeasurementTimeout {
			return fmt.Errorf("measurement timeout %s must be at least %s (set 0 to derive from the workload)", o.MeasurementTimeout, minMeasurementTimeout)
		}
		if o.MeasurementTimeout > maxExplicitMeasurementTimeout {
			return fmt.Errorf("measurement timeout %s exceeds the %s maximum", o.MeasurementTimeout, maxExplicitMeasurementTimeout)
		}
	}
	if o.Model == "" {
		return errors.New("model path is required")
	}
	if o.Engine == EngineLlama && o.Library == "" {
		return errors.New("llama engine needs a library directory (-lib or YZMA_LIB)")
	}
	return nil
}

type promptSpec struct {
	Target int
	System string
	User   string
	Tokens int
	SHA256 string
}

func promptTolerance(target int) int {
	return max(2, target/200)
}

// promptHash covers both the system prompt and the user message so a
// baseline records exactly which rendered input produced the timing.
func promptHash(system, user string) string {
	sum := sha256.Sum256([]byte(system + "\x00" + user))
	return fmt.Sprintf("%x", sum)
}

func fillerCharsFor(param int) int {
	return max(1, param-40) * 4
}

// calibratePrompts measures prompt token counts against the real tokenizer
// with one-token requests and resizes the deterministic filler until each
// target is within tolerance. A shared instruction-only probe estimates the
// filler chars-per-token slope, so a 1024-token prompt needs one or two
// prefills instead of a long calibration loop.
func calibratePrompts(ctx context.Context, rt *infer.Runtime, targets []int, timeout time.Duration) (map[int]promptSpec, error) {
	out := map[int]promptSpec{}
	// The 16-token point: the shortest chat prompt that still generates the
	// full token budget. ChatML framing cannot be removed, so its measured
	// count is reported even when it exceeds the target.
	if containsInt(targets, 16) {
		spec := promptSpec{Target: 16, System: shortSystemPrompt, User: shortUserPrompt}
		rep, err := doRequest(ctx, rt, userMessage(spec.User), spec.System, "", 1, timeout)
		if err != nil {
			return nil, fmt.Errorf("calibrate prompt 16: %w", err)
		}
		if delta := 16 - rep.PromptTokens; delta > promptTolerance(16) {
			// Very small template models: grow the user turn toward the target
			// in small steps and stop once another pass no longer moves it.
			const fillerText = "The quick brown fox jumps over the lazy dog. "
			extraChars := 0
			for pass := 0; pass < 4 && delta > promptTolerance(16); pass++ {
				extraChars += max(4, delta*4)
				if extraChars > 512 {
					extraChars = 512
				}
				var b strings.Builder
				for b.Len() < extraChars {
					b.WriteString(fillerText)
				}
				spec.User = shortUserPrompt + " " + strings.TrimSpace(b.String()[:extraChars])
				previous := rep.PromptTokens
				rep, err = doRequest(ctx, rt, userMessage(spec.User), spec.System, "", 1, timeout)
				if err != nil {
					return nil, fmt.Errorf("calibrate prompt 16: %w", err)
				}
				delta = 16 - rep.PromptTokens
				if rep.PromptTokens == previous {
					break
				}
			}
		}
		spec.Tokens = rep.PromptTokens
		spec.SHA256 = promptHash(spec.System, spec.User)
		out[16] = spec
	}

	longTargets := make([]int, 0, len(targets))
	for _, t := range targets {
		if t >= concurrencyPromptTarget {
			longTargets = append(longTargets, t)
		}
	}
	if len(longTargets) == 0 {
		return out, nil
	}
	sort.Ints(longTargets)
	// Instruction-only probe (1 filler character) gives the constant token
	// cost of the template and instruction.
	baseParam := 40
	baseRep, err := doRequest(ctx, rt, userMessage(bench.BuildPrompt(baseParam, 4)), "", "", 1, timeout)
	if err != nil {
		return nil, fmt.Errorf("calibrate prompt base: %w", err)
	}
	baseTokens := baseRep.PromptTokens
	ratio := 5.0 // conservative chars per filler token before the first slope
	if baseTokens <= 0 {
		baseTokens = 1
	}
	for i, target := range longTargets {
		tol := promptTolerance(target)
		param := target
		if i > 0 {
			param = 40 + int(math.Round(float64(max(0, target-baseTokens))*ratio/4))
			if param < baseParam+1 {
				param = baseParam + 1
			}
		}
		var text string
		var measured int
		for pass := 0; pass < 4; pass++ {
			text = bench.BuildPrompt(param, 4)
			rep, err := doRequest(ctx, rt, userMessage(text), "", "", 1, timeout)
			if err != nil {
				return nil, fmt.Errorf("calibrate prompt %d: %w", target, err)
			}
			measured = rep.PromptTokens
			if absInt(measured-target) <= tol {
				break
			}
			chars := fillerCharsFor(param)
			if measured > baseTokens && measured > 0 {
				ratio = float64(chars) / float64(measured-baseTokens)
				if ratio <= 0 || math.IsNaN(ratio) || math.IsInf(ratio, 0) {
					ratio = 5
				}
			}
			next := 40 + int(math.Round(float64(max(0, target-baseTokens))*ratio/4))
			if next < baseParam+1 {
				next = baseParam + 1
			}
			// Never chase a wildly wrong prediction in one step.
			if next > param*3+512 {
				next = param*3 + 512
			}
			if next == param {
				next = param + max(1, (target-measured)*4)
			}
			param = next
		}
		out[target] = promptSpec{Target: target, User: text, Tokens: measured, SHA256: promptHash("", text)}
	}
	return out, nil
}

func containsInt(list []int, v int) bool {
	for _, x := range list {
		if x == v {
			return true
		}
	}
	return false
}

func doPrompt(ctx context.Context, rt *infer.Runtime, spec promptSpec, scope string, maxTokens int, timeout time.Duration) (RequestSample, error) {
	return doRequest(ctx, rt, userMessage(spec.User), spec.System, scope, maxTokens, timeout)
}

// doRequest runs one greedy request with a fixed output budget, asserts the
// exact token count and cache accounting, and returns the observer timings.
func doRequest(ctx context.Context, rt *infer.Runtime, msgs []infer.Message, system, scope string, maxTokens int, timeout time.Duration) (RequestSample, error) {
	if timeout <= 0 {
		timeout = 3 * time.Minute
	}
	reqCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	opt := infer.ChatOptions{MaxTokens: maxTokens, Temperature: 0, System: system}
	if scope != "" {
		opt.Prefix = infer.PrefixKey{Scope: scope}
	}
	var sample infer.Sample
	start := time.Now()
	result, err := rt.Chat(infer.WithObserver(reqCtx, func(s infer.Sample) { sample = s }), msgs, opt, nil)
	total := float64(time.Since(start)) / float64(time.Millisecond)
	if err != nil {
		return RequestSample{}, err
	}
	if sample.Outcome != "ok" {
		return RequestSample{}, fmt.Errorf("outcome %q", sample.Outcome)
	}
	if result.CompletionTokens != maxTokens {
		return RequestSample{}, fmt.Errorf("generated %d of %d tokens (%s)", result.CompletionTokens, maxTokens, result.FinishReason)
	}
	if scope == "" && result.CachedTokens != 0 {
		return RequestSample{}, fmt.Errorf("unexpected cached tokens %d on an uncached request", result.CachedTokens)
	}
	if sample.TTFT <= 0 {
		return RequestSample{}, errors.New("missing TTFT sample")
	}
	decode := sample.DecodeRate
	if decode <= 0 && result.CompletionTokens > 1 && total > sample.TTFT {
		decode = float64(result.CompletionTokens-1) / ((total - sample.TTFT) / 1000)
	}
	prefill := float64(result.PromptTokens) / (sample.TTFT / 1000)
	return RequestSample{
		TTFTMS:       sample.TTFT,
		TotalMS:      total,
		PromptTokens: result.PromptTokens,
		OutputTokens: result.CompletionTokens,
		CachedTokens: result.CachedTokens,
		DecodeTPS:    decode,
		PrefillTPS:   prefill,
	}, nil
}

// openMainRuntime opens the concurrency-oriented instance: -parallel slots
// and no prefix slots, so concurrency 4 fits the 8192 position budget at a
// 2048-token context.
func openMainRuntime(o Options) (*infer.Runtime, error) {
	return openRuntimeWith(o, o.Parallel, 0)
}

// openCacheRuntime opens the prefix-cache instance: one request slot plus
// -prefix-slots automatic cache slots, within the same position budget.
func openCacheRuntime(o Options) (*infer.Runtime, error) {
	return openRuntimeWith(o, o.CacheParallel, o.PrefixSlots)
}

func openRuntimeWith(o Options, parallel, prefixSlots int) (*infer.Runtime, error) {
	opts := infer.CPUOptions{
		Context:     o.Context,
		Parallel:    parallel,
		PrefixSlots: prefixSlots,
	}
	if o.Engine == EngineLlama {
		opts.Backend = "llama"
		opts.Library = o.Library
	} else {
		opts.Backend = "cpu"
	}
	return infer.Open(o.Model, opts)
}

func uniquePromptTargets(opts Options) []int {
	seen := map[int]bool{}
	var out []int
	add := func(t int) {
		if !seen[t] {
			seen[t] = true
			out = append(out, t)
		}
	}
	add(16)
	add(concurrencyPromptTarget)
	add(128)
	add(1024)
	sort.Ints(out)
	return out
}

// measureAll runs every dimension against an open runtime. It owns the
// runtime and closes it before returning (a cold model switch closes and
// reopens it internally). progress, when non-nil, receives short stage names.
func measureAll(ctx context.Context, rt *infer.Runtime, opts Options, progress func(string)) (Dimensions, error) {
	var dims Dimensions
	cur := rt
	defer func() {
		if cur != nil {
			_ = cur.Close()
		}
	}()
	report := func(stage string) {
		if progress != nil {
			progress(stage)
		}
	}

	report("calibrate")
	prompts, err := calibratePrompts(ctx, cur, uniquePromptTargets(opts), opts.Timeout)
	if err != nil {
		return dims, err
	}

	report("warmup")
	if _, err := doPrompt(ctx, cur, prompts[16], "", 4, opts.Timeout); err != nil {
		return dims, fmt.Errorf("warm-up: %w", err)
	}

	report("ttft")
	for _, target := range []int{16, 128, 1024} {
		p := prompts[target]
		reps := opts.Reps
		if target >= 1024 {
			reps = opts.LongReps
		}
		res := TTFTResult{
			TargetTokens: target,
			PromptTokens: p.Tokens,
			PromptSHA256: p.SHA256,
			MaxTokens:    opts.TTFTMaxTokens,
		}
		for i := 0; i < reps; i++ {
			rep, err := doPrompt(ctx, cur, p, "", opts.TTFTMaxTokens, opts.Timeout)
			if err != nil {
				return dims, fmt.Errorf("ttft %d token prompt rep %d: %w", target, i+1, err)
			}
			res.Reps = append(res.Reps, rep)
		}
		res.TTFTMS = statOf(pick(res.Reps, func(s RequestSample) float64 { return s.TTFTMS }))
		res.PrefillTPS = statOf(pick(res.Reps, func(s RequestSample) float64 { return s.PrefillTPS }))
		res.DecodeTPS = statOf(pick(res.Reps, func(s RequestSample) float64 { return s.DecodeTPS }))
		res.TotalMS = statOf(pick(res.Reps, func(s RequestSample) float64 { return s.TotalMS }))
		dims.TTFT = append(dims.TTFT, res)
	}

	report("decode")
	{
		p := prompts[16]
		res := DecodeResult{PromptTokens: p.Tokens, MaxTokens: opts.DecodeTokens}
		for i := 0; i < opts.Reps; i++ {
			rep, err := doPrompt(ctx, cur, p, "", opts.DecodeTokens, opts.Timeout)
			if err != nil {
				return dims, fmt.Errorf("decode rep %d: %w", i+1, err)
			}
			res.Reps = append(res.Reps, rep)
		}
		res.TTFTMS = statOf(pick(res.Reps, func(s RequestSample) float64 { return s.TTFTMS }))
		res.DecodeTPS = statOf(pick(res.Reps, func(s RequestSample) float64 { return s.DecodeTPS }))
		res.TotalMS = statOf(pick(res.Reps, func(s RequestSample) float64 { return s.TotalMS }))
		dims.Decode = res
	}

	report("concurrency")
	{
		p := prompts[concurrencyPromptTarget]
		res := ConcurrencyResult{PromptTokens: p.Tokens, MaxTokens: opts.TTFTMaxTokens, Rounds: opts.ConcurrencyRounds}
		for _, c := range opts.Concurrency {
			level := ConcurrencyLevel{Concurrency: c}
			for round := 0; round < opts.ConcurrencyRounds; round++ {
				samples, wall, err := runConcurrent(ctx, cur, p, opts.TTFTMaxTokens, c, round+1, opts.Timeout)
				if err != nil {
					return dims, fmt.Errorf("concurrency %d round %d: %w", c, round+1, err)
				}
				level.Reps = append(level.Reps, samples...)
				level.RoundWallMS = append(level.RoundWallMS, wall)
			}
			level.TTFTMS = statOf(pick(level.Reps, func(s RequestSample) float64 { return s.TTFTMS }))
			level.TotalMS = statOf(pick(level.Reps, func(s RequestSample) float64 { return s.TotalMS }))
			level.DecodeTPS = statOf(pick(level.Reps, func(s RequestSample) float64 { return s.DecodeTPS }))
			roundTPS := make([]float64, len(level.RoundWallMS))
			for i, wall := range level.RoundWallMS {
				if wall > 0 {
					roundTPS[i] = float64(c*opts.TTFTMaxTokens) / (wall / 1000)
				}
			}
			level.AggregateOutputTPS = bench.StatOf(roundTPS).Median
			res.Levels = append(res.Levels, level)
		}
		computeDegradation(res.Levels)
		dims.Concurrency = res
	}

	report("stability")
	var rssSamples []float64
	{
		p := prompts[16]
		res := StabilityResult{PromptTokens: p.Tokens, MaxTokens: stabilityMaxTokens}
		if rss, ok, _ := readRSSMiB(); ok {
			res.RSSStartMiB = rss
			rssSamples = append(rssSamples, rss)
		}
		start := time.Now()
		deadline := start.Add(opts.StabilityDuration)
		var lastErr error
		for {
			rep, err := doPrompt(ctx, cur, p, "", stabilityMaxTokens, opts.Timeout)
			if err != nil {
				res.Errors++
				lastErr = err
			} else {
				res.Reps = append(res.Reps, rep)
				if rss, ok, _ := readRSSMiB(); ok {
					res.RSSEndMiB = rss
					rssSamples = append(rssSamples, rss)
				}
			}
			if time.Now().After(deadline) || ctx.Err() != nil {
				break
			}
		}
		res.DurationMS = float64(time.Since(start)) / float64(time.Millisecond)
		res.Iterations = len(res.Reps)
		if len(res.Reps) == 0 {
			if lastErr == nil {
				lastErr = errors.New("no request completed")
			}
			return dims, fmt.Errorf("stability: %w", lastErr)
		}
		res.TTFTMS = statOf(pick(res.Reps, func(s RequestSample) float64 { return s.TTFTMS }))
		res.TotalMS = statOf(pick(res.Reps, func(s RequestSample) float64 { return s.TotalMS }))
		res.DecodeTPS = statOf(pick(res.Reps, func(s RequestSample) float64 { return s.DecodeTPS }))
		res.RSSGrowthMiB = res.RSSEndMiB - res.RSSStartMiB
		if peak, ok, _ := readPeakRSSMiB(); ok {
			res.PeakRSSMiB = peak
		}
		dims.Stability = res
	}

	report("model-switch")
	{
		p := prompts[16]
		res := SwitchResult{RequestMaxTokens: switchRequestMaxTokens}
		for i := 0; i < opts.Reps; i++ {
			rep, err := doPrompt(ctx, cur, p, "", switchRequestMaxTokens, opts.Timeout)
			if err != nil {
				return dims, fmt.Errorf("resident first token rep %d: %w", i+1, err)
			}
			res.ResidentTTFTReps = append(res.ResidentTTFTReps, rep.TTFTMS)
		}
		res.ResidentFirstTokenMS = statOf(res.ResidentTTFTReps)
		for i := 0; i < opts.SwitchColdReps; i++ {
			closeStart := time.Now()
			if err := cur.Close(); err != nil {
				cur = nil
				return dims, fmt.Errorf("switch cold %d close: %w", i+1, err)
			}
			cur = nil
			closeMS := float64(time.Since(closeStart)) / float64(time.Millisecond)
			openStart := time.Now()
			next, err := openMainRuntime(opts)
			if err != nil {
				return dims, fmt.Errorf("switch cold %d open: %w", i+1, err)
			}
			openMS := float64(time.Since(openStart)) / float64(time.Millisecond)
			cur = next
			rep, err := doPrompt(ctx, cur, p, "", switchRequestMaxTokens, opts.Timeout)
			if err != nil {
				return dims, fmt.Errorf("switch cold %d first token: %w", i+1, err)
			}
			res.ColdReps = append(res.ColdReps, SwitchSample{
				OpenMS: openMS, FirstTokenMS: rep.TTFTMS, ToFirstTokenMS: closeMS + openMS + rep.TTFTMS,
			})
		}
		res.ColdOpenMS = statOf(pickSwitch(res.ColdReps, func(s SwitchSample) float64 { return s.OpenMS }))
		res.ColdToFirstTokenMS = statOf(pickSwitch(res.ColdReps, func(s SwitchSample) float64 { return s.ToFirstTokenMS }))
		dims.ModelSwitch = res
	}

	report("memory")
	{
		mem := MemoryResult{Context: opts.Context, Parallel: opts.Parallel, CacheParallel: opts.CacheParallel, PrefixSlots: opts.PrefixSlots}
		if len(rssSamples) == 0 {
			if rss, ok, _ := readRSSMiB(); ok {
				rssSamples = append(rssSamples, rss)
			}
		}
		stats := make([]float64, len(rssSamples))
		copy(stats, rssSamples)
		mem.RSSSamplesMiB = rssSamples
		mem.RSSMiB = statOf(stats)
		if peak, ok, _ := readPeakRSSMiB(); ok {
			mem.PeakRSSMiB = peak
		}
		var sources []string
		if mem.PeakRSSMiB > 0 {
			sources = append(sources, "vmhwm")
		}
		st := cur.Status()
		if st.KV != nil && st.KV.Bytes > 0 {
			mem.EngineKVCacheBytes = st.KV.Bytes
			sources = append(sources, "status.kv")
		}
		if st.Placement != nil {
			var measured float64
			for _, d := range st.Placement.Devices {
				measured += float64(d.MeasuredMiB)
			}
			if measured > 0 {
				mem.EnginePlacementMiB = measured
				sources = append(sources, "status.placement")
			}
		}
		mem.EngineMemorySource = strings.Join(sources, ",")
		dims.Memory = mem
	}

	report("cache-hit")
	{
		// Prefix caching needs its own instance at a 2048-token context: the
		// 8192-position budget allows either parallel 4 or parallel 1 + two
		// prefix slots, not both. Close the main runtime first so its native
		// allocations are not held while the cache instance loads.
		if cur != nil {
			if err := cur.Close(); err != nil {
				cur = nil
				return dims, fmt.Errorf("close main runtime before cache-hit: %w", err)
			}
			cur = nil
		}
		crt, err := openCacheRuntime(opts)
		if err != nil {
			return dims, fmt.Errorf("open cache runtime: %w", err)
		}
		defer crt.Close()
		scope := opts.Scope
		same := CacheCase{PromptTokens: prompts[cachePromptTarget].Tokens, MaxTokens: cacheMaxTokens}
		for i := 0; i < opts.Reps; i++ {
			if err := crt.ForgetPrefixes(scope); err != nil {
				return dims, fmt.Errorf("cache same prompt clear %d: %w", i+1, err)
			}
			cold, err := doPrompt(ctx, crt, prompts[cachePromptTarget], scope, cacheMaxTokens, opts.Timeout)
			if err != nil {
				return dims, fmt.Errorf("cache same prompt cold %d: %w", i+1, err)
			}
			if cold.CachedTokens != 0 {
				return dims, fmt.Errorf("cache same prompt cold %d unexpectedly reused %d tokens", i+1, cold.CachedTokens)
			}
			warm, err := doPrompt(ctx, crt, prompts[cachePromptTarget], scope, cacheMaxTokens, opts.Timeout)
			if err != nil {
				return dims, fmt.Errorf("cache same prompt warm %d: %w", i+1, err)
			}
			same.ColdReps = append(same.ColdReps, cold)
			same.WarmReps = append(same.WarmReps, warm)
		}
		fillCacheCase(&same)
		sys := CacheCase{MaxTokens: cacheMaxTokens}
		sysText := prompts[cachePromptTarget].User
		userA := "Write a detailed essay about France and do not stop early."
		userB := "Write a detailed essay about prime numbers and do not stop early."
		for i := 0; i < opts.Reps; i++ {
			if err := crt.ForgetPrefixes(scope); err != nil {
				return dims, fmt.Errorf("cache system prompt clear %d: %w", i+1, err)
			}
			cold, err := doRequest(ctx, crt, userMessage(userA), sysText, scope, cacheMaxTokens, opts.Timeout)
			if err != nil {
				return dims, fmt.Errorf("cache system prompt cold %d: %w", i+1, err)
			}
			if cold.CachedTokens != 0 {
				return dims, fmt.Errorf("cache system prompt cold %d unexpectedly reused %d tokens", i+1, cold.CachedTokens)
			}
			warm, err := doRequest(ctx, crt, userMessage(userB), sysText, scope, cacheMaxTokens, opts.Timeout)
			if err != nil {
				return dims, fmt.Errorf("cache system prompt warm %d: %w", i+1, err)
			}
			sys.ColdReps = append(sys.ColdReps, cold)
			sys.WarmReps = append(sys.WarmReps, warm)
		}
		if len(sys.ColdReps) > 0 {
			sys.PromptTokens = sys.ColdReps[0].PromptTokens
		}
		fillCacheCase(&sys)
		dims.CacheHit = CacheHitResult{SamePrompt: same, SystemPrompt: sys}
	}

	report("disk")
	{
		st, err := os.Stat(opts.Model)
		if err != nil {
			return dims, fmt.Errorf("stat model: %w", err)
		}
		dims.Disk = DiskResult{ModelBytes: st.Size(), ModelMiB: float64(st.Size()) / (1 << 20), Files: 1}
	}
	return dims, nil
}

// computeDegradation sets each level's degradation relative to the
// concurrency-1 level, found by value rather than by position so flag or
// config order cannot invert the percentages.
func computeDegradation(levels []ConcurrencyLevel) {
	baseIdx := -1
	for i := range levels {
		if levels[i].Concurrency == 1 {
			baseIdx = i
			break
		}
	}
	if baseIdx < 0 {
		return
	}
	base := levels[baseIdx]
	for i := range levels {
		levels[i].TTFTDegradationPercent = DegradationPercent(base.TTFTMS.Median, levels[i].TTFTMS.Median)
		levels[i].TotalDegradationPercent = DegradationPercent(base.TotalMS.Median, levels[i].TotalMS.Median)
	}
}

func runConcurrent(ctx context.Context, rt *infer.Runtime, prompt promptSpec, maxTokens, concurrency, round int, timeout time.Duration) ([]RequestSample, float64, error) {
	samples := make([]RequestSample, concurrency)
	errs := make([]error, concurrency)
	barrier := make(chan struct{})
	var wg sync.WaitGroup
	start := time.Now()
	for i := 0; i < concurrency; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			<-barrier
			rep, err := doPrompt(ctx, rt, prompt, "", maxTokens, timeout)
			if err != nil {
				errs[i] = err
				return
			}
			rep.Round = round
			samples[i] = rep
		}(i)
	}
	close(barrier)
	wg.Wait()
	wall := float64(time.Since(start)) / float64(time.Millisecond)
	for _, err := range errs {
		if err != nil {
			return nil, 0, err
		}
	}
	return samples, wall, nil
}

func fillCacheCase(c *CacheCase) {
	c.ColdTTFTMS = statOf(pick(c.ColdReps, func(s RequestSample) float64 { return s.TTFTMS }))
	c.WarmTTFTMS = statOf(pick(c.WarmReps, func(s RequestSample) float64 { return s.TTFTMS }))
	cached := pick(c.WarmReps, func(s RequestSample) float64 { return float64(s.CachedTokens) })
	if st := bench.StatOf(cached); st.N > 0 {
		c.WarmCachedTokens = int(math.Round(st.Median))
	}
	c.TTFTReductionPercent = ReductionPercent(c.ColdTTFTMS.Median, c.WarmTTFTMS.Median)
}

func userMessage(text string) []infer.Message {
	return []infer.Message{{Role: "user", Content: text}}
}

func statOf(values []float64) bench.Stat { return bench.StatOf(values) }

func pick(reps []RequestSample, fn func(RequestSample) float64) []float64 {
	out := make([]float64, len(reps))
	for i, r := range reps {
		out[i] = fn(r)
	}
	return out
}

func pickSwitch(reps []SwitchSample, fn func(SwitchSample) float64) []float64 {
	out := make([]float64, len(reps))
	for i, r := range reps {
		out[i] = fn(r)
	}
	return out
}

func absInt(v int) int {
	if v < 0 {
		return -v
	}
	return v
}

// buildFingerprint assembles the comparable fingerprint for one run.
func buildFingerprint(info infer.ModelInfo, status infer.Status, opts Options, startLoad, endLoad []float64, date string) Fingerprint {
	cfg := map[string]any{
		"threads":            opts.Threads,
		"context":            opts.Context,
		"parallel":           opts.Parallel,
		"cache_parallel":     opts.CacheParallel,
		"prefix_slots":       opts.PrefixSlots,
		"repetitions":        opts.Reps,
		"long_repetitions":   opts.LongReps,
		"ttft_max_tokens":    opts.TTFTMaxTokens,
		"decode_tokens":      opts.DecodeTokens,
		"concurrency":        append([]int(nil), opts.Concurrency...),
		"concurrency_rounds": opts.ConcurrencyRounds,
		"stability_ms":       int(opts.StabilityDuration.Milliseconds()),
		"switch_cold_reps":   opts.SwitchColdReps,
		"cold_start_reps":    opts.ColdStartReps,
	}
	if status.Backend != "" {
		cfg["backend"] = status.Backend
	}
	engine := engineNameCPU
	engineVersion := engineversion.GoInfer()
	if opts.Engine == EngineLlama {
		engine = engineNameLlama
		engineVersion = engineversion.Llama(opts.Library, llamapack.Version)
		cfg["library_version"] = engineVersion
	}
	if engineVersion == "" {
		engineVersion = "unknown"
	}
	return Fingerprint{
		ModelSHA256:    info.SHA256,
		Quant:          info.Quantization,
		Engine:         engine,
		EngineVersion:  engineVersion,
		RuntimeVersion: runtimeVersion(opts.Engine),
		Config:         cfg,
		Hardware: Hardware{
			CPUModel:     cpuModel(),
			Cores:        runtime.NumCPU(),
			RAMBytes:     hostMemoryBytes(),
			GPU:          "none",
			LoadAvgStart: startLoad,
			LoadAvgEnd:   endLoad,
			SharedHost:   opts.SharedHost,
		},
		OS:   runtime.GOOS + "/" + runtime.GOARCH,
		Date: date,
	}
}

func runtimeVersion(engine string) string {
	ver := runtime.Version()
	if v := engineversion.GoInfer(); v != "" {
		ver += " goinfer=" + v
	}
	if engine == EngineLlama {
		ver += " llama.cpp=" + llamapack.Version
	}
	return ver
}

func modelInfoOf(info infer.ModelInfo, path string, override string) ModelInfo {
	var size int64
	if st, err := os.Stat(path); err == nil {
		size = st.Size()
	}
	return ModelInfo{
		Name:         modelName(info, override),
		ID:           info.ID,
		Architecture: info.Architecture,
		SHA256:       info.SHA256,
		Quantization: info.Quantization,
		FileBytes:    size,
		FileMiB:      float64(size) / (1 << 20),
	}
}

func modelName(info infer.ModelInfo, override string) string {
	if override != "" {
		return override
	}
	if cat, err := catalog.Load(); err == nil {
		for _, m := range cat.Models {
			for _, f := range m.Files {
				if f.Role == catalog.RoleWeights && strings.EqualFold(f.SHA256, info.SHA256) {
					return m.Name
				}
			}
		}
	}
	if info.ID != "" {
		return info.ID
	}
	return "model"
}

// hostMemoryBytes reads MemTotal from /proc/meminfo; other platforms report 0.
func hostMemoryBytes() uint64 {
	data, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return 0
	}
	for _, line := range strings.Split(string(data), "\n") {
		fields := strings.Fields(line)
		if len(fields) >= 2 && fields[0] == "MemTotal:" {
			kb, err := strconv.ParseUint(fields[1], 10, 64)
			if err == nil {
				return kb << 10
			}
		}
	}
	return 0
}

func cpuModel() string {
	if data, err := os.ReadFile("/proc/cpuinfo"); err == nil {
		var hardware, processor string
		for _, line := range strings.Split(string(data), "\n") {
			key, value, ok := strings.Cut(line, ":")
			if !ok {
				continue
			}
			value = strings.TrimSpace(value)
			if value == "" {
				continue
			}
			switch strings.TrimSpace(key) {
			case "model name":
				return value
			case "Hardware":
				hardware = value
			case "Processor":
				processor = value
			}
		}
		if hardware == "" {
			hardware = processor
		}
		if hardware != "" {
			return hardware
		}
	}
	if runtime.GOOS == "darwin" {
		if out, err := exec.Command("sysctl", "-n", "machdep.cpu.brand_string").Output(); err == nil {
			if s := strings.TrimSpace(string(out)); s != "" {
				return s
			}
		}
	}
	if v := strings.TrimSpace(os.Getenv("PROCESSOR_IDENTIFIER")); v != "" {
		return v
	}
	return ""
}

// HardwareSlug builds the filename-safe label from the CPU model, engine,
// engine version and thread count.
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
	eng := "goinfer-cpu"
	if engine == EngineLlama || engine == engineNameLlama {
		eng = "llama"
	}
	ver := safeName(engineVersion)
	if ver == "" {
		ver = "unknown"
	}
	return fmt.Sprintf("%s-%s-%s-%dt", strings.Join(keep, "-"), eng, ver, threads)
}

// DefaultOutputPath returns
// eval/perf/<model>.<hardware>-<engine>-<version>-<threads>t.json.
func DefaultOutputPath(r Report) string {
	name := safeName(r.Model.Name)
	if name == "" {
		name = "model"
	}
	threads := 0
	if v, ok := r.Fingerprint.Config["threads"]; ok {
		switch n := v.(type) {
		case float64:
			threads = int(n)
		case int:
			threads = n
		}
	}
	engine := EngineCPU
	if r.Fingerprint.Engine == engineNameLlama {
		engine = EngineLlama
	}
	slug := HardwareSlug(r.Fingerprint.Hardware.CPUModel, engine, r.Fingerprint.EngineVersion, threads)
	return fmt.Sprintf("eval/perf/%s.%s.json", name, slug)
}

func safeName(s string) string {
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

// RSS readers reuse the /proc interface used by internal/bench's peak RSS
// helper; non-Linux hosts report zero and the table shows "-".

func readRSSMiB() (float64, bool, error) {
	data, err := os.ReadFile("/proc/self/statm")
	if err != nil {
		return 0, false, err
	}
	fields := strings.Fields(string(data))
	if len(fields) < 2 {
		return 0, false, errors.New("short statm")
	}
	pages, err := strconv.ParseFloat(fields[1], 64)
	if err != nil {
		return 0, false, err
	}
	return pages * float64(os.Getpagesize()) / (1 << 20), true, nil
}

func readPeakRSSMiB() (float64, bool, error) {
	data, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return 0, false, err
	}
	for _, line := range strings.Split(string(data), "\n") {
		if !strings.HasPrefix(line, "VmHWM:") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) >= 2 {
			kb, err := strconv.ParseFloat(fields[1], 64)
			if err == nil {
				return kb / 1024, true, nil
			}
		}
	}
	return 0, false, errors.New("VmHWM not found")
}
