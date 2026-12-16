package parity

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/llamapack"
)

// BaselineName selects recorded reference outputs instead of a live engine.
const BaselineName = "baseline"

// BaselineSchema identifies the recorded reference format.
const BaselineSchema = "tingly-infer/parity-baseline-v1"

// baselineTop is the number of ranked logits kept per step.
const baselineTop = 16

// baselineSamples is the number of evenly spaced logits kept per step.
const baselineSamples = 32

// Baseline is the committed set of reference outputs for a suite. Logits are
// reduced to a summary (argmax, ranked top, sum, L2 and evenly spaced samples)
// so a regression still fails without committing a full vocabulary row.
type Baseline struct {
	Schema  string                  `json:"schema"`
	Pin     string                  `json:"pin"`
	Host    string                  `json:"host"`
	Created string                  `json:"created"`
	Engine  string                  `json:"engine"`
	Cases   map[string]baselineCase `json:"cases"`
}

type baselineCase struct {
	Kind         string               `json:"kind"`
	ModelSHA256  string               `json:"model_sha256,omitempty"`
	ProjectorSHA string               `json:"projector_sha256,omitempty"`
	Prompt       []int                `json:"prompt,omitempty"`
	PromptTokens int                  `json:"prompt_tokens,omitempty"`
	Tokens       []int                `json:"tokens,omitempty"`
	Text         string               `json:"text,omitempty"`
	Finish       string               `json:"finish,omitempty"`
	Completion   int                  `json:"completion,omitempty"`
	ToolCalls    []contracts.ToolCall `json:"tool_calls,omitempty"`
	Logits       *logitSummary        `json:"logits,omitempty"`
	Vectors      [][]float64          `json:"vectors,omitempty"`
	Answer       string               `json:"answer,omitempty"`
	Reused       *baselineRun         `json:"reused,omitempty"`
	Restored     *baselineRun         `json:"restored,omitempty"`
	Base         []int                `json:"base,omitempty"`
	ScaleZero    []int                `json:"scale_zero,omitempty"`
}

type baselineRun struct {
	Tokens []int         `json:"tokens"`
	Logits *logitSummary `json:"logits,omitempty"`
}

type logitSummary struct {
	Argmax  int           `json:"argmax"`
	Top     []logitSample `json:"top"`
	Sum     float64       `json:"sum"`
	L2      float64       `json:"l2"`
	Samples []logitSample `json:"samples"`
}

type logitSample struct {
	ID    int     `json:"id"`
	Logit float64 `json:"logit"`
}

// summarizeLogits reduces one vocabulary row to the committed reference form.
func summarizeLogits(logits []float32) *logitSummary {
	if len(logits) == 0 {
		return nil
	}
	s := &logitSummary{Argmax: argmax(logits)}
	for _, v := range logits {
		f := float64(v)
		s.Sum += f
		s.L2 += f * f
	}
	s.L2 = math.Sqrt(s.L2)
	idx := make([]int, len(logits))
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(i, j int) bool {
		if logits[idx[i]] == logits[idx[j]] {
			return idx[i] < idx[j]
		}
		return logits[idx[i]] > logits[idx[j]]
	})
	for i := 0; i < min(baselineTop, len(idx)); i++ {
		s.Top = append(s.Top, logitSample{ID: idx[i], Logit: float64(logits[idx[i]])})
	}
	n := min(baselineSamples, len(logits))
	for i := 0; i < n; i++ {
		at := i * (len(logits) - 1) / max(n-1, 1)
		s.Samples = append(s.Samples, logitSample{ID: at, Logit: float64(logits[at])})
	}
	return s
}

// compareLogitSummary checks the recorded summary against a fresh row. The
// argmax and the ranked token ids must be identical; values use the suite's
// absolute plus relative tolerance.
func compareLogitSummary(stage string, got []float32, want *logitSummary, abs, rel float64) (*Divergence, vectorDiff) {
	var metrics vectorDiff
	if want == nil {
		return &Divergence{Stage: stage, Detail: "baseline has no logits summary"}, metrics
	}
	gotSummary := summarizeLogits(got)
	if gotSummary == nil {
		return &Divergence{Stage: stage, Detail: "engine returned no logits"}, metrics
	}
	if gotSummary.Argmax != want.Argmax {
		return &Divergence{Stage: stage + ".argmax", A: fmt.Sprint(gotSummary.Argmax), B: fmt.Sprint(want.Argmax)}, metrics
	}
	check := func(label string, g, w []logitSample) *Divergence {
		if len(g) != len(w) {
			return &Divergence{Stage: stage + "." + label, Detail: fmt.Sprintf("count %d != %d", len(g), len(w))}
		}
		for i := range g {
			if g[i].ID != w[i].ID {
				return &Divergence{Stage: stage + "." + label, Index: i,
					A: fmt.Sprint(g[i].ID), B: fmt.Sprint(w[i].ID), Detail: "token id differs"}
			}
			diff := math.Abs(g[i].Logit - w[i].Logit)
			scale := math.Max(math.Abs(g[i].Logit), math.Abs(w[i].Logit))
			r := diff
			if scale > 1e-6 {
				r = diff / scale
			}
			metrics.MaxAbs = math.Max(metrics.MaxAbs, diff)
			metrics.MaxRel = math.Max(metrics.MaxRel, r)
			if diff > abs+rel*scale {
				return &Divergence{Stage: stage + "." + label, Index: i,
					A: fmt.Sprintf("%d:%.6g", g[i].ID, g[i].Logit), B: fmt.Sprintf("%d:%.6g", w[i].ID, w[i].Logit),
					Detail: fmt.Sprintf("max_abs=%.3g max_rel=%.3g", metrics.MaxAbs, metrics.MaxRel),
					MaxAbs: metrics.MaxAbs, MaxRel: metrics.MaxRel}
			}
		}
		return nil
	}
	if d := check("top", gotSummary.Top, want.Top); d != nil {
		return d, metrics
	}
	if d := check("samples", gotSummary.Samples, want.Samples); d != nil {
		return d, metrics
	}
	for _, pair := range []struct {
		name      string
		got, want float64
	}{{"sum", gotSummary.Sum, want.Sum}, {"l2", gotSummary.L2, want.L2}} {
		diff := math.Abs(pair.got - pair.want)
		scale := math.Max(math.Abs(pair.got), math.Abs(pair.want))
		metrics.MaxAbs = math.Max(metrics.MaxAbs, diff)
		if scale > 0 {
			metrics.MaxRel = math.Max(metrics.MaxRel, diff/scale)
		}
		if diff > abs+rel*scale {
			return &Divergence{Stage: stage + "." + pair.name,
				A: fmt.Sprintf("%.6g", pair.got), B: fmt.Sprintf("%.6g", pair.want),
				Detail: "summary statistic differs",
				MaxAbs: metrics.MaxAbs, MaxRel: metrics.MaxRel}, metrics
		}
	}
	return nil, metrics
}

// readBaseline loads a recorded reference file.
func readBaseline(path string) (*Baseline, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var b Baseline
	if err := json.Unmarshal(data, &b); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if b.Schema != BaselineSchema {
		return nil, fmt.Errorf("%s: unsupported baseline schema %q", path, b.Schema)
	}
	if len(b.Cases) == 0 {
		return nil, fmt.Errorf("%s: baseline has no cases", path)
	}
	return &b, nil
}

// writeBaselineFile writes the reference file with a trailing newline.
func writeBaselineFile(path string, b *Baseline) error {
	data, err := json.MarshalIndent(b, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		return err
	}
	return os.WriteFile(path, data, 0644)
}

// fileSHA is the model identity recorded with each case.
func fileSHA(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// liveEngine picks the engine that is not the baseline side.
func (r Runner) liveEngine(suite *Suite) (Engine, string, error) {
	name := suite.Engines.B
	if name == BaselineName {
		name = suite.Engines.A
	}
	if name == BaselineName {
		return nil, "", errors.New("suite selects baseline for both engines")
	}
	eng, ok := r.Engines[name]
	if !ok {
		return nil, name, errors.New("unknown engine " + name)
	}
	return eng, name, nil
}

// runWriteBaseline records the live engine's output for every runnable case.
// A case whose assets are missing is skipped and left out of the file; the
// committed baseline therefore records exactly what ran on the recording host.
func (r Runner) runWriteBaseline(ctx context.Context, suite *Suite) (Report, error) {
	eng, name, err := r.liveEngine(suite)
	if err != nil {
		return Report{}, err
	}
	base := &Baseline{
		Schema: BaselineSchema, Pin: llamapack.Version,
		Host:    runtime.GOOS + "/" + runtime.GOARCH,
		Created: time.Now().UTC().Format("2006-01-02"),
		Engine:  name, Cases: map[string]baselineCase{},
	}
	rep := Report{Schema: reportSchema, Engines: suite.Engines}
	required := r.requiredSet(suite)
	for _, tc := range suite.Cases {
		row := CaseReport{Name: tc.Name, Model: tc.Model, Kind: tc.Kind}
		start := time.Now()
		options, media, reason := r.resolveCase(suite, tc)
		if reason != "" {
			row.Status, row.Reason = "skip", reason
		} else if obs, err := r.observe(ctx, eng, tc, options, media); err != nil {
			row = skippedOrFailed(row, err)
		} else {
			record := toBaselineCase(tc, obs)
			if sha, err := fileSHA(options.Path); err == nil {
				record.ModelSHA256 = sha
			}
			if options.Projector != "" {
				if sha, err := fileSHA(options.Projector); err == nil {
					record.ProjectorSHA = sha
				}
			}
			base.Cases[tc.Name] = record
			row.Status, row.Reason = "pass", "recorded"
		}
		row.DurationMS = time.Since(start).Milliseconds()
		row = tallyRow(&rep, row, required)
		rep.Cases = append(rep.Cases, row)
	}
	r.writeTable(suite, rep)
	if err := r.writeReport(rep); err != nil {
		return rep, err
	}
	if len(base.Cases) == 0 {
		return rep, errors.New("no case produced a baseline record; check the model environment variables")
	}
	return rep, writeBaselineFile(r.BaselinePath, base)
}

// runCompareBaseline runs the live engine and compares it with the recorded
// reference output for the same case. A missing record is a failure: new
// cases must be recorded explicitly.
func (r Runner) runCompareBaseline(ctx context.Context, suite *Suite) (Report, error) {
	eng, _, err := r.liveEngine(suite)
	if err != nil {
		return Report{}, err
	}
	base, err := readBaseline(r.BaselinePath)
	if err != nil {
		return Report{}, err
	}
	if r.Pin != "" && base.Pin != r.Pin {
		return Report{}, fmt.Errorf("baseline %s was recorded for %s, current pin is %s; re-record it with task parity:record", r.BaselinePath, base.Pin, r.Pin)
	}
	rep := Report{Schema: reportSchema, Engines: suite.Engines}
	required := r.requiredSet(suite)
	for _, tc := range suite.Cases {
		row := CaseReport{Name: tc.Name, Model: tc.Model, Kind: tc.Kind}
		start := time.Now()
		options, media, reason := r.resolveCase(suite, tc)
		want, recorded := base.Cases[tc.Name]
		switch {
		case reason != "":
			row.Status, row.Reason = "skip", reason
		case !recorded:
			row.Status, row.Reason = "fail", "no baseline record; re-record with -parity-write-baseline"
		default:
			if row2 := r.checkIdentity(suite, tc, options, want); row2 != nil {
				row.Status, row.Reason = "fail", *row2
			} else if obs, err := r.observe(ctx, eng, tc, options, media); err != nil {
				row = skippedOrFailed(row, err)
			} else {
				tol := suite.Tolerance
				if tc.Tolerance != nil {
					tol = tc.Tolerance.overlay(suite.Tolerance)
				}
				div, metrics := compareBaseline(tc, obs, want, tol)
				row.MaxAbs, row.MaxRel = metrics.MaxAbs, metrics.MaxRel
				if div != nil {
					row.Status, row.FirstDivergence = "fail", div
				} else {
					row.Status = "pass"
				}
			}
		}
		row.DurationMS = time.Since(start).Milliseconds()
		row = tallyRow(&rep, row, required)
		rep.Cases = append(rep.Cases, row)
	}
	r.writeTable(suite, rep)
	if r.Table != nil {
		fmt.Fprintf(r.Table, "baseline: %s (%s, recorded %s on %s)\n", r.BaselinePath, base.Pin, base.Created, base.Host)
	}
	return rep, r.writeReport(rep)
}

// checkIdentity refuses a recorded case that was made with different weights.
func (r Runner) checkIdentity(suite *Suite, tc Case, options Options, want baselineCase) *string {
	if want.ModelSHA256 != "" {
		got, err := fileSHA(options.Path)
		if err != nil {
			reason := "model digest: " + err.Error()
			return &reason
		}
		if got != want.ModelSHA256 {
			reason := "model digest differs from the recorded baseline; re-record with -parity-write-baseline"
			return &reason
		}
	}
	if want.ProjectorSHA != "" && options.Projector != "" {
		got, err := fileSHA(options.Projector)
		if err == nil && got != want.ProjectorSHA {
			reason := "projector digest differs from the recorded baseline; re-record with -parity-write-baseline"
			return &reason
		}
	}
	return nil
}

func (r Runner) requiredSet(suite *Suite) map[string]bool {
	if r.LaxRequired {
		return nil
	}
	out := make(map[string]bool, len(suite.Required))
	for _, name := range suite.Required {
		out[name] = true
	}
	return out
}

// tallyRow applies the required-case rule and updates the report counters.
func tallyRow(rep *Report, row CaseReport, required map[string]bool) CaseReport {
	if row.Status == "skip" && required[row.Name] {
		row.Status, row.Reason = "fail", "required case skipped: "+row.Reason
	}
	switch row.Status {
	case "pass":
		rep.Passed++
	case "skip":
		rep.Skipped++
	default:
		rep.Failed++
	}
	return row
}

// toBaselineCase converts one live observation into its committed form.
func toBaselineCase(tc Case, o *observation) baselineCase {
	b := baselineCase{
		Kind: tc.Kind, Prompt: o.Prompt, PromptTokens: o.PromptTokens,
		Tokens: o.Tokens, Text: o.Text, Finish: o.Finish, Completion: o.Completion,
		ToolCalls: o.ToolCalls, Answer: o.Answer, Base: o.Base, ScaleZero: o.ScaleZero,
		Logits: summarizeLogits(o.Logits),
	}
	// Call ids are generated per run and are deliberately ignored by
	// compareToolCalls. Keeping them out of the file stops a re-record from
	// churning the baseline for no behavioural reason.
	for i := range b.ToolCalls {
		b.ToolCalls[i].ID = ""
	}
	if o.Reused != nil {
		b.Reused = &baselineRun{Tokens: o.Reused.Tokens, Logits: summarizeLogits(o.Reused.Logits)}
	}
	if o.Restored != nil {
		b.Restored = &baselineRun{Tokens: o.Restored.Tokens, Logits: summarizeLogits(o.Restored.Logits)}
	}
	for _, vector := range o.Vectors {
		out := make([]float64, len(vector))
		for i, v := range vector {
			out[i] = float64(v)
		}
		b.Vectors = append(b.Vectors, out)
	}
	return b
}

// compareBaseline checks one live observation against its recorded reference.
func compareBaseline(tc Case, got *observation, want baselineCase, tol Tolerance) (*Divergence, vectorDiff) {
	var metrics vectorDiff
	switch tc.Kind {
	case "chat":
		if got.PromptTokens != want.PromptTokens {
			return &Divergence{Stage: "prompt_tokens", A: fmt.Sprint(got.PromptTokens), B: fmt.Sprint(want.PromptTokens)}, metrics
		}
		if d := compareText("text", got.Text, want.Text); d != nil {
			return d, metrics
		}
		if got.Completion != want.Completion {
			return &Divergence{Stage: "completion_tokens", A: fmt.Sprint(got.Completion), B: fmt.Sprint(want.Completion)}, metrics
		}
		if d := compareText("finish_reason", got.Finish, want.Finish); d != nil {
			return d, metrics
		}
		if d := compareToolCalls(got.ToolCalls, want.ToolCalls); d != nil {
			return d, metrics
		}
	case "completion":
		if d := compareInts("prompt_tokens", got.Prompt, want.Prompt); d != nil {
			return d, metrics
		}
		if d, m := compareLogitSummary("logits", got.Logits, want.Logits, tol.LogitAbs, tol.LogitRel); d != nil {
			return d, m
		} else {
			metrics = m
		}
		if d := compareInts("tokens", got.Tokens, want.Tokens); d != nil {
			return d, metrics
		}
		if d := compareText("text", got.Text, want.Text); d != nil {
			return d, metrics
		}
		if d, m := compareBaselineAdapter(tc, got, want); d != nil {
			return d, m
		}
	case "prefix":
		if got.Reused == nil || want.Reused == nil {
			return &Divergence{Stage: "prefix_reuse", Detail: "missing reused run"}, metrics
		}
		if d := compareInts("prefix_tokens", got.Prompt, want.Prompt); d != nil {
			return d, metrics
		}
		if d, m := compareVector("reuse_logits", got.Logits, got.Reused.Logits, tol.LogitAbs, tol.LogitRel, tol.Cosine); d != nil {
			return d, m
		}
		if d := compareInts("reuse_tokens", got.Tokens, got.Reused.Tokens); d != nil {
			return d, metrics
		}
		if d, m := compareLogitSummary("logits", got.Logits, want.Logits, tol.LogitAbs, tol.LogitRel); d != nil {
			return d, m
		} else {
			metrics = m
		}
		if d, _ := compareLogitSummary("reuse_logits", got.Reused.Logits, want.Reused.Logits, tol.LogitAbs, tol.LogitRel); d != nil {
			return d, metrics
		}
		if d := compareInts("tokens", got.Tokens, want.Tokens); d != nil {
			return d, metrics
		}
		if d := compareInts("reuse_tokens", got.Tokens, want.Reused.Tokens); d != nil {
			return d, metrics
		}
	case "offload":
		if got.Restored == nil || want.Restored == nil {
			return &Divergence{Stage: "offload_restore", Detail: "missing restored run"}, metrics
		}
		if d := compareInts("prefix_tokens", got.Prompt, want.Prompt); d != nil {
			return d, metrics
		}
		if d, m := compareVector("restored_logits", got.Logits, got.Restored.Logits, tol.LogitAbs, tol.LogitRel, tol.Cosine); d != nil {
			return d, m
		}
		if d := compareInts("restored_tokens", got.Tokens, got.Restored.Tokens); d != nil {
			return d, metrics
		}
		if d, m := compareLogitSummary("restored_logits", got.Restored.Logits, want.Restored.Logits, tol.LogitAbs, tol.LogitRel); d != nil {
			return d, m
		} else {
			metrics = m
		}
		if d := compareInts("tokens", got.Tokens, want.Tokens); d != nil {
			return d, metrics
		}
		if d := compareInts("restored_tokens", got.Restored.Tokens, want.Restored.Tokens); d != nil {
			return d, metrics
		}
	case "embed":
		if len(got.Vectors) != len(want.Vectors) {
			return &Divergence{Stage: "embedding_count", Detail: fmt.Sprintf("%d != %d", len(got.Vectors), len(want.Vectors))}, metrics
		}
		for i := range got.Vectors {
			d, m := compareEmbedding(fmt.Sprintf("embedding[%d]", i), got.Vectors[i], want.Vectors[i], tol)
			if d != nil {
				return d, m
			}
			metrics = m
		}
	case "media":
		if d := compareText("answer", got.Answer, want.Answer); d != nil {
			return d, metrics
		}
	}
	return nil, metrics
}

// compareBaselineAdapter verifies the recorded adapter runs and the internal
// invariants that do not need a second live engine.
func compareBaselineAdapter(tc Case, got *observation, want baselineCase) (*Divergence, vectorDiff) {
	var metrics vectorDiff
	if len(tc.Adapters) == 0 {
		return nil, metrics
	}
	if tc.RequireEffect {
		if equalInts(got.Tokens, got.Base) || equalInts(want.Tokens, want.Base) {
			return &Divergence{Stage: "adapter_effect", Detail: "adapted run matches the unadapted run"}, metrics
		}
	}
	if tc.VerifyScaleZero {
		if got.ScaleZero == nil || want.ScaleZero == nil || got.Base == nil || want.Base == nil {
			return &Divergence{Stage: "adapter_scale_zero", Detail: "missing scale-zero run"}, metrics
		}
		if d := compareInts("adapter_scale_zero[base]", got.Base, got.ScaleZero); d != nil {
			return d, metrics
		}
		if d := compareInts("adapter_scale_zero[baseline]", want.Base, want.ScaleZero); d != nil {
			return d, metrics
		}
		if d := compareInts("adapter_scale_zero", got.ScaleZero, want.ScaleZero); d != nil {
			return d, metrics
		}
	}
	return nil, metrics
}

// compareEmbedding checks one live vector against its recorded counterpart.
func compareEmbedding(stage string, got []float32, want []float64, tol Tolerance) (*Divergence, vectorDiff) {
	d := vectorDiff{FirstIndex: -1}
	if len(got) != len(want) {
		return &Divergence{Stage: stage, Detail: fmt.Sprintf("length %d != %d", len(got), len(want))}, d
	}
	var dot, na, nb float64
	ok := true
	for i, x := range got {
		fx, fy := float64(x), want[i]
		scale := math.Max(math.Abs(fx), math.Abs(fy))
		diff := math.Abs(fx - fy)
		r := diff
		if scale > 1e-6 {
			r = diff / scale
		}
		d.MaxAbs = math.Max(d.MaxAbs, diff)
		d.MaxRel = math.Max(d.MaxRel, r)
		if diff > tol.EmbeddingAbs+tol.EmbeddingRel*scale && ok {
			d.FirstIndex, ok = i, false
		}
		dot += fx * fy
		na += fx * fx
		nb += fy * fy
	}
	if na > 0 && nb > 0 {
		d.Cosine = dot / (math.Sqrt(na) * math.Sqrt(nb))
	}
	if ok && d.Cosine >= tol.EmbeddingCosine {
		return nil, d
	}
	div := &Divergence{Stage: stage, Index: d.FirstIndex,
		Detail: fmt.Sprintf("max_abs=%.3g max_rel=%.3g cosine=%.7f", d.MaxAbs, d.MaxRel, d.Cosine),
		MaxAbs: d.MaxAbs, MaxRel: d.MaxRel, Cosine: d.Cosine}
	return div, d
}
