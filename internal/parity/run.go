package parity

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"text/tabwriter"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
)

const reportSchema = "tingly-infer/parity-report-v1"

// Runner executes one suite. Table receives the human-readable table, Report
// receives JSON unless ReportPath names a file.
type Runner struct {
	Engines    map[string]Engine
	Library    string
	Table      io.Writer
	Report     io.Writer
	ReportPath string
	// BaselinePath names the committed reference outputs. A suite that selects
	// the "baseline" engine compares its live engine against this file.
	BaselinePath string
	// WriteBaseline records the suite's live engine into BaselinePath instead
	// of comparing. Re-recording is an explicit, reviewed operation.
	WriteBaseline bool
	// LaxRequired keeps a required-case skip as a skip. The upgrade gate uses
	// it so a host missing an optional checkpoint can still verify the models
	// it has; the repository gate keeps the strict default.
	LaxRequired bool
	// Pin, when set, requires the recorded baseline to name the same llama.cpp
	// pin. The repository gate sets it; the upgrade gate leaves it empty
	// because its candidate intentionally differs from the recorded pin.
	Pin string
}

// Report is the machine-readable result of one run.
type Report struct {
	Schema  string       `json:"schema"`
	Engines EnginePair   `json:"engines"`
	Cases   []CaseReport `json:"cases"`
	Passed  int          `json:"passed"`
	Failed  int          `json:"failed"`
	Skipped int          `json:"skipped"`
}

// CaseReport is one case's verdict and first divergence.
type CaseReport struct {
	Name            string      `json:"name"`
	Model           string      `json:"model"`
	Kind            string      `json:"kind"`
	Status          string      `json:"status"` // pass, fail, skip
	Reason          string      `json:"reason,omitempty"`
	FirstDivergence *Divergence `json:"first_divergence,omitempty"`
	DurationMS      int64       `json:"duration_ms"`
	MaxAbs          float64     `json:"max_abs,omitempty"`
	MaxRel          float64     `json:"max_rel,omitempty"`
	Cosine          float64     `json:"cosine,omitempty"`
}

// OK reports whether every executed case passed.
func (r Report) OK() bool { return r.Failed == 0 }

type skipError struct{ reason string }

func (e *skipError) Error() string { return e.reason }

// observation is everything one engine produced for one case.
type observation struct {
	Prompt       []int
	PromptTokens int
	Tokens       []int
	Text         string
	Finish       string
	Completion   int
	ToolCalls    []contracts.ToolCall
	Logits       []float32
	Vectors      [][]float32
	Answer       string
	Reused       *sequenceRun
	Restored     *sequenceRun
	Base         []int
	ScaleZero    []int
}

type sequenceRun struct {
	Tokens []int
	Logits []float32
}

// RunFile loads and runs a suite, then writes the table and JSON report.
func (r Runner) RunFile(ctx context.Context, path string) (Report, error) {
	suite, err := Load(path)
	if err != nil {
		return Report{}, err
	}
	return r.Run(ctx, suite)
}

// Run executes every case and writes the table and report.
func (r Runner) Run(ctx context.Context, suite *Suite) (Report, error) {
	if r.WriteBaseline {
		return r.runWriteBaseline(ctx, suite)
	}
	if suite.Engines.A == BaselineName || suite.Engines.B == BaselineName {
		return r.runCompareBaseline(ctx, suite)
	}
	rep := Report{Schema: reportSchema, Engines: suite.Engines}
	required := make(map[string]bool, len(suite.Required))
	for _, name := range suite.Required {
		required[name] = true
	}
	for _, tc := range suite.Cases {
		row := r.runCase(ctx, suite, tc)
		if row.Status == "skip" && required[row.Name] {
			// A required case that stops running is a gate failure, not a
			// known-missing surface.
			row.Status, row.Reason = "fail", "required case skipped: "+row.Reason
		}
		rep.Cases = append(rep.Cases, row)
		switch row.Status {
		case "pass":
			rep.Passed++
		case "skip":
			rep.Skipped++
		default:
			rep.Failed++
		}
	}
	r.writeTable(suite, rep)
	return rep, r.writeReport(rep)
}

func (r Runner) runCase(ctx context.Context, suite *Suite, tc Case) (row CaseReport) {
	start := time.Now()
	defer func() { row.DurationMS = time.Since(start).Milliseconds() }()
	row = CaseReport{Name: tc.Name, Model: tc.Model, Kind: tc.Kind}

	engA, ok := r.Engines[suite.Engines.A]
	if !ok {
		row.Status, row.Reason = "fail", "unknown engine "+suite.Engines.A
		return row
	}
	engB, ok := r.Engines[suite.Engines.B]
	if !ok {
		row.Status, row.Reason = "fail", "unknown engine "+suite.Engines.B
		return row
	}
	options, media, reason := r.resolveCase(suite, tc)
	if reason != "" {
		row.Status, row.Reason = "skip", reason
		return row
	}

	tol := suite.Tolerance
	if tc.Tolerance != nil {
		tol = tc.Tolerance.overlay(suite.Tolerance)
	}

	a, err := r.observe(ctx, engA, tc, options, media)
	if err != nil {
		return skippedOrFailed(row, err)
	}
	b, err := r.observe(ctx, engB, tc, options, media)
	if err != nil {
		return skippedOrFailed(row, err)
	}
	div, metrics := compareCase(tc, a, b, tol, engA.Name(), engB.Name())
	row.MaxAbs, row.MaxRel, row.Cosine = metrics.MaxAbs, metrics.MaxRel, metrics.Cosine
	if div != nil {
		row.Status, row.FirstDivergence = "fail", div
		return row
	}
	row.Status = "pass"
	return row
}

func skippedOrFailed(row CaseReport, err error) CaseReport {
	var skip *skipError
	switch {
	case errors.As(err, &skip):
		row.Status, row.Reason = "skip", skip.reason
	case errors.Is(err, ErrUnsupported):
		row.Status, row.Reason = "skip", err.Error()
	default:
		row.Status, row.Reason = "fail", err.Error()
	}
	return row
}

// resolveCase turns a suite case into engine options and media paths. A
// non-empty reason means an asset is missing on this host and the case is a
// skip, not a failure.
func (r Runner) resolveCase(suite *Suite, tc Case) (Options, []string, string) {
	model := suite.Models[tc.Model]
	path, reason := suite.resolve(model.Path)
	if reason != "" {
		return Options{}, nil, "model " + tc.Model + ": " + reason
	}
	options := Options{
		Path: path, Library: r.Library, Context: contextFor(model), Threads: model.Threads,
		KVType: tc.KVType, Embeddings: model.Embeddings, Encoder: model.Encoder,
	}
	// Only media cases need the projector. Passing it for a text case on a
	// vision checkpoint would make an engine reject a workload it can serve.
	if tc.Kind == "media" {
		if model.Projector == "" {
			return Options{}, nil, "model " + tc.Model + " has no projector"
		}
		projector, reason := suite.resolve(model.Projector)
		if reason != "" {
			return Options{}, nil, "projector: " + reason
		}
		options.Projector = projector
	}
	if len(tc.Adapters) > 0 {
		adapters := make([]Adapter, len(tc.Adapters))
		for i, a := range tc.Adapters {
			p, reason := suite.resolve(a.Path)
			if reason != "" {
				return Options{}, nil, "adapter " + a.Path + ": " + reason
			}
			adapters[i] = Adapter{Path: p, Scale: a.Scale}
		}
		options.Adapters = adapters
	}
	var media []string
	for _, m := range tc.Media {
		p, reason := suite.resolve(m)
		if reason != "" {
			return Options{}, nil, "media " + m + ": " + reason
		}
		media = append(media, p)
	}
	return options, media, ""
}

func contextFor(m ModelSpec) int {
	if m.Context > 0 {
		return m.Context
	}
	return 2048
}

// observe opens the engine and records one case's output.
func (r Runner) observe(ctx context.Context, eng Engine, tc Case, options Options, media []string) (*observation, error) {
	model, err := eng.Open(options)
	if err != nil {
		return nil, fmt.Errorf("%s open: %w", eng.Name(), err)
	}
	defer model.Close()

	out := &observation{}
	switch tc.Kind {
	case "chat":
		if err := runChat(ctx, model, tc, out); err != nil {
			return nil, err
		}
	case "completion":
		run, err := runCompletion(ctx, model, tc)
		if err != nil {
			return nil, err
		}
		out.Prompt, out.Tokens, out.Text, out.Logits = run.Prompt, run.Tokens, run.Text, run.Logits
		if len(options.Adapters) > 0 {
			// The adapted model is already open; reopen the same checkpoint
			// without an adapter to measure the adapter's effect.
			baseModel, err := eng.Open(withAdapters(options, nil))
			if err != nil {
				return nil, fmt.Errorf("%s open (unadapted): %w", eng.Name(), err)
			}
			base, err := runCompletion(ctx, baseModel, tc)
			closeErr := baseModel.Close()
			if err != nil {
				return nil, fmt.Errorf("unadapted run: %w", err)
			}
			if closeErr != nil {
				return nil, closeErr
			}
			out.Base = base.Tokens
			if tc.VerifyScaleZero {
				zero := zeros(options.Adapters)
				zeroModel, err := eng.Open(withAdapters(options, zero))
				if err != nil {
					return nil, fmt.Errorf("%s open (scale zero): %w", eng.Name(), err)
				}
				run, err := runCompletion(ctx, zeroModel, tc)
				closeErr := zeroModel.Close()
				if err != nil {
					return nil, fmt.Errorf("scale-zero run: %w", err)
				}
				if closeErr != nil {
					return nil, closeErr
				}
				out.ScaleZero = run.Tokens
			}
		}
	case "prefix":
		if err := runPrefix(ctx, model, tc, out); err != nil {
			return nil, err
		}
	case "offload":
		if err := runOffload(ctx, model, tc, out); err != nil {
			return nil, err
		}
	case "embed":
		vectors, err := model.Embed(ctx, tc.Texts)
		if err != nil {
			return nil, err
		}
		out.Vectors = vectors
	case "media":
		mm, ok := model.(MediaModel)
		if !ok {
			return nil, fmt.Errorf("%w: engine has no media surface", ErrUnsupported)
		}
		answer, err := mm.Answer(ctx, tc.Prompt, media, tc.MaxTokens)
		if err != nil {
			return nil, err
		}
		out.Answer = answer
	default:
		return nil, fmt.Errorf("unknown kind %q", tc.Kind)
	}
	return out, nil
}

func zeros(in []Adapter) []Adapter {
	out := make([]Adapter, len(in))
	for i, a := range in {
		out[i] = Adapter{Path: a.Path, Scale: 0}
	}
	return out
}

func withAdapters(o Options, adapters []Adapter) Options {
	o.Adapters = adapters
	return o
}

func runChat(ctx context.Context, model Model, tc Case, out *observation) error {
	opt := contracts.ChatOptions{MaxTokens: tc.MaxTokens, Temperature: 0, TopP: 1, EnableThinking: tc.Thinking}
	for _, t := range tc.Tools {
		converted, err := t.contract()
		if err != nil {
			return err
		}
		opt.Tools = append(opt.Tools, converted)
	}
	if tc.ToolChoice != nil {
		raw, err := json.Marshal(tc.ToolChoice)
		if err != nil {
			return err
		}
		opt.ToolChoice = raw
	}
	messages := make([]contracts.Message, len(tc.Messages))
	for i, m := range tc.Messages {
		messages[i] = m.contract()
	}
	res, err := model.Chat(ctx, messages, opt, nil)
	if err != nil {
		return err
	}
	out.Text, out.Finish, out.Completion = res.Text, res.FinishReason, res.CompletionTokens
	out.PromptTokens, out.ToolCalls = res.PromptTokens, res.ToolCalls
	return nil
}

type completionRun struct {
	Prompt []int
	Tokens []int
	Text   string
	Logits []float32
}

func runCompletion(ctx context.Context, model Model, tc Case) (completionRun, error) {
	addBOS := tc.AddBOS == nil || *tc.AddBOS
	ids, err := model.Tokenize(tc.Prompt, addBOS, false)
	if err != nil {
		return completionRun{}, err
	}
	if len(ids) == 0 {
		return completionRun{}, errors.New("prompt tokenized to no tokens")
	}
	session, err := model.NewSession()
	if err != nil {
		return completionRun{}, err
	}
	defer session.Close()
	if err := session.Prefill(ids); err != nil {
		return completionRun{}, err
	}
	out := completionRun{Prompt: ids}
	out.Tokens, out.Logits, err = greedy(ctx, model, session, tc.MaxTokens)
	if err != nil {
		return completionRun{}, err
	}
	out.Text, err = model.Detokenize(out.Tokens)
	return out, err
}

func runPrefix(ctx context.Context, model Model, tc Case, out *observation) error {
	addBOS := tc.AddBOS == nil || *tc.AddBOS
	tokens, err := model.Tokenize(tc.Prompt, addBOS, false)
	if err != nil {
		return err
	}
	prefix, err := model.Tokenize(tc.ReusePrefix, addBOS, false)
	if err != nil {
		return err
	}
	if len(prefix) == 0 || len(prefix) >= len(tokens) {
		return fmt.Errorf("reuse_prefix must tokenize shorter than prompt (%d vs %d tokens)", len(prefix), len(tokens))
	}
	// Use the prompt's own first tokens as the cached prefix. Tokenizing
	// reuse_prefix separately only chooses how far back the cache rewinds;
	// BPE boundaries make an exact string-prefix token comparison unreliable.
	prefix = tokens[:len(prefix)]
	session, err := model.NewSession()
	if err != nil {
		return err
	}
	defer session.Close()
	if err := session.Prefill(tokens); err != nil {
		return err
	}
	freshTokens, freshLogits, err := greedy(ctx, model, session, tc.MaxTokens)
	if err != nil {
		return err
	}
	reused, err := model.NewSession()
	if err != nil {
		return err
	}
	defer reused.Close()
	// Populate the cache with the full prompt, then drop everything after the
	// reused prefix and replay the tail. This exercises the real KV removal
	// path rather than a truncation with nothing to remove.
	if err := reused.Prefill(tokens); err != nil {
		return err
	}
	if err := reused.Truncate(len(prefix)); err != nil {
		return err
	}
	if reused.Position() != len(prefix) {
		return fmt.Errorf("truncate left position %d, want %d", reused.Position(), len(prefix))
	}
	if err := reused.Prefill(tokens[len(prefix):]); err != nil {
		return err
	}
	reuseTokens, reuseLogits, err := greedy(ctx, model, reused, tc.MaxTokens)
	if err != nil {
		return err
	}
	out.Prompt = tokens
	out.Tokens, out.Logits = freshTokens, freshLogits
	out.Reused = &sequenceRun{Tokens: reuseTokens, Logits: reuseLogits}
	return nil
}

// runOffload copies a prefilled prefix out of one session, closes it like an
// evicted cache entry, restores the payload into a fresh session and replays
// the tail. The result must match a fresh full prefill: the restore path may
// not change the logits.
func runOffload(ctx context.Context, model Model, tc Case, out *observation) error {
	tokens, err := model.Tokenize(tc.Prompt, tc.AddBOS == nil || *tc.AddBOS, false)
	if err != nil {
		return err
	}
	prefix, err := model.Tokenize(tc.ReusePrefix, tc.AddBOS == nil || *tc.AddBOS, false)
	if err != nil {
		return err
	}
	if len(prefix) == 0 || len(prefix) >= len(tokens) {
		return fmt.Errorf("reuse_prefix must tokenize shorter than prompt (%d vs %d tokens)", len(prefix), len(tokens))
	}
	// Use the prompt's own first tokens as the cached prefix, as runPrefix
	// does: BPE boundaries make a separately tokenized string unreliable.
	prefix = tokens[:len(prefix)]
	fresh, err := model.NewSession()
	if err != nil {
		return err
	}
	defer fresh.Close()
	if err := fresh.Prefill(tokens); err != nil {
		return err
	}
	freshTokens, freshLogits, err := greedy(ctx, model, fresh, tc.MaxTokens)
	if err != nil {
		return err
	}
	source, err := model.NewSession()
	if err != nil {
		return err
	}
	if err := source.Prefill(prefix); err != nil {
		source.Close()
		return err
	}
	offloader, ok := source.(OffloadSession)
	if !ok {
		source.Close()
		return fmt.Errorf("%w: engine has no offload surface", ErrUnsupported)
	}
	data, err := offloader.Save()
	if err != nil {
		source.Close()
		return fmt.Errorf("save sequence state: %w", err)
	}
	// Drop the source context before restoring: nothing but the payload may
	// carry the prefix into the second session.
	if err := source.Close(); err != nil {
		return err
	}
	if len(data) == 0 {
		return errors.New("engine saved an empty sequence state")
	}
	restored, err := model.NewSession()
	if err != nil {
		return err
	}
	defer restored.Close()
	loader, ok := restored.(OffloadSession)
	if !ok {
		return fmt.Errorf("%w: engine has no offload surface", ErrUnsupported)
	}
	if err := loader.Restore(data); err != nil {
		return fmt.Errorf("restore sequence state: %w", err)
	}
	if got := restored.Position(); got != len(prefix) {
		return fmt.Errorf("restored position %d, want %d", got, len(prefix))
	}
	if err := restored.Prefill(tokens[len(prefix):]); err != nil {
		return err
	}
	restoredTokens, restoredLogits, err := greedy(ctx, model, restored, tc.MaxTokens)
	if err != nil {
		return err
	}
	out.Prompt = tokens
	out.Tokens, out.Logits = freshTokens, freshLogits
	out.Restored = &sequenceRun{Tokens: restoredTokens, Logits: restoredLogits}
	return nil
}

func greedy(ctx context.Context, model Model, session Session, limit int) ([]int, []float32, error) {
	logits, err := session.Logits()
	if err != nil {
		return nil, nil, err
	}
	if len(logits) == 0 {
		return nil, nil, errors.New("session returned no logits")
	}
	var tokens []int
	for len(tokens) < limit {
		if err := ctx.Err(); err != nil {
			return nil, nil, err
		}
		id := argmax(logits)
		if model.IsEOG(id) {
			break
		}
		tokens = append(tokens, id)
		if len(tokens) == limit {
			break
		}
		if err := session.Decode(id); err != nil {
			return nil, nil, err
		}
		if logits, err = session.Logits(); err != nil {
			return nil, nil, err
		}
		if len(logits) == 0 {
			return nil, nil, errors.New("session returned no logits")
		}
	}
	return tokens, logits, nil
}

// argmax returns the lowest token id on ties, so two engines agree even if
// their logit rows have equal maxima.
func argmax(logits []float32) int {
	best := 0
	for i := 1; i < len(logits); i++ {
		if logits[i] > logits[best] {
			best = i
		}
	}
	return best
}

// compareCase returns the first divergence and the numeric summary. A nil
// divergence means the case passed.
func compareCase(tc Case, a, b *observation, tol Tolerance, nameA, nameB string) (*Divergence, vectorDiff) {
	var metrics vectorDiff
	switch tc.Kind {
	case "chat":
		if a.PromptTokens != b.PromptTokens {
			return &Divergence{Stage: "prompt_tokens", A: fmt.Sprint(a.PromptTokens), B: fmt.Sprint(b.PromptTokens)}, metrics
		}
		if d := compareText("text", a.Text, b.Text); d != nil {
			return d, metrics
		}
		if a.Completion != b.Completion {
			return &Divergence{Stage: "completion_tokens", A: fmt.Sprint(a.Completion), B: fmt.Sprint(b.Completion)}, metrics
		}
		if d := compareText("finish_reason", a.Finish, b.Finish); d != nil {
			return d, metrics
		}
		if d := compareToolCalls(a.ToolCalls, b.ToolCalls); d != nil {
			return d, metrics
		}
	case "completion":
		if d := compareInts("prompt_tokens", a.Prompt, b.Prompt); d != nil {
			return d, metrics
		}
		if d, m := compareVector("logits", a.Logits, b.Logits, tol.LogitAbs, tol.LogitRel, tol.Cosine); d != nil {
			return d, m
		}
		metrics = compareSummary(a.Logits, b.Logits, tol)
		if d := compareInts("tokens", a.Tokens, b.Tokens); d != nil {
			return d, metrics
		}
		if d := compareText("text", a.Text, b.Text); d != nil {
			return d, metrics
		}
		if d, m := compareAdapter(tc, a, b); d != nil {
			return d, m
		}
	case "prefix":
		if a.Reused == nil || b.Reused == nil {
			return &Divergence{Stage: "prefix_reuse", Detail: "engine returned no reused run"}, metrics
		}
		if d := compareInts("prefix_tokens", a.Prompt, b.Prompt); d != nil {
			return d, metrics
		}
		// KV truncation must not change the result inside either engine.
		if d, m := compareVector("reuse_logits["+nameA+"]", a.Logits, a.Reused.Logits, tol.LogitAbs, tol.LogitRel, tol.Cosine); d != nil {
			return d, m
		}
		if d := compareInts("reuse_tokens["+nameA+"]", a.Tokens, a.Reused.Tokens); d != nil {
			return d, metrics
		}
		if d, m := compareVector("reuse_logits["+nameB+"]", b.Logits, b.Reused.Logits, tol.LogitAbs, tol.LogitRel, tol.Cosine); d != nil {
			return d, m
		}
		if d := compareInts("reuse_tokens["+nameB+"]", b.Tokens, b.Reused.Tokens); d != nil {
			return d, metrics
		}
		if d, m := compareVector("logits", a.Logits, b.Logits, tol.LogitAbs, tol.LogitRel, tol.Cosine); d != nil {
			return d, m
		}
		if d, m := compareVector("reuse_cross_logits", a.Reused.Logits, b.Reused.Logits, tol.LogitAbs, tol.LogitRel, tol.Cosine); d != nil {
			return d, m
		}
		metrics = compareSummary(a.Logits, b.Logits, tol)
		if d := compareInts("tokens", a.Tokens, b.Tokens); d != nil {
			return d, metrics
		}
		if d := compareInts("reuse_tokens", a.Reused.Tokens, b.Reused.Tokens); d != nil {
			return d, metrics
		}
	case "offload":
		if a.Restored == nil || b.Restored == nil {
			return &Divergence{Stage: "offload_restore", Detail: "engine returned no restored run"}, metrics
		}
		if d := compareInts("prefix_tokens", a.Prompt, b.Prompt); d != nil {
			return d, metrics
		}
		// Restoring must not change the result inside either engine.
		if d, m := compareVector("restored_logits["+nameA+"]", a.Logits, a.Restored.Logits, tol.LogitAbs, tol.LogitRel, tol.Cosine); d != nil {
			return d, m
		}
		if d := compareInts("restored_tokens["+nameA+"]", a.Tokens, a.Restored.Tokens); d != nil {
			return d, metrics
		}
		if d, m := compareVector("restored_logits["+nameB+"]", b.Logits, b.Restored.Logits, tol.LogitAbs, tol.LogitRel, tol.Cosine); d != nil {
			return d, m
		}
		if d := compareInts("restored_tokens["+nameB+"]", b.Tokens, b.Restored.Tokens); d != nil {
			return d, metrics
		}
		// The migration gate for offload: both bindings must reproduce the
		// same logits from the restored state, bit for bit.
		if d, m := compareExact("restored_cross_logits", a.Restored.Logits, b.Restored.Logits); d != nil {
			return d, m
		}
		if d, m := compareVector("logits", a.Logits, b.Logits, tol.LogitAbs, tol.LogitRel, tol.Cosine); d != nil {
			return d, m
		}
		metrics = compareSummary(a.Restored.Logits, b.Restored.Logits, tol)
		if d := compareInts("tokens", a.Tokens, b.Tokens); d != nil {
			return d, metrics
		}
		if d := compareInts("restored_tokens", a.Restored.Tokens, b.Restored.Tokens); d != nil {
			return d, metrics
		}
	case "embed":
		if len(a.Vectors) != len(b.Vectors) {
			return &Divergence{Stage: "embedding_count", Detail: fmt.Sprintf("%d != %d", len(a.Vectors), len(b.Vectors))}, metrics
		}
		for i := range a.Vectors {
			if d, m := compareVector(fmt.Sprintf("embedding[%d]", i), a.Vectors[i], b.Vectors[i], tol.EmbeddingAbs, tol.EmbeddingRel, tol.EmbeddingCosine); d != nil {
				return d, m
			}
			metrics = compareSummary(a.Vectors[i], b.Vectors[i], tol)
		}
	case "media":
		// Two empty answers compare equal, which would let a broken media
		// path pass every case: the model produced no token at all.
		if strings.TrimSpace(a.Answer) == "" && strings.TrimSpace(b.Answer) == "" {
			return &Divergence{Stage: "answer", Detail: "both engines returned an empty answer"}, metrics
		}
		if d := compareText("answer", a.Answer, b.Answer); d != nil {
			return d, metrics
		}
	}
	return nil, metrics
}

// compareAdapter verifies the adapted runs against each other and checks that
// the adapter pipeline is internally consistent within each engine.
func compareAdapter(tc Case, a, b *observation) (*Divergence, vectorDiff) {
	var metrics vectorDiff
	if len(tc.Adapters) == 0 {
		return nil, metrics
	}
	if d := compareInts("adapter_tokens", a.Tokens, b.Tokens); d != nil {
		return d, metrics
	}
	if tc.RequireEffect {
		if equalInts(a.Tokens, a.Base) || equalInts(b.Tokens, b.Base) {
			return &Divergence{Stage: "adapter_effect", Detail: "adapted run matches the unadapted run"}, metrics
		}
	}
	if tc.VerifyScaleZero {
		if a.ScaleZero == nil || b.ScaleZero == nil {
			return &Divergence{Stage: "adapter_scale_zero", Detail: "engine returned no scale-zero run"}, metrics
		}
		if d := compareInts("adapter_scale_zero["+tc.Model+"]", a.Base, a.ScaleZero); d != nil {
			return d, metrics
		}
		if d := compareInts("adapter_scale_zero["+tc.Model+"]", b.Base, b.ScaleZero); d != nil {
			return d, metrics
		}
	}
	return nil, metrics
}

func equalInts(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// compareToolCalls ignores IDs, which callers generate, but requires the same
// call count, function names and arguments.
func compareToolCalls(a, b []contracts.ToolCall) *Divergence {
	if len(a) != len(b) {
		return &Divergence{Stage: "tool_calls", Detail: fmt.Sprintf("count %d != %d", len(a), len(b))}
	}
	for i := range a {
		if a[i].Type != b[i].Type || a[i].Function.Name != b[i].Function.Name {
			return &Divergence{Stage: "tool_calls", Index: i,
				A: a[i].Function.Name, B: b[i].Function.Name, Detail: "function name differs"}
		}
		if a[i].Function.Arguments != b[i].Function.Arguments {
			return &Divergence{Stage: "tool_calls", Index: i,
				A: a[i].Function.Arguments, B: b[i].Function.Arguments, Detail: "arguments differ"}
		}
	}
	return nil
}

func compareSummary(a, b []float32, tol Tolerance) vectorDiff {
	d, _ := compareVectors(a, b, tol.LogitAbs, tol.LogitRel, tol.Cosine)
	return d
}

// writeTable prints one row per case. The first divergence is the only detail
// needed to start debugging.
func (r Runner) writeTable(suite *Suite, rep Report) {
	if r.Table == nil {
		return
	}
	w := tabwriter.NewWriter(r.Table, 0, 4, 2, ' ', 0)
	fmt.Fprintf(w, "CASE\tMODEL\tKIND\tRESULT\tDETAIL\n")
	for _, c := range rep.Cases {
		detail := ""
		switch c.Status {
		case "fail":
			if c.FirstDivergence != nil {
				detail = c.FirstDivergence.Error()
			} else {
				detail = c.Reason
			}
		case "skip":
			detail = c.Reason
		case "pass":
			if c.MaxAbs > 0 || c.Cosine != 0 {
				detail = fmt.Sprintf("max_abs=%.3g cosine=%.7f", c.MaxAbs, c.Cosine)
			}
		}
		fmt.Fprintf(w, "%s\t%s\t%s\t%s\t%s\n", c.Name, c.Model, c.Kind, strings.ToUpper(c.Status), detail)
	}
	fmt.Fprintf(w, "\t\t\t\t%d passed, %d failed, %d skipped (%s vs %s)\n",
		rep.Passed, rep.Failed, rep.Skipped, suite.Engines.A, suite.Engines.B)
	w.Flush()
	for _, c := range rep.Cases {
		if c.Status == "skip" {
			fmt.Fprintf(r.Table, "skip %s: %s\n", c.Name, c.Reason)
		}
	}
}

func (r Runner) writeReport(rep Report) error {
	if r.ReportPath != "" {
		dir := filepath.Dir(r.ReportPath)
		if dir != "." {
			if err := os.MkdirAll(dir, 0o755); err != nil {
				return err
			}
		}
		data, err := json.MarshalIndent(rep, "", "  ")
		if err != nil {
			return err
		}
		data = append(data, '\n')
		return os.WriteFile(r.ReportPath, data, 0o644)
	}
	if r.Report == nil {
		return nil
	}
	enc := json.NewEncoder(r.Report)
	enc.SetIndent("", "  ")
	return enc.Encode(rep)
}

// EngineNames lists the registered engines in stable order for diagnostics.
func EngineNames(engines map[string]Engine) []string {
	names := make([]string, 0, len(engines))
	for name := range engines {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}
