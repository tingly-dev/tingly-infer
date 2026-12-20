// Command bench measures and compares tokenizer implementations on one GGUF
// checkpoint and the fixed corpus in benchmark/tokenizer/corpus.json.
//
// It measures the self-owned pure-Go tokenizer package (tokenizer), the legacy
// goinfer/tokenizer package from the existing module, llama.cpp's native
// tokenize/detokenize surface through the public llama binding, and optionally
// Hugging Face tokenizers through the Python measurement script in
// script/tokenizer/bench_hf.py. Each backend runs in its own child process so
// peak RSS, timings and native logging do not mix between implementations.
//
// The report is self-describing (schema tingly-infer/tokenizer-bench-v1 with
// the shared internal/artifact fingerprint) and is written to the versioned
// eval/perf/<model>.<hardware>-tokenizer-<version>-<threads>t.json path unless
// -out overrides it. -out - prints the JSON report to stdout instead.
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"text/tabwriter"
	"time"

	infer "github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/catalog"
	"github.com/tingly-dev/tingly-infer/internal/artifact"
	"github.com/tingly-dev/tingly-infer/internal/engineversion"
	"github.com/tingly-dev/tingly-infer/internal/llamapack"
	"github.com/tingly-dev/tingly-infer/internal/tokenizerbench"
	"github.com/tingly-dev/tingly-infer/llama"
	"github.com/tingly-dev/tingly-infer/tokenizer"
	gtok "github.com/townsendmerino/goinfer/tokenizer"
)

type childConfig struct {
	Backend  string `json:"backend"`
	Model    string `json:"model"`
	Library  string `json:"library,omitempty"`
	Corpus   string `json:"corpus"`
	Warmups  int    `json:"warmups"`
	Reps     int    `json:"reps"`
	TargetNs int64  `json:"target_ns"`
	MaxOps   int    `json:"max_ops"`
	Threads  int    `json:"threads"`
}

type expectedCase struct {
	flat     []int
	segments []int
	flatDec  string
	segDec   string
}

func main() {
	if err := run(os.Args[1:], os.Stdout, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, "tokenizer-bench: "+err.Error())
		os.Exit(1)
	}
}

func run(args []string, stdout, stderr io.Writer) error {
	var (
		modelFlag    = flag.String("model", envOr("TINGLY_QWEN", ".local/qwen.gguf"), "GGUF checkpoint whose embedded tokenizer is benchmarked")
		modelName    = flag.String("model-name", "", "model name recorded in the report (default: catalog name or model id)")
		corpusFlag   = flag.String("corpus", "benchmark/tokenizer/corpus.json", "fixed benchmark corpus JSON")
		libFlag      = flag.String("lib", envOr("INFER_LIB", "auto"), "llama.cpp library directory, auto (YZMA_LIB or lib/<version>/<target>), or none")
		backendsFlag = flag.String("backends", "tokenizer,goinfer,llama,hf-tokenizers", "comma-separated backends: tokenizer, goinfer, llama, hf-tokenizers")
		hfTokenFlag  = flag.String("hf-model", "", "path to the model's tokenizer.json for the Hugging Face tokenizers reference backend (optional)")
		hfPythonFlag = flag.String("hf-python", envOr("PYTHON", "python3"), "Python interpreter for the HF tokenizers measurement script")
		hfScriptFlag = flag.String("hf-script", "script/tokenizer/bench_hf.py", "Python HF tokenizers measurement script")
		warmupsFlag  = flag.Int("warmups", 2, "warmup passes per case before recording repetitions")
		repsFlag     = flag.Int("reps", 7, "recorded repetitions per case and operation")
		targetMsFlag = flag.Float64("target-ms", 20, "target wall time per timed repetition (operations are calibrated to it)")
		maxOpsFlag   = flag.Int("max-ops", 4096, "maximum operations in one timed repetition")
		threadsFlag  = flag.Int("threads", 1, "GOMAXPROCS for each backend child process")
		outFlag      = flag.String("out", "", "report path (default eval/perf/<model>.<hardware>-tokenizer-<version>-<threads>t.json; - prints JSON to stdout without writing a file)")
		sharedFlag   = flag.Bool("shared-host", true, "record in the fingerprint that the host is shared with other work")
		timeoutFlag  = flag.Duration("timeout", 5*time.Minute, "per-backend child process deadline")
		verboseFlag  = flag.Bool("verbose", false, "print child commands and stderr to stderr")
		childCfg     = flag.String("child-config", "", "internal: run one backend measurement from this config file")
		childOut     = flag.String("child-out", "", "internal: write the child result JSON to this path")
	)
	flag.Parse()

	if *childCfg != "" {
		return runChild(*childCfg, *childOut)
	}
	if flag.NArg() > 0 {
		return fmt.Errorf("unexpected arguments: %s", strings.Join(flag.Args(), " "))
	}
	if *repsFlag < 1 || *warmupsFlag < 0 || *maxOpsFlag < 1 || *targetMsFlag <= 0 || *threadsFlag < 1 {
		return errors.New("invalid measurement settings: need -reps >= 1, -warmups >= 0, -max-ops >= 1, -target-ms > 0, -threads >= 1")
	}
	if st, err := os.Stat(*modelFlag); err != nil || st.IsDir() {
		return fmt.Errorf("model %q is not a readable file", *modelFlag)
	}
	corpus, corpusSHA, err := tokenizerbench.LoadCorpus(*corpusFlag)
	if err != nil {
		return err
	}

	cfg := tokenizerbench.MeasureConfig{
		Warmups:  *warmupsFlag,
		Reps:     *repsFlag,
		TargetNs: int64(*targetMsFlag * float64(time.Millisecond)),
		MaxOps:   *maxOpsFlag,
	}
	if err := cfg.Validate(); err != nil {
		return err
	}

	backends, err := parseBackends(*backendsFlag)
	if err != nil {
		return err
	}
	lib := resolveLib(*libFlag)
	hfVersion := ""

	// Reference encodings come from the self-owned tokenizer so parity can be
	// checked from the child digests without shipping large id arrays around.
	// If the self-owned tokenizer declines or cannot load this model, other
	// backends still run and parity is recorded as unverified.
	expected, referenceNote := computeExpected(*modelFlag, corpus)

	tmp, err := os.MkdirTemp("", "tokenizer-bench-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)

	hostInfo := artifact.DetectHost()
	loadStart := hostInfo.LoadAvg
	if loadStart == nil {
		loadStart = artifact.LoadAvg()
	}
	results := make([]tokenizerbench.BackendResult, 0, len(backends))
	for i, name := range backends {
		var res tokenizerbench.BackendResult
		switch name {
		case tokenizerbench.BackendHF:
			res = runHFBackend(name, *hfTokenFlag, *hfPythonFlag, *hfScriptFlag, *corpusFlag, cfg, *threadsFlag, *timeoutFlag, *verboseFlag, tmp, stderr)
		case tokenizerbench.BackendTokenizer, tokenizerbench.BackendGoInfer, tokenizerbench.BackendLlama:
			if name == tokenizerbench.BackendLlama && lib == "" {
				res = tokenizerbench.BackendResult{
					Name:    name,
					Kind:    "llama.cpp",
					Version: engineversion.Llama("", llamapack.Version),
					Status:  tokenizerbench.StatusUnavailable,
					Reason:  "no llama.cpp library found (pass -lib or run task llama:fetch)",
				}
			} else {
				cc := childConfig{
					Backend: name, Model: *modelFlag, Library: lib, Corpus: *corpusFlag,
					Warmups: cfg.Warmups, Reps: cfg.Reps, TargetNs: cfg.TargetNs, MaxOps: cfg.MaxOps, Threads: *threadsFlag,
				}
				res = runGoChild(name, cc, *timeoutFlag, *threadsFlag, *verboseFlag, tmp, i, stderr)
			}
		}
		if res.Kind == "" {
			res.Kind = backendKind(name)
		}
		if res.Version == "" && name == tokenizerbench.BackendTokenizer {
			res.Version = tokenizer.Version
		}
		if res.Version == "" && name == tokenizerbench.BackendGoInfer {
			res.Version = engineversion.GoInfer()
		}
		if name == tokenizerbench.BackendHF && res.Status == tokenizerbench.StatusOK {
			hfVersion = res.Version
		}
		applyParity(&res, corpus, expected, name)
		tokenizerbench.SummarizeBackend(&res, corpus)
		// Raw repetition rows are useful in child diagnostics but would make
		// the committed baseline bulky; the Stat blocks keep median/min/max/n.
		for i := range res.Cases {
			res.Cases[i].Encode.Reps = nil
			res.Cases[i].Decode.Reps = nil
		}
		results = append(results, res)
	}
	// Strict parity for the self-owned tokenizer and the HF reference when it
	// ran: a mismatch in encoded ids or decoded text is a correctness
	// regression, not a benchmark result. Comparison backends report
	// mismatches without failing.
	for _, b := range results {
		if (b.Name != tokenizerbench.BackendHF && b.Name != tokenizerbench.BackendTokenizer) || b.Status != tokenizerbench.StatusOK || b.Summary == nil {
			continue
		}
		p := b.Summary.Parity
		if p.Mismatched > 0 || p.DecodeMismatched > 0 {
			return fmt.Errorf("%s parity mismatch: %d encode id and %d decoded text mismatches of %d cases",
				b.Name, p.Mismatched, p.DecodeMismatched, p.Cases)
		}
	}

	info, err := infer.Inspect(*modelFlag)
	if err != nil {
		return fmt.Errorf("inspect model: %w", err)
	}
	model := buildModel(info, *modelFlag, *modelName)
	versionList, runtimeVersion := recordVersions(results, lib, hfVersion)
	fpConfig := map[string]any{
		"threads":               *threadsFlag,
		"warmups":               cfg.Warmups,
		"repetitions":           cfg.Reps,
		"target_ms":             *targetMsFlag,
		"max_ops":               cfg.MaxOps,
		"backends":              backendNames(results),
		"tokenizer_version":     tokenizer.Version,
		"goinfer_version":       versionList["goinfer"],
		"llama_version":         versionList["llama"],
		"hf_tokenizers_version": versionList["hf_tokenizers"],
		"corpus_sha256":         corpusSHA,
	}
	now := time.Now().UTC()
	loadEnd := artifact.LoadAvg()
	if loadEnd == nil {
		loadEnd = loadStart
	}
	fp := tokenizerbench.BuildFingerprint(model, fpConfig, versionList, runtimeVersion, *sharedFlag, now, loadStart, loadEnd, nil)
	report := tokenizerbench.Report{
		Schema:      tokenizerbench.Schema,
		GeneratedAt: now.Format(time.RFC3339),
		Fingerprint: fp,
		Model:       model,
		Corpus: tokenizerbench.CorpusInfo{
			Path:    corpusReportPath(*corpusFlag),
			SHA256:  corpusSHA,
			Cases:   len(corpus.Cases),
			Buckets: corpus.Buckets(),
		},
		Backends: results,
		Notes:    reportNotes(results, referenceNote),
	}
	if err := report.Validate(); err != nil {
		return err
	}
	data, err := tokenizerbench.MarshalReport(report)
	if err != nil {
		return err
	}
	out := *outFlag
	if out == "-" {
		if _, err := stdout.Write(data); err != nil {
			return err
		}
		return nil
	}
	if out == "" {
		out = tokenizerbench.DefaultOutputPath(report)
	}
	if err := tokenizerbench.WriteReport(out, report); err != nil {
		return err
	}
	fmt.Fprint(stdout, formatTable(report))
	fmt.Fprintf(stdout, "\nwrote %s\n", out)
	return nil
}

func parseBackends(spec string) ([]string, error) {
	seen := map[string]bool{}
	var out []string
	for _, raw := range strings.Split(spec, ",") {
		name := strings.TrimSpace(raw)
		if name == "" {
			continue
		}
		switch name {
		case tokenizerbench.BackendTokenizer, tokenizerbench.BackendGoInfer, tokenizerbench.BackendLlama, tokenizerbench.BackendHF:
		default:
			return nil, fmt.Errorf("unknown backend %q: use tokenizer, goinfer, llama or hf-tokenizers", name)
		}
		if seen[name] {
			return nil, fmt.Errorf("duplicate backend %q", name)
		}
		seen[name] = true
		out = append(out, name)
	}
	if len(out) == 0 {
		return nil, errors.New("no backends selected")
	}
	return out, nil
}

func backendKind(name string) string {
	switch name {
	case tokenizerbench.BackendTokenizer:
		return "go-pure"
	case tokenizerbench.BackendGoInfer:
		return "go-legacy"
	case tokenizerbench.BackendLlama:
		return "llama.cpp"
	case tokenizerbench.BackendHF:
		return "python"
	}
	return "unknown"
}

func backendNames(results []tokenizerbench.BackendResult) []string {
	out := make([]string, len(results))
	for i, r := range results {
		out[i] = r.Name
	}
	return out
}

// computeExpected builds the corpus reference encodings with the self-owned
// tokenizer. A nil map and non-empty note mean the reference is unavailable
// (for example the self-owned tokenizer declines this model's pre-tokenizer);
// the caller still measures the other backends and records parity as
// unverified. Legitimate segment-vs-flat differences on a custom corpus are
// not an error: each backend is compared against its own expected form.
func computeExpected(modelPath string, corpus *tokenizerbench.Corpus) (map[string]expectedCase, string) {
	tok, err := tokenizer.LoadGGUF(modelPath)
	if err != nil {
		return nil, "self-owned tokenizer could not load the model: " + err.Error()
	}
	if d := tok.PreTokenizerDecline(); d != "" {
		return nil, "self-owned tokenizer declined this model: " + d
	}
	out := make(map[string]expectedCase, len(corpus.Cases))
	for _, tc := range corpus.Cases {
		flat := tc.FlatText()
		flatIDs, err := tok.Encode(flat, false)
		if err != nil {
			return nil, fmt.Sprintf("self-owned tokenizer could not encode %s: %v", tc.ID, err)
		}
		flatDec, err := tok.Decode(flatIDs)
		if err != nil {
			return nil, fmt.Sprintf("self-owned tokenizer could not decode %s: %v", tc.ID, err)
		}
		ec := expectedCase{flat: flatIDs, flatDec: flatDec}
		if tc.IsSegments() {
			segs := make([]tokenizer.Segment, len(tc.Segments))
			for i, s := range tc.Segments {
				segs[i] = tokenizer.Segment{Text: s.Text, Special: s.Special}
			}
			segIDs, err := tok.EncodeSegments(segs, false)
			if err != nil {
				return nil, fmt.Sprintf("self-owned tokenizer could not encode segments of %s: %v", tc.ID, err)
			}
			segDec, err := tok.Decode(segIDs)
			if err != nil {
				return nil, fmt.Sprintf("self-owned tokenizer could not decode segments of %s: %v", tc.ID, err)
			}
			ec.segments = segIDs
			ec.segDec = segDec
		} else {
			ec.segments = flatIDs
			ec.segDec = flatDec
		}
		out[tc.ID] = ec
	}
	return out, ""
}

func applyParity(b *tokenizerbench.BackendResult, corpus *tokenizerbench.Corpus, expected map[string]expectedCase, backend string) {
	if b.Status != tokenizerbench.StatusOK {
		return
	}
	supportsSegments := backend == tokenizerbench.BackendTokenizer || backend == tokenizerbench.BackendGoInfer
	for i := range b.Cases {
		cr := &b.Cases[i]
		ec, ok := expected[cr.ID]
		if !ok {
			cr.Parity = tokenizerbench.ParityUnverified
			cr.DecodeParity = tokenizerbench.ParityUnverified
			continue
		}
		ids, dec := ec.flat, ec.flatDec
		if supportsSegments {
			ids, dec = ec.segments, ec.segDec
		}
		wantHash := tokenizerbench.HashIDs(ids)
		encOK := cr.EncodeSHA256 == wantHash && cr.Tokens == len(ids)
		decOK := cr.DecodeSHA256 == tokenizerbench.HashText(dec)
		if backend == tokenizerbench.BackendTokenizer {
			// The self-owned tokenizer defines the expected ids; still record a
			// mismatch (and fail the run) if the child disagreed with the parent.
			cr.Parity = tokenizerbench.ParityReference
			if !encOK {
				cr.Parity = tokenizerbench.ParityMismatch
			}
			cr.DecodeParity = tokenizerbench.ParityReference
			if !decOK {
				cr.DecodeParity = tokenizerbench.ParityMismatch
			}
			continue
		}
		cr.Parity = tokenizerbench.ParityMatch
		if !encOK {
			cr.Parity = tokenizerbench.ParityMismatch
		}
		cr.DecodeParity = tokenizerbench.ParityMatch
		if !decOK {
			cr.DecodeParity = tokenizerbench.ParityMismatch
		}
	}
}

func buildModel(info infer.ModelInfo, modelPath, override string) artifact.Model {
	var size int64
	if st, err := os.Stat(modelPath); err == nil {
		size = st.Size()
	}
	name, repo, revision := catalogMeta(info.SHA256)
	if override != "" {
		name = override
	}
	if name == "" {
		name = info.ID
	}
	return artifact.Model{
		Name:         name,
		ID:           info.ID,
		Architecture: info.Architecture,
		Family:       info.Architecture,
		SHA256:       info.SHA256,
		Quantization: info.Quantization,
		FileBytes:    size,
		FileMiB:      float64(size) / (1 << 20),
		Repo:         repo,
		Revision:     revision,
		File:         filepath.Base(modelPath),
	}
}

func catalogMeta(sha string) (name, repo, revision string) {
	cat, err := catalog.Load()
	if err != nil {
		return "", "", ""
	}
	for _, m := range cat.Models {
		for _, f := range m.Files {
			if f.Role == catalog.RoleWeights && strings.EqualFold(f.SHA256, sha) {
				return m.Name, f.Repo, f.Revision
			}
		}
	}
	return "", "", ""
}

func recordVersions(results []tokenizerbench.BackendResult, lib, hfVersion string) (map[string]string, string) {
	versions := map[string]string{
		"tokenizer":     tokenizer.Version,
		"goinfer":       engineversion.GoInfer(),
		"llama":         engineversion.Llama(lib, llamapack.Version),
		"hf_tokenizers": hfVersion,
	}
	if versions["goinfer"] == "" {
		versions["goinfer"] = "unknown"
	}
	rv := runtime.Version()
	if v := versions["goinfer"]; v != "" && v != "unknown" {
		rv += " goinfer=" + v
	}
	if v := versions["llama"]; v != "" {
		rv += " llama.cpp=" + v
	}
	if v := versions["hf_tokenizers"]; v != "" {
		rv += " hf-tokenizers=" + v
	}
	rv += " tokenizer=" + versions["tokenizer"]
	return versions, rv
}

func reportNotes(results []tokenizerbench.BackendResult, referenceNote string) []string {
	notes := []string{
		"Timings are medians over repetitions with min/max in each metric; the host is shared, so check fingerprint.hardware.loadavg_start/loadavg_end before comparing runs.",
		"allocs_per_op and alloc_bytes_per_op come from Go runtime MemStats (go-memstats): for llama.cpp they count only Go-side allocations, and for hf-tokenizers they are omitted because the Python/Rust implementation does not report Go-compatible allocation counts.",
		"llama.cpp is loaded with vocab_only=true; model weights are not mapped. decode measures TokenToPiece per id plus concatenation.",
		"Parity compares encode ids and decoded text digests against the self-owned tokenizer on the same corpus; segment cases use EncodeSegments for tokenizer/goinfer and flattened text for llama.cpp/hf-tokenizers.",
	}
	if referenceNote != "" {
		notes = append(notes, "Parity reference unavailable ("+referenceNote+"); case parity is recorded as unverified and skipped.")
	}
	for _, b := range results {
		if b.Name == tokenizerbench.BackendHF && b.Status == tokenizerbench.StatusOK {
			notes = append(notes, fmt.Sprintf("hf-tokenizers reference measured in a child Python process with tokenizers %s via script/tokenizer/bench_hf.py.", b.Version))
		}
		if b.Status != tokenizerbench.StatusOK || b.Summary == nil {
			continue
		}
		var encIDs, decIDs []string
		for _, c := range b.Cases {
			if c.Parity == tokenizerbench.ParityMismatch {
				encIDs = append(encIDs, c.ID)
			}
			if c.DecodeParity == tokenizerbench.ParityMismatch {
				decIDs = append(decIDs, c.ID)
			}
		}
		if len(encIDs) == 0 && len(decIDs) == 0 {
			continue
		}
		var parts []string
		if len(encIDs) > 0 {
			parts = append(parts, fmt.Sprintf("%d/%d encode ids (%s)", len(encIDs), b.Summary.Parity.Cases, strings.Join(encIDs, ", ")))
		}
		if len(decIDs) > 0 {
			parts = append(parts, fmt.Sprintf("%d/%d decoded text (%s)", len(decIDs), b.Summary.Parity.Cases, strings.Join(decIDs, ", ")))
		}
		notes = append(notes, fmt.Sprintf("%s differs from the self-owned tokenizer: %s; recorded in cases[].parity/decode_parity and not treated as a benchmark failure.",
			b.Name, strings.Join(parts, "; ")))
	}
	return notes
}

func corpusReportPath(path string) string {
	if filepath.IsAbs(path) {
		return filepath.Base(path)
	}
	return filepath.ToSlash(path)
}

func formatTable(r tokenizerbench.Report) string {
	var b strings.Builder
	fmt.Fprintf(&b, "tokenizer benchmark: model=%s sha256=%s corpus=%d cases reps=%d threads=%v\n",
		r.Model.Name, shortSHA(r.Model.SHA256), r.Corpus.Cases,
		tokenizerbench.ConfigInt(r.Fingerprint.Config, "repetitions"),
		r.Fingerprint.Config["threads"])
	fmt.Fprintf(&b, "  go=%s\n", r.Fingerprint.GoVersion)
	fmt.Fprintf(&b, "  loadavg=%.2f/%.2f/%.2f -> %.2f/%.2f/%.2f shared_host=%t\n",
		loadAvg(r.Fingerprint.Hardware.LoadAvgStart, 0), loadAvg(r.Fingerprint.Hardware.LoadAvgStart, 1), loadAvg(r.Fingerprint.Hardware.LoadAvgStart, 2),
		loadAvg(r.Fingerprint.Hardware.LoadAvgEnd, 0), loadAvg(r.Fingerprint.Hardware.LoadAvgEnd, 1), loadAvg(r.Fingerprint.Hardware.LoadAvgEnd, 2),
		r.Fingerprint.Hardware.SharedHost)
	header := []string{"backend", "version", "status", "match/mis/decl", "enc tok/s", "enc ns/tok", "dec tok/s", "dec ns/tok", "enc allocs/tok", "enc B/tok", "peak MiB"}
	rows := [][]string{header}
	var reasons []string
	for _, bk := range r.Backends {
		row := []string{bk.Name, defaultStr(bk.Version), bk.Status, "-", "-", "-", "-", "-", "-", "-", "-"}
		if bk.Summary != nil {
			p := bk.Summary.Parity
			row[3] = fmt.Sprintf("%d/%d/%d", p.Matched, p.Mismatched, p.Declined+p.Skipped)
			if bk.Status == tokenizerbench.StatusOK {
				row[4] = fmt.Sprintf("%.0f", bk.Summary.Encode.TokensPerSecond)
				row[5] = fmt.Sprintf("%.1f", bk.Summary.Encode.NsPerToken)
				row[6] = fmt.Sprintf("%.0f", bk.Summary.Decode.TokensPerSecond)
				row[7] = fmt.Sprintf("%.1f", bk.Summary.Decode.NsPerToken)
				if bk.Summary.Encode.AllocsPerToken != nil {
					row[8] = fmt.Sprintf("%.2f", *bk.Summary.Encode.AllocsPerToken)
					if bk.Summary.Encode.AllocBytesPerToken != nil {
						row[9] = fmt.Sprintf("%.1f", *bk.Summary.Encode.AllocBytesPerToken)
					}
				}
			}
		}
		if bk.PeakRSSBytes > 0 {
			row[10] = fmt.Sprintf("%.1f", float64(bk.PeakRSSBytes)/(1<<20))
		}
		rows = append(rows, row)
		if bk.Status != tokenizerbench.StatusOK && bk.Reason != "" {
			reasons = append(reasons, fmt.Sprintf("  %s: %s", bk.Name, bk.Reason))
		}
	}
	tw := tabwriter.NewWriter(&b, 0, 4, 2, ' ', 0)
	for _, row := range rows {
		fmt.Fprintln(tw, strings.Join(row, "\t"))
	}
	tw.Flush()
	for _, line := range reasons {
		fmt.Fprintln(&b, line)
	}
	return b.String()
}

func loadAvg(load []float64, i int) float64 {
	if i < len(load) {
		return load[i]
	}
	return 0
}

func defaultStr(s string) string {
	if strings.TrimSpace(s) == "" {
		return "-"
	}
	return s
}

func shortSHA(s string) string {
	if len(s) > 12 {
		return s[:12]
	}
	return s
}

// ---- child process ----

func runGoChild(name string, cc childConfig, timeout time.Duration, threads int, verbose bool, tmp string, idx int, stderr io.Writer) tokenizerbench.BackendResult {
	self, err := os.Executable()
	if err != nil {
		return failedResult(name, "cannot locate current executable: "+err.Error())
	}
	cfgPath := filepath.Join(tmp, name+".config.json")
	outPath := filepath.Join(tmp, name+".result.json")
	data, err := json.Marshal(cc)
	if err != nil {
		return failedResult(name, err.Error())
	}
	if err := os.WriteFile(cfgPath, data, 0o600); err != nil {
		return failedResult(name, err.Error())
	}
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, self, "-child-config", cfgPath, "-child-out", outPath)
	cmd.Env = os.Environ()
	if threads > 0 {
		cmd.Env = append(cmd.Env, "GOMAXPROCS="+strconv.Itoa(threads))
	}
	var stdout, stderrBuf bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderrBuf
	if verbose {
		fmt.Fprintf(stderr, "bench: child %s: %s -child-config %s\n", name, self, cfgPath)
	}
	runErr := cmd.Run()
	var res tokenizerbench.BackendResult
	if raw, err := os.ReadFile(outPath); err == nil {
		if err := json.Unmarshal(raw, &res); err != nil {
			return failedResult(name, "decode child result: "+err.Error())
		}
	}
	if res.Name == "" {
		reason := strings.TrimSpace(stderrBuf.String() + "\n" + stdout.String())
		if ctx.Err() == context.DeadlineExceeded {
			reason = fmt.Sprintf("child exceeded %s: %s", timeout, reason)
		} else if runErr != nil {
			reason = runErr.Error() + ": " + reason
		} else {
			reason = "child produced no result: " + reason
		}
		return failedResult(name, reason)
	}
	return res
}

func failedResult(name, reason string) tokenizerbench.BackendResult {
	return tokenizerbench.BackendResult{Name: name, Kind: backendKind(name), Status: tokenizerbench.StatusFailed, Reason: tail(strings.TrimSpace(reason), 500)}
}

func runChild(cfgPath, outPath string) error {
	data, err := os.ReadFile(cfgPath)
	if err != nil {
		return err
	}
	var cc childConfig
	if err := json.Unmarshal(data, &cc); err != nil {
		return err
	}
	if cc.Threads > 0 {
		runtime.GOMAXPROCS(cc.Threads)
	}
	corpus, _, err := tokenizerbench.LoadCorpus(cc.Corpus)
	if err != nil {
		return err
	}
	mcfg := tokenizerbench.MeasureConfig{Warmups: cc.Warmups, Reps: cc.Reps, TargetNs: cc.TargetNs, MaxOps: cc.MaxOps}
	if err := mcfg.Validate(); err != nil {
		return err
	}
	var res tokenizerbench.BackendResult
	switch cc.Backend {
	case tokenizerbench.BackendTokenizer:
		res, err = childTokenizer(cc, corpus, mcfg)
	case tokenizerbench.BackendGoInfer:
		res, err = childGoInfer(cc, corpus, mcfg)
	case tokenizerbench.BackendLlama:
		res, err = childLlama(cc, corpus, mcfg)
	default:
		return fmt.Errorf("unknown child backend %q", cc.Backend)
	}
	if err != nil {
		return err
	}
	if res.Summary == nil {
		tokenizerbench.SummarizeBackend(&res, corpus)
	}
	out, err := json.MarshalIndent(res, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(outPath, append(out, '\n'), 0o600)
}

func childTokenizer(cc childConfig, corpus *tokenizerbench.Corpus, mcfg tokenizerbench.MeasureConfig) (tokenizerbench.BackendResult, error) {
	tok, err := tokenizer.LoadGGUF(cc.Model)
	if err != nil {
		return tokenizerbench.BackendResult{}, err
	}
	if d := tok.PreTokenizerDecline(); d != "" {
		return tokenizerbench.BackendResult{
			Name: tokenizerbench.BackendTokenizer, Kind: "go-pure", Version: tokenizer.Version,
			Status: tokenizerbench.StatusDeclined, Reason: d,
		}, nil
	}
	codec := tokenizerCodec{tok: tok}
	res, err := tokenizerbench.Measure(tokenizerbench.BackendTokenizer, "go-pure", tokenizer.Version, "go-memstats", codec, corpus, mcfg)
	if err != nil {
		return tokenizerbench.BackendResult{}, err
	}
	res.PeakRSSBytes = artifact.ProcessPeakRSS()
	return res, nil
}

type tokenizerCodec struct{ tok *tokenizer.Tokenizer }

func (c tokenizerCodec) Encode(tc tokenizerbench.Case) ([]int, error) {
	if tc.IsSegments() {
		segs := make([]tokenizer.Segment, len(tc.Segments))
		for i, s := range tc.Segments {
			segs[i] = tokenizer.Segment{Text: s.Text, Special: s.Special}
		}
		return c.tok.EncodeSegments(segs, false)
	}
	return c.tok.Encode(tc.Text, false)
}

func (c tokenizerCodec) Decode(ids []int) (string, error) { return c.tok.Decode(ids) }

func childGoInfer(cc childConfig, corpus *tokenizerbench.Corpus, mcfg tokenizerbench.MeasureConfig) (tokenizerbench.BackendResult, error) {
	version := engineversion.GoInfer()
	if version == "" {
		version = "unknown"
	}
	tok, err := gtok.LoadGGUF(cc.Model)
	if err != nil {
		return tokenizerbench.BackendResult{}, err
	}
	if d := tok.PreTokenizerDecline(); d != "" {
		return tokenizerbench.BackendResult{
			Name: tokenizerbench.BackendGoInfer, Kind: "go-legacy", Version: version,
			Status: tokenizerbench.StatusDeclined, Reason: d,
		}, nil
	}
	codec := goInferCodec{tok: tok}
	res, err := tokenizerbench.Measure(tokenizerbench.BackendGoInfer, "go-legacy", version, "go-memstats", codec, corpus, mcfg)
	if err != nil {
		return tokenizerbench.BackendResult{}, err
	}
	res.PeakRSSBytes = artifact.ProcessPeakRSS()
	return res, nil
}

type goInferCodec struct{ tok *gtok.Tokenizer }

func (c goInferCodec) Encode(tc tokenizerbench.Case) ([]int, error) {
	if tc.IsSegments() {
		segs := make([]gtok.Segment, len(tc.Segments))
		for i, s := range tc.Segments {
			segs[i] = gtok.Segment{Text: s.Text, Special: s.Special}
		}
		return c.tok.EncodeSegments(segs, false)
	}
	return c.tok.Encode(tc.Text, false)
}

func (c goInferCodec) Decode(ids []int) (string, error) { return c.tok.Decode(ids) }

func childLlama(cc childConfig, corpus *tokenizerbench.Corpus, mcfg tokenizerbench.MeasureConfig) (tokenizerbench.BackendResult, error) {
	version := engineversion.Llama(cc.Library, llamapack.Version)
	if strings.TrimSpace(cc.Library) == "" {
		return tokenizerbench.BackendResult{
			Name: tokenizerbench.BackendLlama, Kind: "llama.cpp", Version: version,
			Status: tokenizerbench.StatusUnavailable, Reason: "no llama.cpp library path",
		}, nil
	}
	lib, err := llama.New(llama.Options{LibraryPath: cc.Library})
	if err != nil {
		return tokenizerbench.BackendResult{}, err
	}
	defer lib.Close()
	params, err := lib.DefaultModelParams()
	if err != nil {
		return tokenizerbench.BackendResult{}, err
	}
	params.VocabOnly = true
	params.NGpuLayers = 0
	model, err := lib.LoadModel(cc.Model, params)
	if err != nil {
		return tokenizerbench.BackendResult{}, err
	}
	defer model.Free()
	codec := llamaCodec{model: model}
	res, err := tokenizerbench.Measure(tokenizerbench.BackendLlama, "llama.cpp", version, "go-memstats", codec, corpus, mcfg)
	if err != nil {
		return tokenizerbench.BackendResult{}, err
	}
	res.PeakRSSBytes = artifact.ProcessPeakRSS()
	return res, nil
}

type llamaCodec struct{ model *llama.Model }

func (c llamaCodec) Encode(tc tokenizerbench.Case) ([]int, error) {
	ids32, err := c.model.Tokenize(tc.FlatText(), false, true)
	if err != nil {
		return nil, err
	}
	out := make([]int, len(ids32))
	for i, id := range ids32 {
		out[i] = int(id)
	}
	return out, nil
}

func (c llamaCodec) Decode(ids []int) (string, error) {
	var b strings.Builder
	for _, id := range ids {
		piece, err := c.model.TokenToPiece(int32(id), true)
		if err != nil {
			return "", err
		}
		b.WriteString(piece)
	}
	return b.String(), nil
}

// ---- HF Python backend ----

func runHFBackend(name, hfToken, python, script, corpusPath string, cfg tokenizerbench.MeasureConfig, threads int, timeout time.Duration, verbose bool, tmp string, stderr io.Writer) tokenizerbench.BackendResult {
	makeResult := func(status, reason string) tokenizerbench.BackendResult {
		return tokenizerbench.BackendResult{Name: name, Kind: "python", Status: status, Reason: reason}
	}
	if strings.TrimSpace(hfToken) == "" {
		return makeResult(tokenizerbench.StatusUnavailable, "no -hf-model tokenizer.json given")
	}
	if st, err := os.Stat(hfToken); err != nil || st.IsDir() {
		return makeResult(tokenizerbench.StatusUnavailable, fmt.Sprintf("hf tokenizer %q is not a readable file", hfToken))
	}
	if _, err := os.Stat(script); err != nil {
		return makeResult(tokenizerbench.StatusUnavailable, fmt.Sprintf("HF script %q not found", script))
	}
	if _, err := exec.LookPath(python); err != nil {
		return makeResult(tokenizerbench.StatusUnavailable, fmt.Sprintf("python interpreter %q not found: %v", python, err))
	}
	outPath := filepath.Join(tmp, "hf.result.json")
	args := []string{
		script,
		"--tokenizer", hfToken,
		"--corpus", corpusPath,
		"--warmups", strconv.Itoa(cfg.Warmups),
		"--reps", strconv.Itoa(cfg.Reps),
		"--target-ns", strconv.FormatInt(cfg.TargetNs, 10),
		"--max-ops", strconv.Itoa(cfg.MaxOps),
		"--threads", strconv.Itoa(threads),
		"--out", outPath,
	}
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, python, args...)
	var stdout, stderrBuf bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderrBuf
	if verbose {
		fmt.Fprintf(stderr, "bench: hf: %s %s\n", python, strings.Join(args, " "))
	}
	runErr := cmd.Run()
	if runErr != nil {
		if ctx.Err() == context.DeadlineExceeded {
			return makeResult(tokenizerbench.StatusFailed, fmt.Sprintf("HF child exceeded %s: %s", timeout, tail(strings.TrimSpace(stderrBuf.String()), 400)))
		}
		// bench_hf.py exits 3 when the tokenizers package is missing; that is
		// an optional dependency gap, not a failed benchmark backend.
		var exitErr *exec.ExitError
		if errors.As(runErr, &exitErr) && exitErr.ExitCode() == 3 {
			reason := tail(strings.TrimSpace(stderrBuf.String()), 500)
			if reason == "" {
				reason = "python tokenizers module unavailable"
			}
			return makeResult(tokenizerbench.StatusUnavailable, reason)
		}
		return makeResult(tokenizerbench.StatusFailed, tail(strings.TrimSpace(runErr.Error()+" "+stderrBuf.String()), 500))
	}
	raw, err := os.ReadFile(outPath)
	if err != nil {
		return makeResult(tokenizerbench.StatusFailed, "HF script produced no result: "+err.Error())
	}
	var res tokenizerbench.BackendResult
	if err := json.Unmarshal(raw, &res); err != nil {
		return makeResult(tokenizerbench.StatusFailed, "decode HF result: "+err.Error())
	}
	if res.Name == "" {
		res.Name = name
	}
	if res.Kind == "" {
		res.Kind = "python"
	}
	return res
}

func envOr(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}

func resolveLib(value string) string {
	if value == "none" {
		return ""
	}
	if value != "" && value != "auto" {
		return value
	}
	if env := os.Getenv("YZMA_LIB"); env != "" {
		return env
	}
	if env := os.Getenv("LLAMA_LIB"); env != "" {
		return env
	}
	pattern := filepath.Join("lib", llamapack.Version, runtime.GOOS+"-"+runtime.GOARCH+"-*")
	dirs, _ := filepath.Glob(pattern)
	sort.Strings(dirs)
	for _, dir := range dirs {
		if strings.HasSuffix(dir, "-cpu") && isDir(dir) {
			return dir
		}
	}
	for _, dir := range dirs {
		if isDir(dir) {
			return dir
		}
	}
	return ""
}

func isDir(path string) bool {
	st, err := os.Stat(path)
	return err == nil && st.IsDir()
}

func tail(s string, max int) string {
	if len(s) <= max {
		return s
	}
	return "..." + s[len(s)-max:]
}
