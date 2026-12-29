package eval

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"github.com/tingly-dev/tingly-infer/internal/atomicfile"
	"github.com/tingly-dev/tingly-infer/limitread"
	"image"
	"image/draw"
	"image/png"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"text/tabwriter"
	"time"
)

// RunOptions controls one run of one or more suites.
type RunOptions struct {
	// Count repeats every case; a case passes only if every repetition
	// passes. seed_hash checks may raise the repetition count for a case.
	Count int
	// Timeout bounds one request; zero uses requestTimeout.
	Timeout time.Duration
	// Verbose prints every case line in the table output.
	Verbose bool
	// RepoRoot resolves relative media block paths. Empty discovers the
	// repository root from the working directory.
	RepoRoot string
	// ModelName fills the multi-suite report envelope.
	ModelName string
	// Fingerprint is attached to the report envelope.
	Fingerprint Fingerprint
	// Now overrides the clock in tests.
	Now func() time.Time
}

func (o RunOptions) count() int {
	if o.Count < 1 {
		return 1
	}
	return o.Count
}

func (o RunOptions) root() string {
	if o.RepoRoot != "" {
		return o.RepoRoot
	}
	return RepoRoot("")
}

// RunSuite executes every case of suite once against engine.
func RunSuite(ctx context.Context, suite *Suite, engine Engine, opts RunOptions) SuiteReport {
	sr := SuiteReport{
		Suite: suite.Name,
		Tags:  map[string]TagSummary{},
		Cases: make([]CaseReport, 0, len(suite.Cases)),
	}
	root := opts.root()
	audioOverride := ""
	if env := suite.Models.AudioEnv; env != "" {
		audioOverride = strings.TrimSpace(os.Getenv(env))
	}
	for i := range suite.Cases {
		cr := runCase(ctx, &suite.Cases[i], engine, opts, root, audioOverride)
		sr.Cases = append(sr.Cases, cr)
		sr.Total++
		if cr.Status == "pass" {
			sr.Passed++
		} else {
			sr.Failed++
		}
		for _, tag := range cr.Tags {
			ts := sr.Tags[tag]
			ts.Total++
			if cr.Status == "pass" {
				ts.Passed++
			}
			sr.Tags[tag] = ts
		}
	}
	if sr.Total > 0 {
		sr.PassRate = float64(sr.Passed) / float64(sr.Total)
	}
	sr.HardChecks = HardChecksOf(sr.Cases)
	return sr
}

// RunAll executes suites in order and wraps them in the report envelope.
func RunAll(ctx context.Context, suites []*Suite, engine Engine, opts RunOptions) Report {
	now := time.Now
	if opts.Now != nil {
		now = opts.Now
	}
	rep := Report{
		Schema:      ReportSchema,
		Model:       opts.ModelName,
		Date:        now().UTC().Format(time.RFC3339),
		Fingerprint: opts.Fingerprint,
		Suites:      make([]SuiteReport, 0, len(suites)),
	}
	for _, suite := range suites {
		rep.Suites = append(rep.Suites, RunSuite(ctx, suite, engine, opts))
	}
	return rep
}

func runCase(parent context.Context, c *Case, engine Engine, opts RunOptions, root, audioOverride string) CaseReport {
	start := time.Now()
	cr := CaseReport{ID: c.ID, Tags: append([]string(nil), c.Tags...)}
	host := BaselineHost(opts.Fingerprint)
	runs := opts.count()
	for _, chk := range c.Checks {
		if chk.Type == CheckSeedHash {
			n := 2
			if chk.Count != nil {
				n = *chk.Count
			}
			if n > runs {
				runs = n
			}
		}
	}
	timeout := opts.Timeout
	if timeout <= 0 {
		timeout = requestTimeout
	}

	samples := make([]Sample, 0, runs)
	for i := 0; i < runs; i++ {
		runStart := time.Now()
		sample := executeSample(parent, c, engine, timeout, root, audioOverride)
		sample.DurationMS = time.Since(runStart).Milliseconds()
		samples = append(samples, sample)
		if c.ExpectError == "" {
			if sample.Error != "" {
				// A request error fails the case; further repetitions add nothing.
				break
			}
		} else if !MatchError(sample.Error, c.ExpectError) {
			// Success or an unexpected error already fails the case.
			break
		}
	}
	cr.Runs = len(samples)
	cr.DurationMS = time.Since(start).Milliseconds()

	if c.ExpectError != "" {
		cr.Status = "pass"
		detail := ""
		for i, s := range samples {
			if s.Error == "" {
				cr.Status = "fail"
				detail = fmt.Sprintf("run %d succeeded, want error containing %q (output %q)", i+1, c.ExpectError, truncate(s.Text, 120))
				break
			}
			if !MatchError(s.Error, c.ExpectError) {
				cr.Status = "fail"
				detail = fmt.Sprintf("error %q does not contain %q", truncate(s.Error, 160), c.ExpectError)
				break
			}
		}
		passed := cr.Status == "pass"
		cr.Checks = []CheckResult{{Name: "expect_error", Type: "expect_error", Passed: passed, Detail: detail}}
		if passed {
			cr.Output = truncate(samples[0].Error, 1024)
		}
		return cr
	}

	first := samples[0]
	cr.Output = truncate(first.Text, 1024)
	cr.OutputSHA256 = OutputHash(first.Text, first.ToolCalls)
	cr.FinishReason = first.FinishReason
	cr.PromptTokens = first.PromptTokens
	cr.CompletionTokens = first.CompletionTokens
	for _, s := range samples {
		if s.Error != "" {
			cr.Error = s.Error
			break
		}
	}
	cr.Status = "pass"
	for i := range c.Checks {
		chk := &c.Checks[i]
		res := EvaluateOnHost(chk, samples, host)
		cr.Checks = append(cr.Checks, res)
		if !res.Passed {
			cr.Status = "fail"
		}
	}
	return cr
}

func executeSample(parent context.Context, c *Case, engine Engine, timeout time.Duration, root, audioOverride string) Sample {
	ctx, cancel := context.WithTimeout(parent, timeout)
	defer cancel()
	var s Sample
	switch c.KindName() {
	case "chat":
		msgs, err := buildMessages(root, c.Messages, audioOverride)
		if err != nil {
			s.Error = err.Error()
			return s
		}
		opt, err := c.ContractsOptions()
		if err != nil {
			s.Error = err.Error()
			return s
		}
		res, err := engine.Chat(ctx, msgs, opt)
		if err != nil {
			s.Error = err.Error()
			return s
		}
		s.Text = res.Text
		s.ToolCalls = res.ToolCalls
		s.FinishReason = res.FinishReason
		s.PromptTokens = res.PromptTokens
		s.CompletionTokens = res.CompletionTokens
	case "embed":
		vecs, err := engine.Embed(ctx, c.Texts)
		if err != nil {
			s.Error = err.Error()
			return s
		}
		dims := 0
		if len(vecs) > 0 {
			dims = len(vecs[0])
		}
		raw, err := json.Marshal(struct {
			Count     int         `json:"count"`
			Dimension int         `json:"dimension"`
			Vectors   [][]float32 `json:"vectors"`
		}{Count: len(vecs), Dimension: dims, Vectors: vecs})
		if err != nil {
			s.Error = err.Error()
			return s
		}
		s.Text = string(raw)
		s.FinishReason = "stop"
	case "image":
		seed := DefaultSeed
		if c.Options.Seed != nil {
			seed = *c.Options.Seed
		}
		images, err := engine.GenerateImage(ctx, ImageRequest{
			Prompt: c.Prompt, NegativePrompt: c.NegativePrompt,
			Width: c.Width, Height: c.Height, Steps: c.Steps, Count: c.Count, Seed: &seed,
		})
		if err != nil {
			s.Error = err.Error()
			return s
		}
		hashes := make([]string, len(images))
		stddev := make([]float64, len(images))
		width, height := 0, 0
		for i, img := range images {
			sum, sd, err := pixelStats(img.PNG)
			if err != nil {
				s.Error = fmt.Sprintf("image %d: %v", i, err)
				return s
			}
			hashes[i], stddev[i] = sum, sd
			if i == 0 {
				width, height = img.Width, img.Height
			}
		}
		raw, err := json.Marshal(struct {
			Count    int       `json:"count"`
			Width    int       `json:"width"`
			Height   int       `json:"height"`
			PixelSHA []string  `json:"pixel_sha256"`
			StdDev   []float64 `json:"pixel_stddev"`
		}{Count: len(images), Width: width, Height: height, PixelSHA: hashes, StdDev: stddev})
		if err != nil {
			s.Error = err.Error()
			return s
		}
		s.Text = string(raw)
		s.FinishReason = "stop"
	default:
		s.Error = fmt.Sprintf("unknown case kind %q", c.KindName())
	}
	return s
}

// pixelStats hashes an image's decoded pixels (as 8-bit NRGBA, prefixed by
// its size) rather than its PNG bytes: Go's PNG encoder output changes between
// Go releases (1.26 and 1.27 compress the same pixels differently), so byte
// hashes would tie image baselines to the toolchain. It also returns the
// standard deviation of the pixels' luma (0–255, one decimal), which tells a
// real picture from a blank or flat one on any host, where the exact pixels
// differ.
func pixelStats(data []byte) (string, float64, error) {
	img, err := png.Decode(bytes.NewReader(data))
	if err != nil {
		return "", 0, fmt.Errorf("decode PNG: %w", err)
	}
	b := img.Bounds()
	nrgba := image.NewNRGBA(image.Rect(0, 0, b.Dx(), b.Dy()))
	draw.Draw(nrgba, nrgba.Bounds(), img, b.Min, draw.Src)
	h := sha256.New()
	fmt.Fprintf(h, "%dx%d\n", b.Dx(), b.Dy())
	h.Write(nrgba.Pix)
	var sum, sq float64
	n := float64(len(nrgba.Pix) / 4)
	for i := 0; i+3 < len(nrgba.Pix); i += 4 {
		y := 0.299*float64(nrgba.Pix[i]) + 0.587*float64(nrgba.Pix[i+1]) + 0.114*float64(nrgba.Pix[i+2])
		sum += y
		sq += y * y
	}
	sd := 0.0
	if n > 0 {
		mean := sum / n
		sd = math.Round(math.Sqrt(math.Max(0, sq/n-mean*mean))*10) / 10
	}
	return hex.EncodeToString(h.Sum(nil)), sd, nil
}

// LoadBaseline reads a baseline JSON file.
func LoadBaseline(path string) (*Baseline, error) {
	data, err := limitread.File(path, 64<<20)
	if err != nil {
		return nil, fmt.Errorf("baseline: %w", err)
	}
	var b Baseline
	if err := json.Unmarshal(data, &b); err != nil {
		return nil, fmt.Errorf("baseline %s: %w", path, err)
	}
	if b.Schema != BaselineSchema {
		return nil, fmt.Errorf("baseline %s: unsupported schema %q (want %q)", path, b.Schema, BaselineSchema)
	}
	if b.Suite == "" {
		return nil, fmt.Errorf("baseline %s: missing suite name", path)
	}
	return &b, nil
}

// SaveBaseline writes a baseline as indented JSON with a trailing newline.
func SaveBaseline(path string, b Baseline) error {
	if b.Schema == "" {
		b.Schema = BaselineSchema
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	data, err := json.MarshalIndent(b, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	return atomicfile.WriteFile(path, data, 0o644)
}

// WriteJSON writes the report envelope as indented JSON.
func WriteJSON(w io.Writer, rep Report) error {
	data, err := json.MarshalIndent(rep, "", "  ")
	if err != nil {
		return err
	}
	_, err = w.Write(append(data, '\n'))
	return err
}

// WriteTable renders the human-readable summary: one row per suite with its
// per-tag breakdown, then failures, comparison deltas and fingerprint
// warnings. Verbose mode prints every case with its checks.
func WriteTable(w io.Writer, rep Report, verbose bool) {
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "suite\tpassed/total\tpass-rate\ttags")
	for _, sr := range rep.Suites {
		if sr.Skipped {
			fmt.Fprintf(tw, "%s\tskipped\t-\t%s\n", sr.Suite, sr.SkipReason)
			continue
		}
		tags := make([]string, 0, len(sr.Tags))
		names := make([]string, 0, len(sr.Tags))
		for name := range sr.Tags {
			names = append(names, name)
		}
		sort.Strings(names)
		for _, name := range names {
			ts := sr.Tags[name]
			tags = append(tags, fmt.Sprintf("%s=%d/%d", name, ts.Passed, ts.Total))
		}
		fmt.Fprintf(tw, "%s\t%d/%d\t%.1f%%\t%s\n", sr.Suite, sr.Passed, sr.Total, sr.PassRate*100, strings.Join(tags, " "))
	}
	tw.Flush()

	for _, sr := range rep.Suites {
		if sr.Skipped {
			continue
		}
		if verbose {
			fmt.Fprintf(w, "\n%s cases:\n", sr.Suite)
			for _, c := range sr.Cases {
				fmt.Fprintf(w, "  %-4s %s [%s]", strings.ToUpper(c.Status), c.ID, strings.Join(c.Tags, ","))
				if c.Output != "" && len(c.Output) <= 120 && !strings.ContainsAny(c.Output, "\n") {
					fmt.Fprintf(w, ": %s", c.Output)
				}
				fmt.Fprintln(w)
				for _, chk := range c.Checks {
					state := "ok"
					if !chk.Passed {
						state = "FAIL"
					}
					if !chk.Passed || verbose {
						fmt.Fprintf(w, "      [%s] %s (%s)", state, chk.Name, chk.Type)
						if chk.Detail != "" {
							fmt.Fprintf(w, ": %s", chk.Detail)
						}
						fmt.Fprintln(w)
					}
				}
			}
		}
		var failed []CaseReport
		for _, c := range sr.Cases {
			if c.Status != "pass" {
				failed = append(failed, c)
			}
		}
		if len(failed) > 0 {
			fmt.Fprintf(w, "\n%s failures:\n", sr.Suite)
			for _, c := range failed {
				if c.Error != "" {
					fmt.Fprintf(w, "  %s: %s\n", c.ID, c.Error)
				}
				for _, chk := range c.Checks {
					if chk.Passed {
						continue
					}
					if c.Error != "" && strings.Contains(chk.Detail, c.Error) {
						continue // already shown as the case error
					}
					fmt.Fprintf(w, "  FAIL %s: %s (%s): %s\n", c.ID, chk.Name, chk.Type, chk.Detail)
				}
			}
		}
		if n := skippedChecks(sr.Cases); n > 0 {
			fmt.Fprintf(w, "note: %s: %d host-pinned check(s) not compared on this host (%s); size, determinism and other checks still apply\n", sr.Suite, n, skippedDetail(sr.Cases))
		}
		for _, warning := range sr.FingerprintWarnings {
			fmt.Fprintf(w, "warning: %s: %s\n", sr.Suite, warning)
		}
		if cmp := sr.Comparison; cmp != nil {
			status := "OK"
			if !cmp.OK {
				status = "BREACH"
			}
			fmt.Fprintf(w, "\n%s comparison vs %s: %s\n", sr.Suite, cmp.BaselineFile, status)
			outputs := fmt.Sprintf("output changes %d", cmp.OutputChanges)
			if cmp.PassRateOnly {
				outputs = "outputs not compared (different host)"
			}
			fmt.Fprintf(w, "  passed %d -> %d (delta %+d), hard checks %d/%d -> %d/%d, %s\n",
				cmp.PassedBaseline, cmp.PassedCurrent, cmp.PassedDelta,
				cmp.HardChecks.BaselinePassed, cmp.HardChecks.BaselineTotal, cmp.HardChecks.Passed, cmp.HardChecks.Total, outputs)
			for _, breach := range cmp.Breaches {
				fmt.Fprintf(w, "  BREACH: %s\n", breach)
			}
			for _, d := range cmp.Cases {
				line := fmt.Sprintf("  %-10s %s", d.Delta, d.ID)
				if d.BaselineStatus != "" && d.Delta != "new" && d.Delta != "missing" {
					line += fmt.Sprintf(" (%s -> %s)", d.BaselineStatus, d.Status)
				}
				if d.OutputChanged {
					line += " [output changed]"
				}
				fmt.Fprintln(w, line)
				for _, ch := range d.ChecksChanged {
					fmt.Fprintf(w, "      %s\n", ch)
				}
			}
		}
	}
}

func skippedChecks(cases []CaseReport) int {
	n := 0
	for _, c := range cases {
		for _, ch := range c.Checks {
			if ch.Skipped {
				n++
			}
		}
	}
	return n
}

// skippedDetail is the host note of the first skipped check, for example
// "value recorded on linux-amd64-cpu, not compared on darwin-arm64-cpu".
func skippedDetail(cases []CaseReport) string {
	for _, c := range cases {
		for _, ch := range c.Checks {
			if ch.Skipped {
				return strings.TrimPrefix(ch.Detail, "runs agree; ")
			}
		}
	}
	return ""
}
