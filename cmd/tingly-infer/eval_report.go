package main

// eval-report compares committed or ad-hoc baseline files (quality baselines
// and local performance reports) and prints a deterministic Markdown, CSV or
// JSON table. It is read-only: input baselines are never modified.

import (
	"bytes"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/tingly-dev/tingly-infer/internal/atomicfile"
	"github.com/tingly-dev/tingly-infer/internal/evalreport"
)

type evalReportExitError struct {
	code int
	msg  string
}

func (e *evalReportExitError) Error() string { return e.msg }

// stringListFlag collects repeatable flag values.
type stringListFlag []string

func (s *stringListFlag) String() string { return strings.Join(*s, ",") }

func (s *stringListFlag) Set(v string) error {
	*s = append(*s, v)
	return nil
}

func runEvalReport(args []string, out io.Writer) error {
	fs := flag.NewFlagSet("eval-report", flag.ContinueOnError)
	var flagOut bytes.Buffer
	fs.SetOutput(&flagOut)
	var filesFlag, labelsFlag stringListFlag
	fs.Var(&filesFlag, "files", "baseline file or glob; repeatable or comma-separated (default all eval/baselines/*.json and eval/perf/*.json)")
	fs.Var(&labelsFlag, "label", "column label NAME=FILE|GLOB, or positional NAME; repeatable; comma-separated plain names")
	format := fs.String("format", "auto", "output format: auto (table on a terminal, md when piped or written to --out), table, md, csv or json")
	outPath := fs.String("out", "", "write output to this file (default stdout; - writes stdout)")
	cases := fs.Bool("cases", false, "quality baselines: print per-case pass/fail matrices instead of the summary table")
	fs.Usage = func() {
		fmt.Fprintln(&flagOut, "usage: tingly-infer eval-report [--files <path|glob>]... [--label NAME=PATH]... [--format auto|table|md|csv|json] [--out <file>] [--cases]")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			_, _ = out.Write(flagOut.Bytes())
			return nil
		}
		return &evalReportExitError{code: 2, msg: err.Error()}
	}
	if fs.NArg() > 0 {
		return &evalReportExitError{code: 2, msg: fmt.Sprintf("unexpected arguments: %s", strings.Join(fs.Args(), " "))}
	}
	switch *format {
	case "auto", evalreport.FormatTable, evalreport.FormatMarkdown, evalreport.FormatCSV, evalreport.FormatJSON:
	default:
		return &evalReportExitError{code: 2, msg: fmt.Sprintf("--format must be auto, table, md, csv or json, got %q", *format)}
	}
	effectiveFormat := *format
	if effectiveFormat == "auto" {
		effectiveFormat = evalreport.FormatMarkdown
		if *outPath == "" || *outPath == "-" {
			if isTerminalWriter(out) {
				effectiveFormat = evalreport.FormatTable
			}
		}
	}

	patterns := splitFileList(filesFlag)
	var resolved []string
	var err error
	if len(patterns) == 0 {
		resolved, err = evalreport.DefaultFiles()
	} else {
		resolved, err = evalreport.Expand(patterns, true)
		if err == nil && len(resolved) == 0 {
			err = errors.New("no baseline files matched --files")
		}
	}
	if err != nil {
		return &evalReportExitError{code: 1, msg: err.Error()}
	}

	labels := splitLabelList(labelsFlag)
	labeled, err := evalreport.AssignLabels(resolved, labels)
	if err != nil {
		return &evalReportExitError{code: 2, msg: err.Error()}
	}
	coll, err := evalreport.Load(labeled)
	if err != nil {
		return &evalReportExitError{code: 1, msg: err.Error()}
	}
	data, err := evalreport.Render(coll, evalreport.RenderOptions{Format: effectiveFormat, Cases: *cases})
	if err != nil {
		return &evalReportExitError{code: 1, msg: err.Error()}
	}
	if *outPath != "" && *outPath != "-" {
		for _, in := range resolved {
			if sameEvalReportPath(in, *outPath) {
				return &evalReportExitError{code: 2, msg: fmt.Sprintf("refusing to overwrite input baseline %s with --out; pass another path", in)}
			}
		}
		if dir := filepath.Dir(*outPath); dir != "." && dir != "" {
			if err := os.MkdirAll(dir, 0o755); err != nil {
				return &evalReportExitError{code: 1, msg: err.Error()}
			}
		}
		if err := atomicfile.WriteFile(*outPath, data, 0o644); err != nil {
			return &evalReportExitError{code: 1, msg: err.Error()}
		}
		return nil
	}
	if _, err := out.Write(data); err != nil {
		return &evalReportExitError{code: 1, msg: err.Error()}
	}
	return nil
}

// splitFileList expands --files values into patterns. A value is tried as a
// single path or glob first; when it contains commas, each comma-delimited
// prefix that resolves to an existing file/glob is taken greedily so filenames
// containing commas still work inside comma-separated lists. If no prefix
// resolves, commas are treated as plain separators so errors name each pattern.
func splitFileList(vals []string) []string {
	var out []string
	for _, v := range vals {
		rest := strings.TrimSpace(v)
		if rest == "" {
			continue
		}
		if !strings.Contains(rest, ",") {
			out = append(out, rest)
			continue
		}
		for rest != "" {
			if _, err := evalreport.Expand([]string{rest}, true); err == nil {
				out = append(out, rest)
				break
			}
			var commas []int
			for i := 0; i < len(rest); i++ {
				if rest[i] == ',' {
					commas = append(commas, i)
				}
			}
			matched := false
			for _, pos := range commas {
				prefix := strings.TrimSpace(rest[:pos])
				if prefix == "" {
					continue
				}
				if _, err := evalreport.Expand([]string{prefix}, true); err == nil {
					out = append(out, prefix)
					rest = strings.TrimSpace(rest[pos+1:])
					matched = true
					break
				}
			}
			if matched {
				continue
			}
			for _, part := range strings.Split(rest, ",") {
				part = strings.TrimSpace(part)
				if part != "" {
					out = append(out, part)
				}
			}
			break
		}
	}
	return out
}

// splitLabelList keeps "NAME=GLOB" specs intact (a glob may contain commas)
// and splits plain positional label lists on commas.
func splitLabelList(vals []string) []string {
	var out []string
	for _, v := range vals {
		if strings.Contains(v, "=") {
			if s := strings.TrimSpace(v); s != "" {
				out = append(out, s)
			}
			continue
		}
		for _, part := range strings.Split(v, ",") {
			part = strings.TrimSpace(part)
			if part != "" {
				out = append(out, part)
			}
		}
	}
	return out
}

// sameEvalReportPath reports whether two paths name the same file, comparing
// cleaned absolute paths and, when both exist, the underlying file identity.
func sameEvalReportPath(a, b string) bool {
	absA, errA := filepath.Abs(a)
	absB, errB := filepath.Abs(b)
	if errA == nil && errB == nil && filepath.Clean(absA) == filepath.Clean(absB) {
		return true
	}
	infoA, errA := os.Stat(a)
	infoB, errB := os.Stat(b)
	return errA == nil && errB == nil && os.SameFile(infoA, infoB)
}

// isTerminalWriter reports whether w is an interactive terminal stream, so
// the default format can pick the compact table for a shell and Markdown when
// piped, redirected or sent to a non-terminal character device such as /dev/null.
func isTerminalWriter(w io.Writer) bool {
	f, ok := w.(*os.File)
	if !ok {
		return false
	}
	return isTerminalFile(f)
}
