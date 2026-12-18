package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/tingly-dev/tingly-infer/internal/parity"
	"github.com/tingly-dev/tingly-infer/internal/parity/engines"
)

// The behaviour gate reuses the repository's recorded parity baseline, so an
// upgrade and the normal test gate compare a candidate library with exactly
// the same reference outputs.

// behaviorCheck is one surface's verdict in the upgrade report.
type behaviorCheck struct {
	Status string   `json:"status"` // PASS, FAIL, SKIP, ERROR
	Detail string   `json:"detail"`
	Notes  []string `json:"notes,omitempty"`
}

// short abbreviates a digest for a report line.
func short(s string) string {
	if len(s) <= 12 {
		return s
	}
	return s[:12]
}

// setParityEnv lets the parity suite resolve its model paths from the upgrade
// flags. Values already in the environment win when a flag is empty.
func setParityEnv(o options) error {
	for _, pair := range [][2]string{
		{"TINGLY_QWEN", o.model},
		{"TINGLY_EMBED", o.embed},
		{"TINGLY_VLM", o.vlm},
		{"TINGLY_MMPROJ", o.mmproj},
		{"TINGLY_QWEN3", o.qwen3},
		{"TINGLY_LORA", o.lora},
	} {
		if pair[1] == "" {
			continue
		}
		if err := os.Setenv(pair[0], pair[1]); err != nil {
			return err
		}
	}
	return nil
}

// runParityCheck runs the recorded baseline suite against dir and groups the
// case results into the report's chat, embedding, vision and audio sections.
func runParityCheck(ctx context.Context, dir string, o options) (map[string]behaviorCheck, []string, error) {
	if err := setParityEnv(o); err != nil {
		return nil, nil, err
	}
	runner := parity.Runner{
		Engines: engines.Registry(), Library: dir, Table: os.Stderr, Report: io.Discard,
		BaselinePath: o.baseline, LaxRequired: true,
	}
	rep, err := runner.RunFile(ctx, o.suite)
	if err != nil {
		return nil, nil, err
	}
	groups := map[string][]parity.CaseReport{}
	var skips []string
	for _, c := range rep.Cases {
		group := caseGroup(c.Name, c.Kind)
		groups[group] = append(groups[group], c)
		if c.Status == "skip" {
			skips = append(skips, group+": "+c.Reason)
		}
	}
	checks := make(map[string]behaviorCheck, len(groups))
	for group, cases := range groups {
		checks[group] = aggregateCases(cases)
	}
	return checks, skips, nil
}

// caseGroup maps a case to the report surface it exercises.
func caseGroup(name, kind string) string {
	switch {
	case kind == "embed" || strings.Contains(name, "embed"):
		return "embedding"
	case strings.Contains(name, "vision"):
		return "vision"
	case strings.Contains(name, "audio"):
		return "audio"
	default:
		return "chat"
	}
}

func aggregateCases(cases []parity.CaseReport) behaviorCheck {
	var passed, skipped, failed []string
	for _, c := range cases {
		switch c.Status {
		case "pass":
			passed = append(passed, c.Name)
		case "skip":
			skipped = append(skipped, c.Name+": "+c.Reason)
		default:
			detail := c.Reason
			if c.FirstDivergence != nil {
				detail = c.FirstDivergence.Error()
			}
			failed = append(failed, c.Name+": "+detail)
		}
	}
	if len(failed) > 0 {
		return behaviorCheck{Status: "FAIL", Detail: strings.Join(failed, "; ")}
	}
	if len(passed) == 0 {
		detail := "no case ran"
		if len(skipped) > 0 {
			detail = skipped[0]
		}
		return behaviorCheck{Status: "SKIP", Detail: detail}
	}
	c := behaviorCheck{Status: "PASS", Detail: fmt.Sprintf("%d case(s) matched the baseline", len(passed))}
	if len(skipped) > 0 {
		c.Notes = append(c.Notes, "skipped: "+strings.Join(skipped, "; "))
	}
	return c
}

// recordBaseline writes the parity reference outputs from the pinned runtime.
// It records to a temporary file first and refuses to drop a committed case
// whose assets are missing now, unless -force-baseline was passed.
func recordBaseline(ctx context.Context, o options) error {
	if _, err := os.Stat(o.pinLib); err != nil {
		return fmt.Errorf("pinned library: %w", err)
	}
	if err := setParityEnv(o); err != nil {
		return err
	}
	old := map[string]bool{}
	if data, err := os.ReadFile(o.baseline); err == nil {
		var b parity.Baseline
		if err := json.Unmarshal(data, &b); err != nil {
			return fmt.Errorf("%s: %w", o.baseline, err)
		}
		for name := range b.Cases {
			old[name] = true
		}
	} else if !os.IsNotExist(err) {
		return err
	}
	tmp := o.baseline + ".tmp"
	defer os.Remove(tmp)
	runner := parity.Runner{
		Engines: engines.Registry(), Library: o.pinLib, Table: os.Stderr, Report: io.Discard,
		BaselinePath: tmp, WriteBaseline: true,
	}
	rep, err := runner.RunFile(ctx, o.suite)
	if err != nil {
		return err
	}
	if rep.Passed == 0 {
		return errors.New("no parity case ran; set TINGLY_QWEN (and the optional model variables) before recording")
	}
	data, err := os.ReadFile(tmp)
	if err != nil {
		return err
	}
	var next parity.Baseline
	if err := json.Unmarshal(data, &next); err != nil {
		return err
	}
	var missing []string
	for name := range old {
		if _, ok := next.Cases[name]; !ok {
			missing = append(missing, name)
		}
	}
	if len(missing) > 0 && !o.forceBase {
		return fmt.Errorf("refusing to drop baseline records %s; set the missing model variables or pass -force-baseline", strings.Join(missing, ", "))
	}
	if err := os.Rename(tmp, o.baseline); err != nil {
		return err
	}
	fmt.Println("baseline written:", o.baseline)
	return nil
}

// modelExists reports whether a configured model path is present.
func modelExists(path string) bool {
	if path == "" {
		return false
	}
	_, err := os.Stat(path)
	return err == nil
}
