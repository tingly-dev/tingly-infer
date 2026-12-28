package main

import (
	"fmt"
	"io"
	"os"
	"regexp"
	"strings"
)

// console prints one compact line per step. On a terminal a running step
// shows a transient "… id" line that the result overwrites.
type console struct {
	w       io.Writer
	tty     bool
	verbose bool
}

func newConsole(w io.Writer, verbose bool) *console {
	c := &console{w: w, verbose: verbose}
	if f, ok := w.(*os.File); ok && !verbose {
		if st, err := f.Stat(); err == nil && st.Mode()&os.ModeCharDevice != 0 {
			c.tty = true
		}
	}
	return c
}

func (c *console) running(id string) {
	switch {
	case c.tty:
		fmt.Fprintf(c.w, "  … %s", id)
	case c.verbose:
		fmt.Fprintf(c.w, "==> %s\n", id)
	}
}

func (c *console) clear() {
	if c.tty {
		fmt.Fprint(c.w, "\r\033[K")
	}
}

// result prints the step line and, for problems, a short excerpt.
func (c *console) result(s *Step) {
	c.clear()
	mark := map[string]string{StatusPass: "✓", StatusFail: "✗", StatusKnown: "~", StatusSkip: "!"}[s.Status]
	line := fmt.Sprintf("  %s %-25s %7s", mark, s.ID, s.Duration)
	switch {
	case s.Status == StatusSkip:
		line = fmt.Sprintf("  ! %-25s %7s  skipped: %s", s.ID, "", truncate(s.Reason, 110))
	case s.Status == StatusFail && s.Reason != "":
		line += "  " + truncate(s.Reason, 100)
	default:
		if h := s.Headline(); h != "" {
			line += "  " + truncate(h, 100)
		}
	}
	fmt.Fprintln(c.w, line)
	if s.Status == StatusFail {
		for _, l := range s.Excerpt {
			fmt.Fprintf(c.w, "      %s\n", truncate(l, 160))
		}
		if s.Log != "" {
			fmt.Fprintf(c.w, "      full log: %s\n", s.Log)
		}
	}
	if s.Status == StatusKnown {
		for _, k := range s.Known {
			fmt.Fprintf(c.w, "      known: %s\n", truncate(k, 150))
		}
	}
}

// Headline is the single most useful metric of a step.
func (s *Step) Headline() string {
	var rates []string
	for _, k := range sortedKeys(s.Metrics) {
		if strings.HasPrefix(k, "pass_rate.") {
			v, _, _ := strings.Cut(s.Metrics[k], " ")
			rates = append(rates, strings.TrimPrefix(k, "pass_rate.")+" "+v)
		}
	}
	if len(rates) > 0 {
		return strings.Join(rates, " · ")
	}
	for _, prefix := range []string{"tok_s.", "placement", "predict.", "tests", "packages", "profile", "devices"} {
		for _, k := range sortedKeys(s.Metrics) {
			if strings.HasPrefix(k, prefix) {
				v := s.Metrics[k]
				switch {
				case strings.HasPrefix(k, "tok_s."):
					return strings.TrimPrefix(k, "tok_s.") + " " + v + " tok/s"
				case strings.HasPrefix(k, "predict."):
					var parts []string
					for _, k2 := range sortedKeys(s.Metrics) {
						if strings.HasPrefix(k2, "predict.") {
							parts = append(parts, strings.TrimPrefix(k2, "predict.")+" "+s.Metrics[k2])
						}
					}
					return strings.Join(parts, " · ")
				case k == "profile":
					return "profile " + v + " · " + s.Metrics["runtime"]
				case k == "devices":
					return v + " device(s)"
				case k == "tests":
					return "tests: " + v
				}
				return v
			}
		}
	}
	return ""
}

var reRelevant = regexp.MustCompile(`(?i)(^--- FAIL|^FAIL\b|panic:|fatal|error|breach|regress|cannot|not found|denied|refused|timed? ?out|_test\.go:\d+:|exit status)`)

// excerpt picks at most max relevant lines (failures and errors) from a
// command's output, falling back to its last lines.
func excerpt(lines []string, max int) []string {
	var out []string
	seen := map[string]bool{}
	for _, l := range lines {
		t := strings.TrimSpace(l)
		if t == "" || seen[t] || !reRelevant.MatchString(t) {
			continue
		}
		seen[t] = true
		out = append(out, t)
	}
	if len(out) > max {
		return out[:max]
	}
	if len(out) > 0 {
		return out
	}
	for _, l := range lines {
		if t := strings.TrimSpace(l); t != "" {
			out = append(out, t)
		}
	}
	if len(out) > max {
		out = out[len(out)-max:]
	}
	return out
}
