package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

type artifactReport struct {
	Version   string `json:"version"`
	Target    string `json:"target"`
	Name      string `json:"name"`
	Size      int64  `json:"size"`
	Digest    string `json:"sha256"`
	DigestSrc string `json:"digest_source"`
	URL       string `json:"url,omitempty"`
	Local     string `json:"local,omitempty"`
}

type headerSection struct {
	Compared    int          `json:"compared"`
	Missing     int          `json:"missing"`
	MissingSyms []string     `json:"missing_symbols,omitempty"`
	Changed     []declChange `json:"changed,omitempty"`
	Problems    []string     `json:"problems,omitempty"`
	Note        string       `json:"note,omitempty"`
}

type layoutSection struct {
	Checked  int               `json:"checked"`
	Changed  []layoutChange    `json:"changed,omitempty"`
	Broken   map[string]string `json:"broken,omitempty"`
	Note     string            `json:"note,omitempty"`
	PinProbe map[string]string `json:"-"`
}

type behaviorSection struct {
	Checks map[string]behaviorCheck `json:"checks"`
	Skips  []string                 `json:"skips,omitempty"`
	Notes  []string                 `json:"notes,omitempty"`
}

type integrationStep struct {
	Command string `json:"command"`
	Status  string `json:"status"` // PASS, FAIL, SKIP
	Output  string `json:"output,omitempty"`
}

type integrationSection struct {
	Ran   bool              `json:"ran"`
	Steps []integrationStep `json:"steps,omitempty"`
}

type report struct {
	Version     string              `json:"version"`
	Pin         string              `json:"pin"`
	Target      string              `json:"target"`
	Generated   string              `json:"generated"`
	Source      string              `json:"source"`
	Verdict     string              `json:"verdict"`
	Reasons     []string            `json:"reasons"`
	FollowUps   []string            `json:"follow_ups"`
	Artifacts   []artifactReport    `json:"artifacts,omitempty"`
	Symbols     []symbolDiff        `json:"symbols,omitempty"`
	Headers     *headerSection      `json:"headers,omitempty"`
	Layout      *layoutSection      `json:"layout,omitempty"`
	Binding     *bindingSection     `json:"binding,omitempty"`
	Behavior    *behaviorSection    `json:"behavior,omitempty"`
	Integration *integrationSection `json:"integration,omitempty"`
	Notes       []string            `json:"notes,omitempty"`
}

func (r *report) write(dir string) (string, string, error) {
	if err := os.MkdirAll(dir, 0755); err != nil {
		return "", "", err
	}
	md := filepath.Join(dir, "report.md")
	js := filepath.Join(dir, "report.json")
	if err := os.WriteFile(md, []byte(r.markdown()), 0644); err != nil {
		return "", "", err
	}
	data, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return "", "", err
	}
	if err := os.WriteFile(js, append(data, '\n'), 0644); err != nil {
		return "", "", err
	}
	return md, js, nil
}

func (r *report) markdown() string {
	var b strings.Builder
	fmt.Fprintf(&b, "# llama.cpp upgrade check: %s\n\n", r.Version)
	fmt.Fprintf(&b, "- Pinned version: `%s`\n", r.Pin)
	fmt.Fprintf(&b, "- Target: `%s`\n", r.Target)
	fmt.Fprintf(&b, "- Candidate source: %s\n", r.Source)
	fmt.Fprintf(&b, "- Generated: %s\n", r.Generated)
	fmt.Fprintf(&b, "- **Verdict: %s**\n\n", r.Verdict)
	if len(r.Reasons) > 0 {
		b.WriteString("## Verdict reasons\n\n")
		for _, s := range r.Reasons {
			fmt.Fprintf(&b, "- %s\n", s)
		}
		b.WriteString("\n")
	}
	if len(r.Artifacts) > 0 {
		b.WriteString("## Release artifacts\n\n")
		b.WriteString("| asset | size | SHA-256 | source |\n|---|---:|---|---|\n")
		for _, a := range r.Artifacts {
			fmt.Fprintf(&b, "| `%s` | %d | `%s` | %s |\n", a.Name, a.Size, a.Digest, a.DigestSrc)
		}
		b.WriteString("\n")
	}
	if len(r.Symbols) > 0 {
		b.WriteString("## Symbols\n\n")
		b.WriteString("| library | required present | removed | added (bound prefixes) | optional missing |\n|---|---:|---|---:|---|\n")
		for _, s := range r.Symbols {
			removed := "0"
			if len(s.Removed) > 0 {
				removed = fmt.Sprintf("%d: `%s`", len(s.Removed), strings.Join(s.Removed, "`, `"))
			}
			if s.LoadError != "" {
				removed = "library not inspected: " + s.LoadError
			}
			fmt.Fprintf(&b, "| `%s` | %d | %s | %d | %d |\n", s.Library, s.Present, removed, s.AddedAll, len(s.Optional))
			if len(s.Added) > 0 {
				fmt.Fprintf(&b, "\n  Added sample: `%s`\n\n", strings.Join(s.Added, "`, `"))
			}
			if len(s.Optional) > 0 {
				fmt.Fprintf(&b, "\n  Optional missing: `%s`\n\n", strings.Join(s.Optional, "`, `"))
			}
		}
		b.WriteString("\n")
	}
	if r.Headers != nil {
		b.WriteString("## Header signatures\n\n")
		if r.Headers.Note != "" {
			fmt.Fprintf(&b, "%s\n\n", r.Headers.Note)
		}
		if r.Headers.Note == "" {
			fmt.Fprintf(&b, "Compared %d declarations; %d not declared in the scanned headers; %d changed.\n\n", r.Headers.Compared, r.Headers.Missing, len(r.Headers.Changed))
			for _, c := range r.Headers.Changed {
				fmt.Fprintf(&b, "- `%s`\n  - pin: `%s`\n  - candidate: `%s`\n", c.Symbol, truncate(c.Pin, 300), truncate(c.Next, 300))
			}
			if len(r.Headers.MissingSyms) > 0 {
				fmt.Fprintf(&b, "- %d required symbols have no declaration in the scanned headers: `%s`\n", len(r.Headers.MissingSyms), strings.Join(r.Headers.MissingSyms, "`, `"))
			}
		}
		for _, p := range r.Headers.Problems {
			fmt.Fprintf(&b, "- header problem: %s\n", p)
		}
		b.WriteString("\n")
	}
	if r.Layout != nil {
		b.WriteString("## Struct layout\n\n")
		if r.Layout.Note != "" {
			fmt.Fprintf(&b, "%s\n\n", r.Layout.Note)
		}
		if r.Layout.Note == "" {
			fmt.Fprintf(&b, "Compiled probe checked %d struct/field values; %d changed", r.Layout.Checked, len(r.Layout.Changed))
			if len(r.Layout.Broken) > 0 {
				fmt.Fprintf(&b, "; %d structs failed to compile", len(r.Layout.Broken))
			}
			b.WriteString(".\n\n")
		}
		for _, c := range r.Layout.Changed {
			fmt.Fprintf(&b, "- `%s`: pin %s, candidate %s\n", c.Key, c.Pin, c.Next)
		}
		keys := make([]string, 0, len(r.Layout.Broken))
		for k := range r.Layout.Broken {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			fmt.Fprintf(&b, "- `%s` failed: %s\n", k, truncate(r.Layout.Broken[k], 500))
		}
		b.WriteString("\n")
	}
	if r.Binding != nil {
		b.WriteString("## Self-owned binding\n\n")
		fmt.Fprintf(&b, "- **%s** — %s\n\n", r.Binding.Status, r.Binding.Detail)
	}
	if r.Behavior != nil {
		b.WriteString("## Behaviour baseline\n\n")
		keys := []string{"chat", "embedding", "vision", "audio"}
		for _, k := range keys {
			c, ok := r.Behavior.Checks[k]
			if !ok {
				continue
			}
			fmt.Fprintf(&b, "- **%s: %s** — %s\n", k, c.Status, c.Detail)
			for _, n := range c.Notes {
				fmt.Fprintf(&b, "  - %s\n", n)
			}
		}
		for _, s := range r.Behavior.Skips {
			fmt.Fprintf(&b, "- skipped %s\n", s)
		}
		b.WriteString("\n")
	}
	if r.Integration != nil {
		b.WriteString("## Integration gate\n\n")
		if !r.Integration.Ran {
			b.WriteString("Not run. Run the candidate explicitly before moving the pin:\n\n```sh\n")
			for _, s := range r.Integration.Steps {
				fmt.Fprintf(&b, "%s\n", s.Command)
			}
			b.WriteString("```\n\n")
		} else {
			for _, s := range r.Integration.Steps {
				fmt.Fprintf(&b, "- %s: `%s`\n", s.Status, s.Command)
				if s.Output != "" {
					fmt.Fprintf(&b, "\n```\n%s\n```\n", s.Output)
				}
			}
			b.WriteString("\n")
		}
	}
	if len(r.FollowUps) > 0 {
		b.WriteString("## Follow-ups\n\n")
		for _, s := range r.FollowUps {
			fmt.Fprintf(&b, "- %s\n", s)
		}
		b.WriteString("\n")
	}
	if len(r.Notes) > 0 {
		b.WriteString("## Notes\n\n")
		for _, s := range r.Notes {
			fmt.Fprintf(&b, "- %s\n", s)
		}
		b.WriteString("\n")
	}
	return b.String()
}
