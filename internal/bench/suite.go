package bench

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/internal/artifact"
	"github.com/tingly-dev/tingly-infer/limitread"
)

// maxSuiteBytes bounds a benchmark suite descriptor. It names models and
// cases but holds no weights; 8 MiB is far above any real suite.
const maxSuiteBytes = 8 << 20

type Model struct {
	Name     string `json:"name"`
	Path     string `json:"path"`
	SHA256   string `json:"sha256,omitempty"`
	Uncached bool   `json:"uncached,omitempty"`
}

type Case struct {
	Name      string          `json:"name"`
	Messages  []infer.Message `json:"messages"`
	MaxTokens int             `json:"max_tokens"`
	Contains  string          `json:"contains,omitempty"`
}

type Suite struct {
	Models []Model `json:"models"`
	Cases  []Case  `json:"cases"`
}

var label = regexp.MustCompile(`^[a-zA-Z0-9][a-zA-Z0-9._-]{0,95}$`)
var digest = regexp.MustCompile(`^[a-f0-9]{64}$`)

func parse(data []byte) (Suite, error) {
	var s Suite
	d := json.NewDecoder(bytes.NewReader(data))
	d.DisallowUnknownFields()
	if err := d.Decode(&s); err != nil {
		return s, err
	}
	if d.Decode(new(any)) != io.EOF || len(s.Models) == 0 || len(s.Cases) == 0 {
		return s, errors.New("expected one suite with models and cases")
	}
	models, cases := map[string]bool{}, map[string]bool{}
	for _, m := range s.Models {
		if !label.MatchString(m.Name) || models[m.Name] || strings.TrimSpace(m.Path) == "" || (m.SHA256 != "" && !digest.MatchString(m.SHA256)) {
			return s, fmt.Errorf("invalid or duplicate model %q", m.Name)
		}
		models[m.Name] = true
	}
	for _, c := range s.Cases {
		if !label.MatchString(c.Name) || cases[c.Name] || c.MaxTokens < 1 || c.MaxTokens > 8192 || len(c.Messages) == 0 {
			return s, fmt.Errorf("invalid or duplicate case %q", c.Name)
		}
		cases[c.Name] = true
	}
	return s, nil
}

// Run loads one model at a time. A failing case stops the run and still
// releases the current model before returning.
func Run(out io.Writer, path, host string, opts infer.CPUOptions, pinned bool, rounds int, timeout time.Duration) error {
	data, err := limitread.File(path, maxSuiteBytes)
	if err != nil {
		return err
	}
	suite, err := parse(data)
	if err != nil {
		return err
	}
	open := infer.Open
	if pinned {
		open = infer.OpenPinned
	}
	for _, m := range suite.Models {
		if err := suite.runModel(out, filepath.Dir(path), host, m, opts, open, rounds, timeout); err != nil {
			return fmt.Errorf("model %s: %w", m.Name, err)
		}
	}
	return nil
}

type opener func(string, infer.CPUOptions) (*infer.Runtime, error)

func (s Suite) runModel(out io.Writer, dir, host string, m Model, opts infer.CPUOptions, open opener, rounds int, timeout time.Duration) (err error) {
	file := m.Path
	if !filepath.IsAbs(file) {
		file = filepath.Join(dir, file)
	}
	opts.PrefixSlots = 1
	if m.Uncached {
		opts.PrefixSlots = 0
	}
	start := time.Now()
	r, err := open(file, opts)
	load := time.Since(start)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, r.Close()) }()
	if m.SHA256 != "" && m.SHA256 != r.ModelInfo().SHA256 {
		return errors.New("unexpected digest")
	}
	row := record{Schema: artifact.BenchSuiteSchema, Label: m.Name, Host: host, Workloads: len(s.Models) * len(s.Cases)}
	for _, c := range s.Cases {
		if err := measure(out, r, load, rounds, timeout, c, row); err != nil {
			return fmt.Errorf("case %s: %w", c.Name, err)
		}
	}
	return nil
}
