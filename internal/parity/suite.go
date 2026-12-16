package parity

import (
	"bytes"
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
	"regexp"
	"strings"

	"go.yaml.in/yaml/v3"

	"github.com/tingly-dev/tingly-infer/hfcache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
)

const (
	// SuiteSchema identifies the YAML case format.
	SuiteSchema = "tingly-infer/parity-v1"

	// maxTokens bounds one generated answer. Parity cases are deliberately
	// short; the limit keeps a hung engine from running for minutes.
	maxTokens = 4096
)

var label = regexp.MustCompile(`^[a-zA-Z0-9][a-zA-Z0-9._-]{0,95}$`)

// kinds lists the case families the harness knows how to execute.
var kinds = map[string]bool{
	"chat":       true,
	"completion": true,
	"prefix":     true,
	"offload":    true,
	"embed":      true,
	"media":      true,
}

// Suite is one YAML case file.
type Suite struct {
	Schema    string               `yaml:"schema"`
	Engines   EnginePair           `yaml:"engines"`
	Tolerance Tolerance            `yaml:"tolerance"`
	Models    map[string]ModelSpec `yaml:"models"`
	Cases     []Case               `yaml:"cases"`
	// Required names cases that must execute: a skip is reported as a failure.
	// It lets a migration gate distinguish a known-missing surface from a case
	// that silently stopped running.
	Required []string `yaml:"required"`

	Dir string `yaml:"-"` // directory used to resolve relative paths
}

type EnginePair struct {
	A string `yaml:"a" json:"a"`
	B string `yaml:"b" json:"b"`
}

// Model describes one local checkpoint. Missing environment variables or files
// make the cases that use the model skip with a clear reason.
type ModelSpec struct {
	Path       string `yaml:"path"`
	Projector  string `yaml:"projector"`
	Context    int    `yaml:"context"`
	Threads    int    `yaml:"threads"`
	Embeddings bool   `yaml:"embeddings"`
	Encoder    bool   `yaml:"encoder"`
}

// Tolerance fixes how close two engines must be. Logits and embeddings are
// compared element-wise with |a-b| <= Abs + Rel*max(|a|,|b|) and with a minimum
// cosine similarity. Zero values take the defaults.
type Tolerance struct {
	LogitAbs        float64 `yaml:"logit_abs"`
	LogitRel        float64 `yaml:"logit_rel"`
	Cosine          float64 `yaml:"cosine"`
	EmbeddingAbs    float64 `yaml:"embedding_abs"`
	EmbeddingRel    float64 `yaml:"embedding_rel"`
	EmbeddingCosine float64 `yaml:"embedding_cosine"`
}

// DefaultTolerance is sized for float16 accumulation differences between two
// bindings that evaluate the same GGUF with the same library.
func DefaultTolerance() Tolerance {
	return Tolerance{
		LogitAbs: 1e-2, LogitRel: 1e-2, Cosine: 0.9999,
		EmbeddingAbs: 1e-3, EmbeddingRel: 1e-3, EmbeddingCosine: 0.99999,
	}
}

// withDefaults fills zero fields with the baseline tolerance.
func (t Tolerance) withDefaults() Tolerance {
	d := DefaultTolerance()
	if t.LogitAbs == 0 {
		t.LogitAbs = d.LogitAbs
	}
	if t.LogitRel == 0 {
		t.LogitRel = d.LogitRel
	}
	if t.Cosine == 0 {
		t.Cosine = d.Cosine
	}
	if t.EmbeddingAbs == 0 {
		t.EmbeddingAbs = d.EmbeddingAbs
	}
	if t.EmbeddingRel == 0 {
		t.EmbeddingRel = d.EmbeddingRel
	}
	if t.EmbeddingCosine == 0 {
		t.EmbeddingCosine = d.EmbeddingCosine
	}
	return t
}

// overlay applies only the fields the case set on top of the suite values.
func (t Tolerance) overlay(base Tolerance) Tolerance {
	if t.LogitAbs > 0 {
		base.LogitAbs = t.LogitAbs
	}
	if t.LogitRel > 0 {
		base.LogitRel = t.LogitRel
	}
	if t.Cosine > 0 {
		base.Cosine = t.Cosine
	}
	if t.EmbeddingAbs > 0 {
		base.EmbeddingAbs = t.EmbeddingAbs
	}
	if t.EmbeddingRel > 0 {
		base.EmbeddingRel = t.EmbeddingRel
	}
	if t.EmbeddingCosine > 0 {
		base.EmbeddingCosine = t.EmbeddingCosine
	}
	return base
}

func (t Tolerance) validate() error {
	values := []struct {
		name string
		v    float64
	}{
		{"logit_abs", t.LogitAbs}, {"logit_rel", t.LogitRel}, {"cosine", t.Cosine},
		{"embedding_abs", t.EmbeddingAbs}, {"embedding_rel", t.EmbeddingRel},
		{"embedding_cosine", t.EmbeddingCosine},
	}
	for _, x := range values {
		if math.IsNaN(x.v) || math.IsInf(x.v, 0) || x.v < 0 {
			return fmt.Errorf("tolerance %s must be a finite non-negative number", x.name)
		}
	}
	return nil
}

// Case is one workload. Kind selects which fields apply.
type Case struct {
	Name        string    `yaml:"name"`
	Model       string    `yaml:"model"`
	Kind        string    `yaml:"kind"`
	Prompt      string    `yaml:"prompt"`
	ReusePrefix string    `yaml:"reuse_prefix"`
	Messages    []Message `yaml:"messages"`
	Tools       []Tool    `yaml:"tools"`
	ToolChoice  any       `yaml:"tool_choice"`
	Thinking    bool      `yaml:"thinking"`
	Texts       []string  `yaml:"texts"`
	Media       []string  `yaml:"media"`
	Adapters    []Adapter `yaml:"adapters"`
	MaxTokens   int       `yaml:"max_tokens"`
	AddBOS      *bool     `yaml:"add_bos"`
	KVType      string    `yaml:"kv_type"`

	// VerifyScaleZero re-runs the case with every adapter scale set to zero and
	// requires the generated tokens to match the unadapted run.
	VerifyScaleZero bool `yaml:"verify_scale_zero"`
	// RequireEffect requires the adapted run to differ from the unadapted run,
	// proving the adapter was actually applied.
	RequireEffect bool `yaml:"require_effect"`

	Tolerance *Tolerance `yaml:"tolerance"`
}

// Message mirrors contracts.Message with YAML-friendly tool history.
type Message struct {
	Role       string     `yaml:"role"`
	Content    string     `yaml:"content"`
	ToolCallID string     `yaml:"tool_call_id"`
	ToolCalls  []ToolCall `yaml:"tool_calls"`
}

type ToolCall struct {
	ID       string `yaml:"id"`
	Type     string `yaml:"type"`
	Function struct {
		Name      string `yaml:"name"`
		Arguments string `yaml:"arguments"`
	} `yaml:"function"`
}

// Tool mirrors contracts.Tool but keeps parameters as YAML so case files stay
// readable. They are marshaled back to JSON for the production path.
type Tool struct {
	Type     string `yaml:"type"`
	Function struct {
		Name        string         `yaml:"name"`
		Description string         `yaml:"description"`
		Parameters  map[string]any `yaml:"parameters"`
		Strict      bool           `yaml:"strict"`
	} `yaml:"function"`
}

func (m Message) contract() contracts.Message {
	out := contracts.Message{Role: m.Role, Content: m.Content, ToolCallID: m.ToolCallID}
	for _, c := range m.ToolCalls {
		var call contracts.ToolCall
		call.ID, call.Type = c.ID, c.Type
		call.Function.Name, call.Function.Arguments = c.Function.Name, c.Function.Arguments
		out.ToolCalls = append(out.ToolCalls, call)
	}
	return out
}

func (t Tool) contract() (contracts.Tool, error) {
	var out contracts.Tool
	out.Type = t.Type
	out.Function.Name = t.Function.Name
	out.Function.Description = t.Function.Description
	out.Function.Strict = t.Function.Strict
	if t.Function.Parameters != nil {
		raw, err := json.Marshal(t.Function.Parameters)
		if err != nil {
			return out, err
		}
		out.Function.Parameters = raw
	}
	return out, nil
}

// Load reads, validates and resolves a suite file. Relative paths are joined to
// the suite's directory; ${VAR} references are expanded when the run selects a
// model, so a suite can name assets that live outside the repository.
func Load(path string) (*Suite, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	s, err := Parse(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	s.Dir = filepath.Dir(path)
	return s, nil
}

// Parse decodes and validates a suite. It deliberately rejects unknown fields
// so a typo in a case cannot silently weaken a comparison.
func Parse(r io.Reader) (*Suite, error) {
	var s Suite
	d := yaml.NewDecoder(r)
	d.KnownFields(true)
	if err := d.Decode(&s); err != nil {
		return nil, err
	}
	if err := d.Decode(new(any)); err != io.EOF {
		return nil, errors.New("expected one parity suite")
	}
	if err := s.validate(); err != nil {
		return nil, err
	}
	s.Tolerance = s.Tolerance.withDefaults()
	return &s, nil
}

func (s *Suite) validate() error {
	if s.Schema != SuiteSchema {
		return fmt.Errorf("unsupported schema %q", s.Schema)
	}
	if err := s.Tolerance.validate(); err != nil {
		return err
	}
	if s.Engines.A == "" || s.Engines.B == "" {
		return errors.New("engines a and b are required")
	}
	if len(s.Cases) == 0 {
		return errors.New("suite has no cases")
	}
	if len(s.Models) == 0 {
		return errors.New("suite has no models")
	}
	for name, m := range s.Models {
		if !label.MatchString(name) {
			return fmt.Errorf("invalid model name %q", name)
		}
		if strings.TrimSpace(m.Path) == "" {
			return fmt.Errorf("model %s has no path", name)
		}
		if m.Context < 0 || m.Threads < 0 {
			return fmt.Errorf("model %s has negative context or threads", name)
		}
	}
	seen := map[string]bool{}
	for _, c := range s.Cases {
		if !label.MatchString(c.Name) || seen[c.Name] {
			return fmt.Errorf("invalid or duplicate case %q", c.Name)
		}
		seen[c.Name] = true
		if _, ok := s.Models[c.Model]; !ok {
			return fmt.Errorf("case %s names unknown model %q", c.Name, c.Model)
		}
		if !kinds[c.Kind] {
			return fmt.Errorf("case %s has unknown kind %q", c.Name, c.Kind)
		}
		if c.Kind != "embed" && (c.MaxTokens < 1 || c.MaxTokens > maxTokens) {
			return fmt.Errorf("case %s max_tokens must be 1..%d", c.Name, maxTokens)
		}
		switch c.Kind {
		case "chat":
			if len(c.Messages) == 0 {
				return fmt.Errorf("case %s has no messages", c.Name)
			}
		case "completion":
			if c.Prompt == "" {
				return fmt.Errorf("case %s has no prompt", c.Name)
			}
		case "prefix", "offload":
			if c.Prompt == "" || c.ReusePrefix == "" {
				return fmt.Errorf("case %s needs prompt and reuse_prefix", c.Name)
			}
		case "embed":
			if len(c.Texts) == 0 {
				return fmt.Errorf("case %s has no texts", c.Name)
			}
		case "media":
			if c.Prompt == "" || len(c.Media) == 0 {
				return fmt.Errorf("case %s needs prompt and media", c.Name)
			}
			if c.KVType != "" {
				return fmt.Errorf("case %s: media cases do not select kv_type", c.Name)
			}
		}
		switch c.KVType {
		case "", "f16", "q8_0":
		default:
			return fmt.Errorf("case %s has unsupported kv_type %q", c.Name, c.KVType)
		}
		if c.Kind == "media" && strings.Count(c.Prompt, "{{media}}") != len(c.Media) {
			return fmt.Errorf("case %s needs one {{media}} marker per media file", c.Name)
		}
		if c.Tolerance != nil {
			if err := c.Tolerance.validate(); err != nil {
				return fmt.Errorf("case %s: %w", c.Name, err)
			}
		}
		for _, a := range c.Adapters {
			if strings.TrimSpace(a.Path) == "" {
				return fmt.Errorf("case %s has an adapter without a path", c.Name)
			}
			if a.Scale < 0 || a.Scale > 1 {
				return fmt.Errorf("case %s adapter scale must be in [0,1]", c.Name)
			}
		}
		if len(c.Adapters) > 0 && c.Kind != "completion" {
			return fmt.Errorf("case %s: adapters apply to completion cases only", c.Name)
		}
	}
	required := map[string]bool{}
	for _, name := range s.Required {
		if required[name] {
			return fmt.Errorf("required case %q is listed twice", name)
		}
		if !seen[name] {
			return fmt.Errorf("required case %q is not in the suite", name)
		}
		required[name] = true
	}
	return nil
}

// hfPrefix marks a path that names one file in a Hugging Face repository. It
// is resolved from the local hub cache, so a suite can default to a checkpoint
// the machine already has instead of requiring an environment variable.
const hfPrefix = "hf://"

// sha256Pin matches the ?sha256= query that pins an hf:// reference.
var sha256Pin = regexp.MustCompile(`^[0-9a-f]{64}$`)

// resolve turns a case-file path into a local path. The second return value
// names a missing environment variable or explains why the path is unusable.
//
// ${VAR} expands to the variable and is a skip reason when it is unset.
// ${VAR:-fallback} uses the fallback when the variable is unset or empty, which
// lets a suite default to a cache-resident checkpoint while an explicit export
// still overrides it. An hf://<org>/<name>/<file> value is read from the local
// Hugging Face cache; an optional ?sha256=<hex> pins its content.
func (s *Suite) resolve(raw string) (string, string) {
	if strings.TrimSpace(raw) == "" {
		return "", "path is empty"
	}
	var missing string
	expanded := os.Expand(raw, func(key string) string {
		name, fallback, hasFallback := strings.Cut(key, ":-")
		value, ok := os.LookupEnv(name)
		if ok && (value != "" || !hasFallback) {
			return value
		}
		if hasFallback {
			return fallback
		}
		if missing == "" {
			missing = name
		}
		return ""
	})
	if missing != "" {
		return "", fmt.Sprintf("environment variable %s is not set", missing)
	}
	if expanded == "" {
		return "", "path expands to an empty string"
	}
	if strings.HasPrefix(expanded, hfPrefix) {
		return resolveHF(expanded)
	}
	if expanded == "~" || strings.HasPrefix(expanded, "~/") {
		home, err := os.UserHomeDir()
		if err != nil {
			return "", err.Error()
		}
		expanded = filepath.Join(home, strings.TrimPrefix(expanded, "~"))
	}
	if !filepath.IsAbs(expanded) && s.Dir != "" {
		expanded = filepath.Join(s.Dir, expanded)
	}
	if st, err := os.Stat(expanded); err != nil || !st.Mode().IsRegular() {
		return "", "file not found: " + expanded
	}
	return expanded, ""
}

// resolveHF resolves hf://<org>/<name>/<file>[?sha256=<hex>] from the local
// Hugging Face cache. It never downloads: a parity run is a test, so a file
// that is not cached is a skip that names the fetch command instead of a
// multi-gigabyte download. The pin, when present, is checked against the bytes
// the cache would serve.
func resolveHF(ref string) (string, string) {
	body := strings.TrimPrefix(ref, hfPrefix)
	var query string
	if i := strings.IndexByte(body, '?'); i >= 0 {
		body, query = body[:i], body[i+1:]
	}
	pin := ""
	if query != "" {
		field, value, ok := strings.Cut(query, "=")
		value = strings.ToLower(value)
		if !ok || field != "sha256" || !sha256Pin.MatchString(value) {
			return "", fmt.Sprintf("unsupported %s query %q", hfPrefix, query)
		}
		pin = value
	}
	parts := strings.SplitN(body, "/", 3)
	if len(parts) != 3 || parts[0] == "" || parts[1] == "" || parts[2] == "" {
		return "", fmt.Sprintf("%s reference must be %s<org>/<name>/<file>, got %q", hfPrefix, hfPrefix, ref)
	}
	repo, file := parts[0]+"/"+parts[1], parts[2]
	if !filepath.IsLocal(filepath.FromSlash(file)) {
		return "", fmt.Sprintf("%s reference has an invalid file %q", hfPrefix, file)
	}
	r, err := hfcache.New(hfcache.Options{Offline: true})
	if err != nil {
		return "", err.Error()
	}
	path, err := r.DownloadFile(context.Background(), repo, "", file)
	if err != nil {
		if errors.Is(err, hfcache.ErrOffline) || errors.Is(err, hfcache.ErrNotFound) {
			return "", fmt.Sprintf("%s/%s is not in the local Hugging Face cache (run: task fetch REPO=%s FILE=%s DEST=...)", repo, file, repo, file)
		}
		return "", fmt.Sprintf("%s: %v", ref, err)
	}
	if pin != "" {
		sum, err := fileSHA256(path)
		if err != nil {
			return "", err.Error()
		}
		if sum != pin {
			// refs/main may point at a newer upload while the pinned bytes
			// survive in an older snapshot; hfcache resolves one snapshot, so
			// look at the rest before calling it a mismatch.
			if alt, ok := cachedPinned(repo, file, pin); ok {
				return alt, ""
			}
			return "", fmt.Sprintf("%s/%s: sha256 mismatch (want %s, got %s)", repo, file, pin, sum)
		}
	}
	return path, ""
}

// cachedPinned returns any cached copy of file in repo whose SHA-256 is pin.
func cachedPinned(repo, file, pin string) (string, bool) {
	base := "models--" + strings.ReplaceAll(repo, "/", "--")
	for _, root := range hfcache.DefaultCacheDirs() {
		entries, err := os.ReadDir(filepath.Join(root, base, "snapshots"))
		if err != nil {
			continue
		}
		for _, e := range entries {
			if !e.IsDir() {
				continue
			}
			p := filepath.Join(root, base, "snapshots", e.Name(), filepath.FromSlash(file))
			st, err := os.Stat(p)
			if err != nil || !st.Mode().IsRegular() {
				continue
			}
			if sum, err := fileSHA256(p); err == nil && sum == pin {
				return p, true
			}
		}
	}
	return "", false
}

// fileSHA256 hashes a file without reading it whole into memory.
func fileSHA256(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", fmt.Errorf("%s: %w", path, err)
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}
