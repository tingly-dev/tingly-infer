// Package eval implements the tingly-infer evaluation framework: YAML suites
// of deterministic requests with declarative checks, committed baselines with
// environment fingerprints, and a runner for both in-process and HTTP workers.
//
// The suite format is documented in .design/eval.md and eval/README.md. Loading
// is strict: unknown fields, unknown check types and malformed checks fail with
// the file, case id, check name and offending field named in the error.
package eval

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"

	"go.yaml.in/yaml/v3"

	"github.com/tingly-dev/tingly-infer/catalog"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/textmatch"
	"github.com/tingly-dev/tingly-infer/limitread"
)

const (
	// SuiteVersion is the only suite format version understood today.
	SuiteVersion = 1
	// DefaultMaxTokens applies when a case omits options.max_tokens.
	DefaultMaxTokens = 64
	// DefaultSeed applies when a case omits options.seed, so a suite stays
	// deterministic even if only temperature is left at its zero default.
	DefaultSeed = int64(42)
	// DefaultTemperature applies when a case omits options.temperature.
	DefaultTemperature = 0.0
)

var (
	labelRE       = regexp.MustCompile(`^[a-zA-Z0-9][a-zA-Z0-9._-]{0,95}$`)
	envNameRE     = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]*$`)
	fieldSegRE    = regexp.MustCompile(`^[^.\[\]]+$`)
	adapterNameRE = regexp.MustCompile(`^[A-Za-z0-9._:-]{1,64}$`)
)

// Check types. The list is intentionally closed: suites never run arbitrary
// code, they only name one of these evaluators.
const (
	CheckExact      = "exact"
	CheckContains   = "contains"
	CheckRegex      = "regex"
	CheckJSONSchema = "json_schema"
	CheckToolCall   = "tool_call"
	CheckNumeric    = "numeric"
	CheckMaxTokens  = "max_tokens"
	CheckSeedHash   = "seed_hash"
	// CheckEcho matches an answer the prompt asked the model to repeat,
	// tolerant of case, whitespace, punctuation, Markdown emphasis,
	// full-width forms and (unless whole is set) a restatement around it.
	// values lists accepted spelling variants such as "北京" and "Beijing".
	CheckEcho = "echo"
)

// HardCheckTypes are the checks that gate comparison regardless of suite:
// they must stay at 100% of their baseline pass count.
var HardCheckTypes = []string{CheckJSONSchema, CheckToolCall}

var checkTypes = map[string]bool{
	CheckExact:      true,
	CheckContains:   true,
	CheckRegex:      true,
	CheckJSONSchema: true,
	CheckToolCall:   true,
	CheckNumeric:    true,
	CheckMaxTokens:  true,
	CheckSeedHash:   true,
	CheckEcho:       true,
}

// Suite is one eval suite file.
type Suite struct {
	Name        string    `yaml:"suite"`
	Version     int       `yaml:"version"`
	Description string    `yaml:"description,omitempty"`
	Models      ModelHint `yaml:"models"`
	// ModelHint is accepted as an alias of models; set only one.
	ModelHint *ModelHint `yaml:"model_hint,omitempty"`
	Cases     []Case     `yaml:"cases"`

	// Path is the file the suite was loaded from.
	Path string `yaml:"-"`
}

// ModelHint records which local model a suite expects. Catalog names a model
// in catalog/models.yaml; Env names an environment variable holding a local
// GGUF path; ProjectorEnv and AudioEnv optionally name environment variables
// overriding the projector and audio fixture paths. The canonical YAML form is
// a mapping:
//
//	models:
//	  catalog: qwen2.5-0.5b
//	  env: TINGLY_QWEN
//
// A bare scalar is accepted as a catalog name, or as an environment variable
// when prefixed with "env:". Unknown optional hint keys are accepted and kept
// in Extra so multimodal suites can document additional environment overrides.
type ModelHint struct {
	Catalog      string            `yaml:"catalog,omitempty"`
	Env          string            `yaml:"env,omitempty"`
	ProjectorEnv string            `yaml:"projector_env,omitempty"`
	AudioEnv     string            `yaml:"audio_env,omitempty"`
	AdapterEnv   string            `yaml:"adapter_env,omitempty"`
	Adapter      string            `yaml:"adapter,omitempty"`
	Extra        map[string]string `yaml:"-"`
}

// UnmarshalYAML accepts either a scalar hint or a mapping. Optional hint keys
// beyond catalog/env/projector_env/audio_env are accepted and stored in Extra;
// unknown keys in cases, options and checks remain strict errors.
func (h *ModelHint) UnmarshalYAML(node *yaml.Node) error {
	switch node.Kind {
	case yaml.ScalarNode:
		var s string
		if err := node.Decode(&s); err != nil {
			return err
		}
		s = strings.TrimSpace(s)
		if rest, ok := strings.CutPrefix(s, "env:"); ok {
			h.Env = strings.TrimSpace(rest)
		} else {
			h.Catalog = s
		}
		return nil
	case yaml.MappingNode:
		for i := 0; i+1 < len(node.Content); i += 2 {
			key, val := node.Content[i].Value, node.Content[i+1]
			switch key {
			case "catalog", "env", "projector_env", "audio_env", "adapter_env", "adapter":
				if val.Kind != yaml.ScalarNode {
					return fmt.Errorf("models.%s must be a string", key)
				}
				text := strings.TrimSpace(val.Value)
				switch key {
				case "catalog":
					h.Catalog = text
				case "env":
					h.Env = text
				case "projector_env":
					h.ProjectorEnv = text
				case "audio_env":
					h.AudioEnv = text
				case "adapter_env":
					h.AdapterEnv = text
				case "adapter":
					h.Adapter = text
				}
			default:
				// Unknown optional hint keys are accepted so multimodal hints can
				// carry extra documentation without breaking the loader.
				if val.Kind == yaml.ScalarNode {
					if h.Extra == nil {
						h.Extra = map[string]string{}
					}
					h.Extra[key] = strings.TrimSpace(val.Value)
				}
			}
		}
		return nil
	default:
		return errors.New("models must be a model name or a mapping with catalog/env")
	}
}

// Case is one evaluation request and its checks.
type Case struct {
	ID   string   `yaml:"id"`
	Tags []string `yaml:"tags"`
	// Kind selects the operation: chat (default), embed or image.
	Kind     string    `yaml:"kind,omitempty"`
	Messages []Message `yaml:"messages,omitempty"`

	// Embedding cases supply input texts instead of messages.
	Texts []string `yaml:"texts,omitempty"`
	// Image cases supply a generation prompt and optional dimensions.
	Prompt         string `yaml:"prompt,omitempty"`
	NegativePrompt string `yaml:"negative_prompt,omitempty"`
	Width          int    `yaml:"width,omitempty"`
	Height         int    `yaml:"height,omitempty"`
	Steps          int    `yaml:"steps,omitempty"`
	Count          int    `yaml:"count,omitempty"`

	Options Options `yaml:"options,omitempty"`
	Checks  []Check `yaml:"checks,omitempty"`
	// ExpectError turns the case into a rejection test: the request must fail
	// with an error whose message contains this substring (case-insensitive).
	// When it matches, the case passes and checks are not evaluated.
	ExpectError string `yaml:"expect_error,omitempty"`
}

// Message is one chat turn. Content is either a plain string or a list of
// content blocks (text, image, audio); the block form becomes Message.Blocks
// on the native path and OpenAI content parts on the HTTP path.
type Message struct {
	Role    string         `yaml:"role"`
	Content MessageContent `yaml:"content"`
}

// MessageContent is a message body: a string or an ordered block list.
type MessageContent struct {
	Text   string
	Blocks []ContentBlock
	List   bool
}

// ContentBlock is one entry of a message's block list. Type is text, image or
// audio. Text blocks carry Text; image and audio blocks carry Path, resolved
// relative to the repository root at run time.
type ContentBlock struct {
	Type string `yaml:"type"`
	Text string `yaml:"text,omitempty"`
	Path string `yaml:"path,omitempty"`
}

// UnmarshalYAML decodes a string or a strictly checked block list.
func (c *MessageContent) UnmarshalYAML(node *yaml.Node) error {
	switch node.Kind {
	case yaml.ScalarNode:
		var s string
		if err := node.Decode(&s); err != nil {
			return err
		}
		c.Text = s
		c.List = false
		return nil
	case yaml.SequenceNode:
		c.List = true
		c.Blocks = make([]ContentBlock, 0, len(node.Content))
		for i, item := range node.Content {
			if item.Kind != yaml.MappingNode {
				return fmt.Errorf("content[%d]: block must be a mapping with type and text or path", i)
			}
			var b ContentBlock
			for j := 0; j+1 < len(item.Content); j += 2 {
				key, val := item.Content[j].Value, item.Content[j+1]
				if val.Kind != yaml.ScalarNode {
					return fmt.Errorf("content[%d].%s must be a string", i, key)
				}
				switch key {
				case "type":
					b.Type = val.Value
				case "text":
					b.Text = val.Value
				case "path":
					b.Path = val.Value
				default:
					return fmt.Errorf("content[%d]: unknown field %q (allowed: type, text, path)", i, key)
				}
			}
			c.Blocks = append(c.Blocks, b)
		}
		return nil
	default:
		return errors.New("content must be a string or a list of text/image/audio blocks")
	}
}

// Options are the request options common to chat cases.
type Options struct {
	MaxTokens      *int            `yaml:"max_tokens,omitempty"`
	Temperature    *float64        `yaml:"temperature,omitempty"`
	Seed           *int64          `yaml:"seed,omitempty"`
	Stop           any             `yaml:"stop,omitempty"`
	Tools          []Tool          `yaml:"tools,omitempty"`
	ToolChoice     any             `yaml:"tool_choice,omitempty"`
	ThinkingBudget *int            `yaml:"thinking_budget,omitempty"`
	ResponseFormat *ResponseFormat `yaml:"response_format,omitempty"`
	// Adapter selects a configured LoRA adapter by name; empty runs the base
	// model. AdapterScale multiplies the adapter delta (0 = base, 1 = full,
	// default 1 when an adapter is named).
	Adapter      string   `yaml:"adapter,omitempty"`
	AdapterScale *float64 `yaml:"adapter_scale,omitempty"`

	toolChoiceJSON json.RawMessage
	stopStrings    []string
}

// Tool is one tool definition in OpenAI Chat Completions shape. Parameters is
// kept as raw YAML schema text so exact numeric literals survive and a suite
// can deliberately declare a malformed schema and assert that the runtime
// rejects it.
type Tool struct {
	Type     string       `yaml:"type"`
	Function FunctionSpec `yaml:"function"`
}

// FunctionSpec is the function half of a tool definition.
type FunctionSpec struct {
	Name        string     `yaml:"name"`
	Description string     `yaml:"description,omitempty"`
	Parameters  *RawSchema `yaml:"parameters,omitempty"`
	Strict      bool       `yaml:"strict,omitempty"`
}

// ResponseFormat selects structured output, mirroring ChatOptions.ResponseFormat.
type ResponseFormat struct {
	Type   string     `yaml:"type"`
	Schema *RawSchema `yaml:"schema,omitempty"`

	schema    *jsonSchema
	schemaRaw json.RawMessage
}

// Check is one declarative assertion. Fields not used by the check's Type are
// rejected at load time so typos do not silently weaken a suite.
type Check struct {
	Type  string  `yaml:"type"`
	Name  string  `yaml:"name"`
	Value *string `yaml:"value,omitempty"`
	// Values are the accepted variants of an echo check (with or instead of
	// value); Whole requires the normalised answer to equal one of them.
	Values        []string       `yaml:"values,omitempty"`
	Whole         *bool          `yaml:"whole,omitempty"`
	Pattern       string         `yaml:"pattern,omitempty"`
	CaseSensitive *bool          `yaml:"case_sensitive,omitempty"`
	Schema        *RawSchema     `yaml:"schema,omitempty"`
	Tool          string         `yaml:"tool,omitempty"`
	Args          map[string]any `yaml:"args,omitempty"`
	Target        *float64       `yaml:"target,omitempty"`
	Tolerance     *float64       `yaml:"tolerance,omitempty"`
	Field         string         `yaml:"field,omitempty"`
	FinishReason  string         `yaml:"finish_reason,omitempty"`
	MinTokens     *int           `yaml:"min_tokens,omitempty"`
	MaxTokens     *int           `yaml:"max_tokens,omitempty"`
	Count         *int           `yaml:"count,omitempty"`
	// ValidateSchema and StrictArgs apply to tool_call checks. ValidateSchema
	// validates the matched call's arguments against the declared tool's
	// parameters schema; StrictArgs additionally rejects any argument key not
	// named in that schema's properties, even when the schema leaves
	// additionalProperties open. Both are opt-in so existing checks keep their
	// subset-only meaning.
	ValidateSchema *bool `yaml:"validate_schema,omitempty"`
	StrictArgs     *bool `yaml:"strict_args,omitempty"`
	// Host pins the check to the host it was recorded on, as BaselineHost
	// names it (for example linux-amd64-cpu). Image pixel hashes depend on
	// the CPU and device: on another host such a check is skipped, except
	// that seed_hash still requires the runs to agree with each other.
	Host string `yaml:"host,omitempty"`

	regex      *regexp.Regexp
	compiled   *jsonSchema
	toolSchema *jsonSchema
}

// Load reads and validates one suite file.
func Load(path string) (*Suite, error) {
	data, err := limitread.File(path, 8<<20)
	if err != nil {
		return nil, fmt.Errorf("eval: %w", err)
	}
	suite, err := Parse(data)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	suite.Path = path
	return suite, nil
}

// Parse decodes one YAML suite document with strict field checking and
// validates it.
func Parse(data []byte) (*Suite, error) {
	dec := yaml.NewDecoder(bytes.NewReader(data))
	dec.KnownFields(true)
	var suite Suite
	if err := dec.Decode(&suite); err != nil {
		return nil, fmt.Errorf("suite: %w", err)
	}
	if err := dec.Decode(new(any)); err != io.EOF {
		if err == nil {
			return nil, errors.New("suite: expected exactly one YAML document")
		}
		return nil, fmt.Errorf("suite: %w", err)
	}
	if err := suite.Validate(); err != nil {
		return nil, err
	}
	return &suite, nil
}

// LoadDir loads every *.yaml suite in dir, sorted by file name.
func LoadDir(dir string) ([]*Suite, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, fmt.Errorf("eval: suites: %w", err)
	}
	var paths []string
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".yaml") {
			continue
		}
		paths = append(paths, filepath.Join(dir, e.Name()))
	}
	sort.Strings(paths)
	if len(paths) == 0 {
		return nil, fmt.Errorf("eval: no *.yaml suites in %s", dir)
	}
	suites := make([]*Suite, 0, len(paths))
	for _, p := range paths {
		s, err := Load(p)
		if err != nil {
			return nil, err
		}
		suites = append(suites, s)
	}
	return suites, nil
}

// SuiteName returns the conventional suite name for a file: the base name
// without the .yaml extension.
func SuiteName(path string) string {
	base := filepath.Base(path)
	return strings.TrimSuffix(base, filepath.Ext(base))
}

// Validate checks every field of a parsed suite and precompiles regular
// expressions and JSON Schemas.
func (s *Suite) Validate() error {
	if strings.TrimSpace(s.Name) == "" {
		return errors.New("suite: field suite is required")
	}
	if !labelRE.MatchString(s.Name) {
		return fmt.Errorf("suite %q: name must match %s", s.Name, labelRE)
	}
	if s.Version != SuiteVersion {
		return fmt.Errorf("suite %q: unsupported version %d (want %d)", s.Name, s.Version, SuiteVersion)
	}
	if s.ModelHint != nil {
		if !s.Models.isZero() {
			return fmt.Errorf("suite %q: set either models or model_hint, not both", s.Name)
		}
		s.Models = *s.ModelHint
	}
	if err := s.Models.validate(); err != nil {
		return fmt.Errorf("suite %q: %w", s.Name, err)
	}
	if len(s.Cases) == 0 {
		return fmt.Errorf("suite %q: cases must not be empty", s.Name)
	}
	seen := map[string]bool{}
	for i := range s.Cases {
		c := &s.Cases[i]
		where := fmt.Sprintf("cases[%d]", i)
		if c.ID != "" {
			where += fmt.Sprintf(" (%s)", c.ID)
		}
		if err := c.validate(); err != nil {
			return fmt.Errorf("suite %q: %s: %w", s.Name, where, err)
		}
		if seen[c.ID] {
			return fmt.Errorf("suite %q: %s: duplicate case id %q", s.Name, where, c.ID)
		}
		seen[c.ID] = true
	}
	return nil
}

func (h ModelHint) isZero() bool {
	return h.Catalog == "" && h.Env == "" && h.ProjectorEnv == "" && h.AudioEnv == "" && h.AdapterEnv == "" && h.Adapter == "" && len(h.Extra) == 0
}

func (h ModelHint) validate() error {
	if h.Catalog == "" && h.Env == "" && h.ProjectorEnv == "" && h.AudioEnv == "" && h.AdapterEnv == "" && h.Adapter == "" {
		return errors.New("models: provide a catalog name or env var hint")
	}
	if h.Catalog != "" {
		cat, err := catalog.Load()
		if err != nil {
			return fmt.Errorf("models.catalog: %w", err)
		}
		if _, ok := cat.Get(h.Catalog); !ok {
			return fmt.Errorf("models.catalog: unknown catalog model %q (available: %s)", h.Catalog, strings.Join(cat.Names(), ", "))
		}
	}
	for _, pair := range []struct{ name, value string }{
		{"models.env", h.Env},
		{"models.projector_env", h.ProjectorEnv},
		{"models.audio_env", h.AudioEnv},
		{"models.adapter_env", h.AdapterEnv},
	} {
		if pair.value != "" && !envNameRE.MatchString(pair.value) {
			return fmt.Errorf("%s: invalid environment variable name %q", pair.name, pair.value)
		}
	}
	if h.AdapterEnv != "" && h.Adapter == "" {
		return errors.New("models.adapter_env requires models.adapter to name the registered adapter")
	}
	if h.Adapter != "" {
		if !adapterNameRE.MatchString(h.Adapter) {
			return fmt.Errorf("models.adapter: invalid adapter name %q", h.Adapter)
		}
		if h.AdapterEnv == "" {
			return errors.New("models.adapter requires models.adapter_env to point at the adapter GGUF")
		}
	}
	return nil
}

// SkipReason returns a human-readable reason when the suite cannot run in the
// current environment. A suite whose model hint names adapter_env skips with
// a clear message when that variable is unset, instead of failing later with
// a cryptic adapter load error.
func (s *Suite) SkipReason() string {
	if env := s.Models.AdapterEnv; env != "" && strings.TrimSpace(os.Getenv(env)) == "" {
		return fmt.Sprintf("model hint needs %s to point at the LoRA adapter GGUF (%s); set it to run the %q suite", env, s.Models.Adapter, s.Name)
	}
	return ""
}

// SkipReasonForModel is SkipReason plus a catalog-model mismatch check. When
// the requested model resolves to a known catalog model, a suite that declares
// a different catalog model is skipped rather than run against the wrong model.
func (s *Suite) SkipReasonForModel(requestedCatalog string) string {
	if requestedCatalog != "" && s.Models.Catalog != "" && s.Models.Catalog != requestedCatalog {
		return fmt.Sprintf("suite needs catalog model %q, current --model resolves to %q; pass --model %s or select the suite explicitly", s.Models.Catalog, requestedCatalog, s.Models.Catalog)
	}
	return s.SkipReason()
}

// KindName returns the effective case kind.
func (c *Case) KindName() string {
	if c.Kind == "" {
		return "chat"
	}
	return c.Kind
}

func (c *Case) validate() error {
	if c.ID == "" {
		return errors.New("field id is required")
	}
	if !labelRE.MatchString(c.ID) {
		return fmt.Errorf("id %q must match %s", c.ID, labelRE)
	}
	if len(c.Tags) == 0 {
		return errors.New("tags must not be empty")
	}
	tags := map[string]bool{}
	for _, tag := range c.Tags {
		if !labelRE.MatchString(tag) {
			return fmt.Errorf("tag %q must match %s", tag, labelRE)
		}
		if tags[tag] {
			return fmt.Errorf("duplicate tag %q", tag)
		}
		tags[tag] = true
	}
	if strings.TrimSpace(c.ExpectError) != c.ExpectError {
		return errors.New("expect_error must not have surrounding whitespace")
	}
	kind := c.KindName()
	switch kind {
	case "chat":
		if len(c.Messages) == 0 {
			return errors.New("chat case needs at least one message")
		}
		if len(c.Texts) != 0 || c.Prompt != "" || c.NegativePrompt != "" || c.Width != 0 || c.Height != 0 || c.Steps != 0 || c.Count != 0 {
			return errors.New("chat case cannot set embed or image fields")
		}
		for i, m := range c.Messages {
			switch m.Role {
			case "system", "user", "assistant", "tool":
			default:
				return fmt.Errorf("messages[%d]: role %q must be system, user, assistant or tool", i, m.Role)
			}
			if !m.Content.List {
				if strings.TrimSpace(m.Content.Text) == "" {
					return fmt.Errorf("messages[%d]: content must not be empty", i)
				}
				continue
			}
			if m.Role != "user" && m.Role != "assistant" {
				return fmt.Errorf("messages[%d]: content blocks need role user or assistant", i)
			}
			if len(m.Content.Blocks) == 0 {
				return fmt.Errorf("messages[%d]: content block list must not be empty", i)
			}
			for j, b := range m.Content.Blocks {
				switch b.Type {
				case "text":
					if b.Path != "" {
						return fmt.Errorf("messages[%d].content[%d]: text block cannot set path", i, j)
					}
					if strings.TrimSpace(b.Text) == "" {
						return fmt.Errorf("messages[%d].content[%d]: text block needs text", i, j)
					}
				case "image", "audio":
					if b.Text != "" {
						return fmt.Errorf("messages[%d].content[%d]: %s block cannot set text", i, j, b.Type)
					}
					if m.Role != "user" {
						return fmt.Errorf("messages[%d]: %s blocks are only supported in user messages", i, b.Type)
					}
					if err := validateMediaPath(b.Path); err != nil {
						return fmt.Errorf("messages[%d].content[%d]: %w", i, j, err)
					}
				default:
					return fmt.Errorf("messages[%d].content[%d]: unknown block type %q (want text, image or audio)", i, j, b.Type)
				}
			}
		}
		if err := c.Options.validate(); err != nil {
			return err
		}
	case "embed":
		if len(c.Texts) == 0 {
			return errors.New("embed case needs at least one text")
		}
		for i, t := range c.Texts {
			if strings.TrimSpace(t) == "" {
				return fmt.Errorf("texts[%d]: must not be empty", i)
			}
		}
		if len(c.Messages) != 0 || c.Prompt != "" || c.NegativePrompt != "" || c.Width != 0 || c.Height != 0 || c.Steps != 0 || c.Count != 0 {
			return errors.New("embed case cannot set chat or image fields")
		}
		if !c.Options.isZero() {
			return errors.New("embed case does not accept options")
		}
	case "image":
		if strings.TrimSpace(c.Prompt) == "" {
			return errors.New("image case needs a prompt")
		}
		if len(c.Messages) != 0 || len(c.Texts) != 0 {
			return errors.New("image case cannot set messages or texts")
		}
		if c.Width < 0 || c.Height < 0 || c.Steps < 0 || c.Count < 0 {
			return errors.New("image width, height, steps and count must not be negative")
		}
		if len(c.Options.Tools) != 0 || c.Options.ToolChoice != nil || c.Options.ThinkingBudget != nil || c.Options.ResponseFormat != nil || c.Options.MaxTokens != nil || c.Options.Temperature != nil || c.Options.Stop != nil || c.Options.Adapter != "" || c.Options.AdapterScale != nil {
			return errors.New("image case options only accept seed")
		}
	default:
		return fmt.Errorf("unknown case kind %q (want chat, embed or image)", c.Kind)
	}
	if c.ExpectError == "" && len(c.Checks) == 0 {
		return errors.New("either checks or expect_error is required")
	}
	names := map[string]bool{}
	for i := range c.Checks {
		chk := &c.Checks[i]
		where := fmt.Sprintf("checks[%d]", i)
		if chk.Name != "" {
			where += fmt.Sprintf(" (%q)", chk.Name)
		}
		if err := chk.validate(); err != nil {
			return fmt.Errorf("%s: %w", where, err)
		}
		if chk.Type == CheckToolCall && chk.ValidateSchemaValue() {
			if err := chk.compileToolSchema(c.Options.Tools); err != nil {
				return fmt.Errorf("%s: %w", where, err)
			}
		}
		if names[chk.Name] {
			return fmt.Errorf("%s: duplicate check name %q", where, chk.Name)
		}
		names[chk.Name] = true
	}
	return nil
}

func (o Options) isZero() bool {
	return o.MaxTokens == nil && o.Temperature == nil && o.Seed == nil && o.Stop == nil && len(o.Tools) == 0 &&
		o.ToolChoice == nil && o.ThinkingBudget == nil && o.ResponseFormat == nil && o.Adapter == "" && o.AdapterScale == nil && len(o.toolChoiceJSON) == 0 && len(o.stopStrings) == 0
}

func (o *Options) validate() error {
	if o.MaxTokens != nil && *o.MaxTokens < 1 {
		return fmt.Errorf("options.max_tokens must be at least 1, got %d", *o.MaxTokens)
	}
	if o.Temperature != nil {
		t := *o.Temperature
		if math.IsNaN(t) || math.IsInf(t, 0) {
			return fmt.Errorf("options.temperature must be finite, got %v", t)
		}
		if t < 0 || t > 2 {
			return fmt.Errorf("options.temperature must be in [0,2], got %v", t)
		}
	}
	if o.ThinkingBudget != nil && *o.ThinkingBudget < 0 {
		return fmt.Errorf("options.thinking_budget must not be negative, got %d", *o.ThinkingBudget)
	}
	if o.Adapter != "" && !adapterNameRE.MatchString(o.Adapter) {
		return fmt.Errorf("options.adapter: invalid adapter name %q", o.Adapter)
	}
	if o.AdapterScale != nil {
		s := *o.AdapterScale
		if s != s || s < 0 || s > 16 {
			return fmt.Errorf("options.adapter_scale must be between 0 and 16, got %v", s)
		}
		if o.Adapter == "" && s != 0 {
			return errors.New("options.adapter_scale requires options.adapter")
		}
	}
	if o.Stop != nil {
		var stops []string
		switch v := o.Stop.(type) {
		case string:
			stops = []string{v}
		case []any:
			for i, item := range v {
				s, ok := item.(string)
				if !ok {
					return fmt.Errorf("options.stop[%d] must be a string", i)
				}
				stops = append(stops, s)
			}
		default:
			return fmt.Errorf("options.stop must be a string or a list of strings, got %T", o.Stop)
		}
		if len(stops) == 0 {
			return errors.New("options.stop must not be empty")
		}
		if len(stops) > 4 {
			return fmt.Errorf("options.stop accepts at most 4 sequences, got %d", len(stops))
		}
		for i, s := range stops {
			if s == "" {
				return fmt.Errorf("options.stop[%d] must not be empty", i)
			}
		}
		o.stopStrings = stops
	}
	for i, t := range o.Tools {
		if t.Function.Parameters != nil {
			if _, err := t.Function.Parameters.JSON(); err != nil {
				return fmt.Errorf("options.tools[%d].function.parameters: %w", i, err)
			}
		}
	}
	if o.ToolChoice != nil {
		switch o.ToolChoice.(type) {
		case string, map[string]any:
		default:
			return fmt.Errorf("options.tool_choice must be a string or a function object, got %T", o.ToolChoice)
		}
		raw, err := json.Marshal(o.ToolChoice)
		if err != nil {
			return fmt.Errorf("options.tool_choice: %w", err)
		}
		o.toolChoiceJSON = raw
	}
	if f := o.ResponseFormat; f != nil {
		switch f.Type {
		case "json_object":
			if f.Schema != nil {
				return errors.New("options.response_format: schema is only valid with type json_schema")
			}
		case "json_schema":
			if f.Schema == nil {
				return errors.New("options.response_format: type json_schema requires schema")
			}
			raw, err := f.Schema.JSON()
			if err != nil {
				return fmt.Errorf("options.response_format.schema: %w", err)
			}
			compiled, err := compileSchema(raw, "options.response_format.schema")
			if err != nil {
				return err
			}
			f.schema = compiled
			f.schemaRaw = raw
		default:
			return fmt.Errorf("options.response_format.type %q must be json_object or json_schema", f.Type)
		}
	}
	return nil
}

// ParameterSchema returns the tool's parameter schema as JSON, or an empty
// slice when Parameters was omitted (the runtime defaults it to an object).
func (f FunctionSpec) ParameterSchema() (json.RawMessage, error) {
	if f.Parameters == nil {
		return nil, nil
	}
	return f.Parameters.JSON()
}

// ToolChoiceJSON returns the marshalled tool_choice, or nil when unset.
func (o Options) ToolChoiceJSON() json.RawMessage {
	return o.toolChoiceJSON
}

// ResponseFormatSchema returns the compiled JSON Schema for a json_schema
// response format, or nil.
func (f *ResponseFormat) CompiledSchema() *jsonSchema {
	if f == nil {
		return nil
	}
	return f.schema
}

// ContractsOptions builds the ChatOptions a chat case sends. Unset options take
// the framework defaults: temperature 0, seed 42 and max_tokens 64, so every
// case is deterministic unless it explicitly asks for sampling.
func (c *Case) ContractsOptions() (contracts.ChatOptions, error) {
	o := c.Options
	opt := contracts.ChatOptions{
		MaxTokens:   DefaultMaxTokens,
		Temperature: DefaultTemperature,
		Seed:        DefaultSeed,
	}
	if o.MaxTokens != nil {
		opt.MaxTokens = *o.MaxTokens
	}
	if o.Temperature != nil {
		opt.Temperature = *o.Temperature
	}
	if o.Seed != nil {
		opt.Seed = *o.Seed
	}
	if len(o.Tools) > 0 {
		opt.Tools = make([]contracts.Tool, len(o.Tools))
		for i, t := range o.Tools {
			raw, err := t.Function.ParameterSchema()
			if err != nil {
				return contracts.ChatOptions{}, fmt.Errorf("options.tools[%d].function.parameters: %w", i, err)
			}
			opt.Tools[i] = contracts.Tool{Type: t.Type}
			opt.Tools[i].Function.Name = t.Function.Name
			opt.Tools[i].Function.Description = t.Function.Description
			opt.Tools[i].Function.Parameters = raw
			opt.Tools[i].Function.Strict = t.Function.Strict
		}
	}
	if raw := o.ToolChoiceJSON(); len(raw) > 0 {
		opt.ToolChoice = append(json.RawMessage(nil), raw...)
	}
	if len(o.stopStrings) > 0 {
		opt.Stop = append([]string(nil), o.stopStrings...)
	}
	if o.ThinkingBudget != nil {
		opt.ThinkingBudget = *o.ThinkingBudget
		opt.EnableThinking = *o.ThinkingBudget > 0
	}
	if f := o.ResponseFormat; f != nil {
		rf := &contracts.ResponseFormat{Type: f.Type}
		if len(f.schemaRaw) > 0 {
			rf.Schema = append(json.RawMessage(nil), f.schemaRaw...)
		}
		opt.ResponseFormat = rf
	}
	if o.Adapter != "" {
		scale := 1.0
		if o.AdapterScale != nil {
			scale = *o.AdapterScale
		}
		opt.Adapter = o.Adapter
		opt.AdapterScale = float32(scale)
	}
	return opt, nil
}

func (c *Check) validate() error {
	if c.Host != "" && !checkHostRE.MatchString(c.Host) {
		return fmt.Errorf("host %q must be <os>-<arch>-<profile>, for example linux-amd64-cpu", c.Host)
	}
	if c.Name == "" {
		return errors.New("field name is required")
	}
	if strings.TrimSpace(c.Name) != c.Name {
		return fmt.Errorf("name %q must not have surrounding whitespace", c.Name)
	}
	if !checkTypes[c.Type] {
		return fmt.Errorf("unknown check type %q (supported: %s)", c.Type, strings.Join(checkTypeNames(), ", "))
	}
	set := c.setFields()
	allowed := checkAllowedFields[c.Type]
	for _, f := range set {
		if !allowed[f] {
			return fmt.Errorf("field %q is not used by check type %q (allowed: %s)", f, c.Type, strings.Join(sortedKeys(allowed), ", "))
		}
	}
	switch c.Type {
	case CheckExact, CheckContains:
		if c.Value == nil {
			return fmt.Errorf("check type %q requires value", c.Type)
		}
		if c.Type == CheckContains && *c.Value == "" {
			return errors.New("contains requires a non-empty value")
		}
		if err := validateFieldPath(c.Field); err != nil {
			return err
		}
	case CheckEcho:
		accepted := c.EchoValues()
		if len(accepted) == 0 {
			return errors.New("echo requires value or values")
		}
		for _, v := range accepted {
			if textmatch.Normalize(v) == "" {
				return fmt.Errorf("echo value %q is empty after normalisation", v)
			}
		}
		if err := validateFieldPath(c.Field); err != nil {
			return err
		}
	case CheckRegex:
		if c.Pattern != "" && c.Value != nil {
			return errors.New("regex accepts pattern or value, not both")
		}
		pat := c.Pattern
		if c.Value != nil {
			pat = *c.Value
		}
		if pat == "" {
			return errors.New("regex requires pattern")
		}
		re, err := regexp.Compile(pat)
		if err != nil {
			return fmt.Errorf("regex pattern %q: %w", pat, err)
		}
		c.regex = re
		if err := validateFieldPath(c.Field); err != nil {
			return err
		}
	case CheckJSONSchema:
		if c.Schema == nil {
			return errors.New("json_schema requires schema")
		}
		raw, err := c.Schema.JSON()
		if err != nil {
			return fmt.Errorf("schema: %w", err)
		}
		compiled, err := compileSchema(raw, "schema")
		if err != nil {
			return err
		}
		c.compiled = compiled
	case CheckToolCall:
		if strings.TrimSpace(c.Tool) == "" {
			return errors.New("tool_call requires tool")
		}
		if c.Args != nil {
			if _, err := json.Marshal(c.Args); err != nil {
				return fmt.Errorf("args: %w", err)
			}
		}
		if c.StrictArgsValue() && !c.ValidateSchemaValue() {
			return errors.New("strict_args requires validate_schema: true")
		}
	case CheckNumeric:
		if c.Target == nil {
			return errors.New("numeric requires target")
		}
		if c.Tolerance == nil {
			return errors.New("numeric requires tolerance")
		}
		if math.IsNaN(*c.Target) || math.IsInf(*c.Target, 0) {
			return fmt.Errorf("numeric target must be finite, got %v", *c.Target)
		}
		if math.IsNaN(*c.Tolerance) || math.IsInf(*c.Tolerance, 0) {
			return fmt.Errorf("numeric tolerance must be finite, got %v", *c.Tolerance)
		}
		if *c.Tolerance < 0 {
			return fmt.Errorf("numeric tolerance must not be negative, got %v", *c.Tolerance)
		}
		if err := validateFieldPath(c.Field); err != nil {
			return err
		}
	case CheckMaxTokens:
		if c.FinishReason == "" && c.MinTokens == nil && c.MaxTokens == nil {
			return errors.New("max_tokens requires finish_reason, min_tokens or max_tokens")
		}
		switch c.FinishReason {
		case "", "stop", "length", "tool_calls":
		default:
			return fmt.Errorf("finish_reason %q must be stop, length or tool_calls", c.FinishReason)
		}
		if c.MinTokens != nil && *c.MinTokens < 0 {
			return fmt.Errorf("min_tokens must not be negative, got %d", *c.MinTokens)
		}
		if c.MaxTokens != nil && *c.MaxTokens < 1 {
			return fmt.Errorf("max_tokens must be at least 1, got %d", *c.MaxTokens)
		}
		if c.MinTokens != nil && c.MaxTokens != nil && *c.MinTokens > *c.MaxTokens {
			return fmt.Errorf("min_tokens %d exceeds max_tokens %d", *c.MinTokens, *c.MaxTokens)
		}
	case CheckSeedHash:
		if c.Count != nil && (*c.Count < 2 || *c.Count > 10) {
			return fmt.Errorf("count must be between 2 and 10, got %d", *c.Count)
		}
		if c.Value != nil && !isHexSHA256(*c.Value) {
			return fmt.Errorf("value %q must be a lowercase 64-character sha256", *c.Value)
		}
	}
	return nil
}

var checkHostRE = regexp.MustCompile(`^[a-z0-9]+-[a-z0-9_]+-[a-z0-9]+$`)

var checkAllowedFields = map[string]map[string]bool{
	CheckExact:      {"value": true, "case_sensitive": true, "field": true},
	CheckContains:   {"value": true, "case_sensitive": true},
	CheckRegex:      {"pattern": true, "value": true, "field": true},
	CheckJSONSchema: {"schema": true},
	CheckToolCall:   {"tool": true, "args": true, "validate_schema": true, "strict_args": true},
	CheckNumeric:    {"target": true, "tolerance": true, "field": true},
	CheckMaxTokens:  {"finish_reason": true, "min_tokens": true, "max_tokens": true},
	CheckSeedHash:   {"count": true, "value": true},
	CheckEcho:       {"value": true, "values": true, "whole": true, "field": true},
}

func (c *Check) setFields() []string {
	var out []string
	add := func(name string, present bool) {
		if present {
			out = append(out, name)
		}
	}
	add("value", c.Value != nil)
	add("values", c.Values != nil)
	add("whole", c.Whole != nil)
	add("pattern", c.Pattern != "")
	add("case_sensitive", c.CaseSensitive != nil)
	add("schema", c.Schema != nil)
	add("tool", c.Tool != "")
	add("args", c.Args != nil)
	add("target", c.Target != nil)
	add("tolerance", c.Tolerance != nil)
	add("field", c.Field != "")
	add("finish_reason", c.FinishReason != "")
	add("min_tokens", c.MinTokens != nil)
	add("max_tokens", c.MaxTokens != nil)
	add("count", c.Count != nil)
	add("validate_schema", c.ValidateSchema != nil)
	add("strict_args", c.StrictArgs != nil)
	return out
}

// EchoValues returns the accepted variants of an echo check: value first,
// then values.
func (c *Check) EchoValues() []string {
	var out []string
	if c.Value != nil {
		out = append(out, *c.Value)
	}
	return append(out, c.Values...)
}

// ValidateSchemaValue reports whether a tool_call check validates arguments
// against the declared tool's parameters schema.
func (c *Check) ValidateSchemaValue() bool {
	return c.ValidateSchema != nil && *c.ValidateSchema
}

// StrictArgsValue reports whether a tool_call check rejects argument keys not
// declared in the tool's parameters schema, even if the schema is open.
func (c *Check) StrictArgsValue() bool {
	return c.StrictArgs != nil && *c.StrictArgs
}

// compileToolSchema resolves the tool named by a tool_call check in the case's
// options.tools and compiles its parameters schema with the eval JSON Schema
// validator. Validation is opt-in: a tool_call check without validate_schema
// keeps its subset-only behaviour and is not compiled here.
func (c *Check) compileToolSchema(tools []Tool) error {
	var spec *FunctionSpec
	for i := range tools {
		if tools[i].Function.Name == c.Tool {
			spec = &tools[i].Function
			break
		}
	}
	if spec == nil {
		return fmt.Errorf("validate_schema: tool %q is not declared in options.tools", c.Tool)
	}
	if spec.Parameters == nil {
		return fmt.Errorf("validate_schema: tool %q has no parameters schema", c.Tool)
	}
	raw, err := spec.Parameters.JSON()
	if err != nil {
		return fmt.Errorf("validate_schema: tool %q parameters: %w", c.Tool, err)
	}
	compiled, err := compileSchema(raw, fmt.Sprintf("options.tools[%s].function.parameters", c.Tool))
	if err != nil {
		return fmt.Errorf("validate_schema: tool %q: %w", c.Tool, err)
	}
	c.toolSchema = compiled
	return nil
}

// CaseSensitiveValue reports whether exact/contains compares case-sensitively.
func (c *Check) CaseSensitiveValue() bool {
	return c.CaseSensitive == nil || *c.CaseSensitive
}

// regexCompiled returns the compiled regexp for a regex check.
func (c *Check) regexCompiled() *regexp.Regexp { return c.regex }

// schemaCompiled returns the compiled schema for a json_schema check.
func (c *Check) schemaCompiled() *jsonSchema { return c.compiled }

func checkTypeNames() []string {
	out := make([]string, 0, len(checkTypes))
	for name := range checkTypes {
		out = append(out, name)
	}
	sort.Strings(out)
	return out
}

func sortedKeys(m map[string]bool) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func validateFieldPath(field string) error {
	if field == "" {
		return nil
	}
	if strings.HasPrefix(field, ".") || strings.HasSuffix(field, ".") || strings.Contains(field, "..") {
		return fmt.Errorf("field %q must be dot-separated JSON keys or array indexes", field)
	}
	for _, seg := range strings.Split(field, ".") {
		if !fieldSegRE.MatchString(seg) {
			return fmt.Errorf("field %q has an invalid segment %q", field, seg)
		}
	}
	return nil
}

func isHexSHA256(s string) bool {
	if len(s) != 64 {
		return false
	}
	for _, r := range s {
		if !(r >= '0' && r <= '9' || r >= 'a' && r <= 'f') {
			return false
		}
	}
	return true
}
