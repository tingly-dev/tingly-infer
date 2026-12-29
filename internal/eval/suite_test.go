package eval

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const minimalCheck = `
      - type: contains
        name: ok
        value: ok
`

func suiteYAML(cases string) string {
	return "suite: sample\nversion: 1\nmodels:\n  catalog: qwen2.5-0.5b\ncases:\n" + cases
}

func TestParseValidSuite(t *testing.T) {
	src := `
suite: full
version: 1
description: everything
models:
  catalog: qwen2.5-0.5b
  env: TINGLY_QWEN
  projector_env: TINGLY_MMPROJ
  audio_env: TINGLY_AUDIO_FILE
  adapter_env: TINGLY_LORA
  adapter: astro
  custom_hint: accepted
  optional_list: [1, 2]
cases:
  - id: chat-case
    tags: [text, en]
    messages:
      - role: system
        content: "Be brief."
      - role: user
        content: "Hello"
    options:
      max_tokens: 12
      temperature: 0.25
      seed: 7
      stop: ["STOP", "\n\n"]
      thinking_budget: 16
      adapter: astro
      adapter_scale: 0.5
      response_format:
        type: json_schema
        schema:
          type: object
          properties:
            ok: {type: boolean}
          required: [ok]
    checks:
      - {type: exact, name: a, value: "7", case_sensitive: false}
      - {type: contains, name: b, value: ok}
      - {type: regex, name: c, pattern: "^[0-9]+$", field: answer}
      - {type: json_schema, name: d, schema: {type: object}}
      - {type: tool_call, name: e, tool: get_weather, args: {city: Paris}}
      - {type: numeric, name: f, field: answer, target: 7, tolerance: 0.1}
      - {type: seed_hash, name: g, count: 3, value: "0000000000000000000000000000000000000000000000000000000000000000"}

  - id: media-case
    tags: [vision, zh]
    messages:
      - role: user
        content:
          - type: text
            text: "Describe the image."
          - type: image
            path: eval/fixtures/sample.png
          - type: audio
            path: benchmark/media/sample.wav
    options:
      max_tokens: 8
      stop: "END"
    checks:
      - {type: max_tokens, name: stopped, finish_reason: stop, min_tokens: 0, max_tokens: 8}

  - id: embed-case
    tags: [embed]
    kind: embed
    texts: ["hello world", "goodbye"]
    checks:
      - {type: numeric, name: dims, field: dimension, target: 384, tolerance: 0}

  - id: image-case
    tags: [image]
    kind: image
    prompt: "a red cube"
    width: 64
    height: 64
    steps: 1
    options:
      seed: 5
    checks:
      - {type: numeric, name: width, field: width, target: 64, tolerance: 0}
`
	suite, err := Parse([]byte(src))
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	if suite.Name != "full" || suite.Version != 1 || len(suite.Cases) != 4 {
		t.Fatalf("unexpected suite %+v", suite)
	}
	if suite.Models.ProjectorEnv != "TINGLY_MMPROJ" || suite.Models.AudioEnv != "TINGLY_AUDIO_FILE" ||
		suite.Models.AdapterEnv != "TINGLY_LORA" || suite.Models.Adapter != "astro" || suite.Models.Extra["custom_hint"] != "accepted" {
		t.Fatalf("hint not parsed: %+v", suite.Models)
	}
	chat := suite.Cases[0]
	if len(chat.Checks) != 7 || chat.Checks[2].regexCompiled() == nil || chat.Checks[3].schemaCompiled() == nil {
		t.Fatalf("checks not compiled: %+v", chat.Checks)
	}
	opt, err := chat.ContractsOptions()
	if err != nil {
		t.Fatal(err)
	}
	if opt.MaxTokens != 12 || opt.Temperature != 0.25 || opt.Seed != 7 || !opt.EnableThinking || opt.ThinkingBudget != 16 {
		t.Fatalf("options mismatch: %+v", opt)
	}
	if len(opt.Stop) != 2 || opt.Stop[0] != "STOP" || opt.Adapter != "astro" || opt.AdapterScale != 0.5 {
		t.Fatalf("stop/adapter mismatch: %+v", opt)
	}
	if opt.ResponseFormat == nil || opt.ResponseFormat.Type != "json_schema" || len(opt.ResponseFormat.Schema) == 0 {
		t.Fatalf("response format mismatch: %+v", opt.ResponseFormat)
	}
	if got := suite.Cases[1].Messages[0].Content.Blocks; len(got) != 3 || got[1].Type != "image" || got[1].Path != "eval/fixtures/sample.png" {
		t.Fatalf("blocks: %+v", got)
	}
}

func TestDefaultsDeterministic(t *testing.T) {
	suite, err := Parse([]byte(suiteYAML(`
  - id: defaults
    tags: [t]
    messages:
      - {role: user, content: "hi"}
    checks:
      - {type: contains, name: ok, value: hi}
  - id: thinking-off
    tags: [t]
    messages:
      - {role: user, content: "hi"}
    options:
      thinking_budget: 0
      adapter: astro
    checks:
      - {type: contains, name: ok, value: hi}
  - id: thinking-on
    tags: [t]
    messages:
      - {role: user, content: "hi"}
    options:
      thinking_budget: 32
    checks:
      - {type: contains, name: ok, value: hi}
`)))
	if err != nil {
		t.Fatal(err)
	}
	opt, err := suite.Cases[0].ContractsOptions()
	if err != nil {
		t.Fatal(err)
	}
	if opt.Temperature != 0 || opt.Seed != 42 || opt.MaxTokens != 64 {
		t.Fatalf("defaults = %+v, want temperature 0 seed 42 max_tokens 64", opt)
	}
	off, _ := suite.Cases[1].ContractsOptions()
	if off.EnableThinking || off.ThinkingBudget != 0 || off.Adapter != "astro" || off.AdapterScale != 1 {
		t.Fatalf("thinking_budget 0 / adapter default = %+v", off)
	}
	on, _ := suite.Cases[2].ContractsOptions()
	if !on.EnableThinking || on.ThinkingBudget != 32 {
		t.Fatalf("thinking_budget 32 = %+v", on)
	}
}

func TestModelHintAliasAndScalar(t *testing.T) {
	src := `
suite: alias
version: 1
model_hint:
  catalog: qwen2.5-0.5b
cases:
  - id: one
    tags: [t]
    messages: [{role: user, content: hi}]
    checks:
      - {type: contains, name: ok, value: hi}
`
	suite, err := Parse([]byte(src))
	if err != nil {
		t.Fatalf("model_hint alias: %v", err)
	}
	if suite.Models.Catalog != "qwen2.5-0.5b" {
		t.Fatalf("catalog = %q", suite.Models.Catalog)
	}
	scalar := strings.Replace(src, "model_hint:\n  catalog: qwen2.5-0.5b", "models: qwen2.5-0.5b", 1)
	if _, err := Parse([]byte(scalar)); err != nil {
		t.Fatalf("scalar models hint: %v", err)
	}
	envScalar := strings.Replace(src, "model_hint:\n  catalog: qwen2.5-0.5b", "models: env:TINGLY_QWEN", 1)
	s2, err := Parse([]byte(envScalar))
	if err != nil {
		t.Fatalf("env scalar hint: %v", err)
	}
	if s2.Models.Env != "TINGLY_QWEN" {
		t.Fatalf("env = %q", s2.Models.Env)
	}
	both := strings.Replace(src, "cases:", "models:\n  catalog: qwen2.5-0.5b\ncases:", 1)
	if _, err := Parse([]byte(both)); err == nil || !strings.Contains(err.Error(), "not both") {
		t.Fatalf("both models and model_hint: %v", err)
	}
}

func TestUnknownFieldRejected(t *testing.T) {
	cases := []struct {
		name string
		src  string
		want string
	}{
		{
			name: "top-level",
			src:  "suite: sample\nversion: 1\nmodels: {catalog: qwen2.5-0.5b}\nextra: 1\ncases: []\n",
			want: "field extra not found",
		},
		{
			name: "case field",
			src: suiteYAML(`
  - id: one
    tags: [t]
    bogus: true
    messages: [{role: user, content: hi}]
    checks:
      - {type: contains, name: ok, value: hi}
`),
			want: "field bogus not found",
		},
		{
			name: "options field",
			src: suiteYAML(`
  - id: one
    tags: [t]
    messages: [{role: user, content: hi}]
    options:
      max_tokens: 4
      top_p: 0.9
    checks:
      - {type: contains, name: ok, value: hi}
`),
			want: "field top_p not found",
		},
		{
			name: "tool field",
			src: suiteYAML(`
  - id: one
    tags: [t]
    messages: [{role: user, content: hi}]
    options:
      tools:
        - type: function
          function:
            name: f
            weird: 1
    checks:
      - {type: contains, name: ok, value: hi}
`),
			want: "field weird not found",
		},
		{
			name: "block field",
			src: suiteYAML(`
  - id: one
    tags: [t]
    messages:
      - role: user
        content:
          - {type: text, text: hi, url: x}
    checks:
      - {type: contains, name: ok, value: hi}
`),
			want: `unknown field "url"`,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Parse([]byte(tc.src))
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err = %v, want containing %q", err, tc.want)
			}
		})
	}
}

func TestUnknownCheckTypeErrorNamesContext(t *testing.T) {
	src := suiteYAML(`
  - id: broken-case
    tags: [t]
    messages: [{role: user, content: hi}]
    checks:
      - type: containz
        name: typo check
        value: hi
`)
	_, err := Parse([]byte(src))
	if err == nil {
		t.Fatal("expected error")
	}
	msg := err.Error()
	for _, want := range []string{"broken-case", "typo check", `unknown check type "containz"`, "exact", "seed_hash"} {
		if !strings.Contains(msg, want) {
			t.Errorf("error %q does not mention %q", msg, want)
		}
	}
}

func TestCheckValidation(t *testing.T) {
	cases := []struct {
		name  string
		check string
		want  string
	}{
		{"missing name", `{type: exact, value: x}`, "field name is required"},
		{"exact missing value", `{type: exact, name: c}`, "requires value"},
		{"contains empty value", `{type: contains, name: c, value: ""}`, "contains requires a non-empty value"},
		{"echo missing value", `{type: echo, name: c}`, "echo requires value or values"},
		{"echo punctuation only", `{type: echo, name: c, values: ["2", "..."]}`, "empty after normalisation"},
		{"values on exact", `{type: exact, name: c, value: x, values: [y]}`, `field "values" is not used`},
		{"disallowed field", `{type: exact, name: c, value: x, target: 1}`, `field "target" is not used`},
		{"regex bad pattern", `{type: regex, name: c, pattern: "("}`, "regex pattern"},
		{"regex both", `{type: regex, name: c, pattern: a, value: b}`, "not both"},
		{"regex missing pattern", `{type: regex, name: c}`, "regex requires pattern"},
		{"json_schema missing", `{type: json_schema, name: c}`, "requires schema"},
		{"json_schema keyword", `{type: json_schema, name: c, schema: {type: object, format: email}}`, `unsupported JSON Schema keyword "format"`},
		{"tool_call missing tool", `{type: tool_call, name: c}`, "requires tool"},
		{"numeric missing target", `{type: numeric, name: c, tolerance: 1}`, "requires target"},
		{"numeric missing tolerance", `{type: numeric, name: c, target: 1}`, "requires tolerance"},
		{"numeric negative tolerance", `{type: numeric, name: c, target: 1, tolerance: -1}`, "must not be negative"},
		{"max_tokens empty", `{type: max_tokens, name: c}`, "requires finish_reason, min_tokens or max_tokens"},
		{"max_tokens reason", `{type: max_tokens, name: c, finish_reason: bogus}`, "finish_reason"},
		{"max_tokens bounds", `{type: max_tokens, name: c, min_tokens: 5, max_tokens: 2}`, "exceeds"},
		{"seed_hash count", `{type: seed_hash, name: c, count: 1}`, "between 2 and 10"},
		{"seed_hash value", `{type: seed_hash, name: c, value: abc}`, "lowercase 64-character sha256"},
		{"bad field path", `{type: exact, name: c, value: x, field: "a..b"}`, "dot-separated"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			src := suiteYAML("  - id: one\n    tags: [t]\n    messages: [{role: user, content: hi}]\n    checks:\n      - " + tc.check + "\n")
			_, err := Parse([]byte(src))
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err = %v, want containing %q", err, tc.want)
			}
		})
	}
}

func TestSuiteAndCaseValidation(t *testing.T) {
	cases := []struct {
		name string
		src  string
		want string
	}{
		{"bad version", "suite: s\nversion: 2\nmodels: {catalog: qwen2.5-0.5b}\ncases: []\n", "unsupported version 2"},
		{"missing suite name", "version: 1\nmodels: {catalog: qwen2.5-0.5b}\ncases: []\n", "field suite is required"},
		{"unknown catalog", "suite: s\nversion: 1\nmodels: {catalog: nope}\ncases: []\n", "unknown catalog model"},
		{"empty cases", "suite: s\nversion: 1\nmodels: {catalog: qwen2.5-0.5b}\ncases: []\n", "cases must not be empty"},
		{"duplicate case", suiteYAML(`
  - id: dup
    tags: [t]
    messages: [{role: user, content: hi}]
    checks: [{type: contains, name: a, value: hi}]
  - id: dup
    tags: [t]
    messages: [{role: user, content: hi}]
    checks: [{type: contains, name: a, value: hi}]
`), "duplicate case id"},
		{"missing tags", suiteYAML(`
  - id: one
    messages: [{role: user, content: hi}]
    checks: [{type: contains, name: a, value: hi}]
`), "tags must not be empty"},
		{"duplicate check name", suiteYAML(`
  - id: one
    tags: [t]
    messages: [{role: user, content: hi}]
    checks:
      - {type: contains, name: a, value: hi}
      - {type: contains, name: a, value: ho}
`), "duplicate check name"},
		{"missing checks", suiteYAML(`
  - id: one
    tags: [t]
    messages: [{role: user, content: hi}]
`), "either checks or expect_error"},
		{"bad role", suiteYAML(`
  - id: one
    tags: [t]
    messages: [{role: bot, content: hi}]
    checks: [{type: contains, name: a, value: hi}]
`), "role"},
		{"bad temperature", suiteYAML(`
  - id: one
    tags: [t]
    messages: [{role: user, content: hi}]
    options: {temperature: 3}
    checks: [{type: contains, name: a, value: hi}]
`), "temperature must be in [0,2]"},
		{"stop too many", suiteYAML(`
  - id: one
    tags: [t]
    messages: [{role: user, content: hi}]
    options: {stop: [a, b, c, d, e]}
    checks: [{type: contains, name: a, value: hi}]
`), "at most 4 sequences"},
		{"stop empty", suiteYAML(`
  - id: one
    tags: [t]
    messages: [{role: user, content: hi}]
    options: {stop: ""}
    checks: [{type: contains, name: a, value: hi}]
`), "must not be empty"},
		{"stop wrong type", suiteYAML(`
  - id: one
    tags: [t]
    messages: [{role: user, content: hi}]
    options: {stop: 5}
    checks: [{type: contains, name: a, value: hi}]
`), "options.stop must be a string or a list"},
		{"adapter_scale needs adapter", suiteYAML(`
  - id: one
    tags: [t]
    messages: [{role: user, content: hi}]
    options: {adapter_scale: 1}
    checks: [{type: contains, name: a, value: hi}]
`), "adapter_scale requires options.adapter"},
		{"adapter bad name", suiteYAML(`
  - id: one
    tags: [t]
    messages: [{role: user, content: hi}]
    options: {adapter: "bad name"}
    checks: [{type: contains, name: a, value: hi}]
`), "invalid adapter name"},
		{"response_format schema keyword", suiteYAML(`
  - id: one
    tags: [t]
    messages: [{role: user, content: hi}]
    options:
      response_format:
        type: json_schema
        schema: {type: object, format: email}
    checks: [{type: contains, name: a, value: hi}]
`), "unsupported JSON Schema keyword"},
		{"unknown kind", suiteYAML(`
  - id: one
    tags: [t]
    kind: video
    messages: [{role: user, content: hi}]
    checks: [{type: contains, name: a, value: hi}]
`), "unknown case kind"},
		{"embed options rejected", suiteYAML(`
  - id: one
    tags: [t]
    kind: embed
    texts: [hi]
    options: {max_tokens: 4}
    checks: [{type: contains, name: a, value: hi}]
`), "embed case does not accept options"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Parse([]byte(tc.src))
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err = %v, want containing %q", err, tc.want)
			}
		})
	}
}

func TestMediaBlockValidation(t *testing.T) {
	blockCase := func(role, blocks string) string {
		return suiteYAML(`
  - id: media
    tags: [t]
    messages:
      - role: ` + role + `
        content:
` + blocks + `
    checks: [{type: contains, name: a, value: ok}]
`)
	}
	bad := []struct {
		name   string
		blocks string
		want   string
	}{
		{"absolute path", "          - {type: image, path: /etc/passwd}", "must be relative"},
		{"dotdot path", "          - {type: image, path: eval/../secret.png}", `must not contain ".."`},
		{"drive path", "          - {type: audio, path: C:/secret.wav}", "must be relative"},
		{"empty path", "          - {type: image, path: \"\"}", "requires path"},
		{"unknown type", "          - {type: video, path: a.mp4}", "unknown block type"},
		{"text missing text", "          - {type: text}", "text block needs text"},
		{"image with text", "          - {type: image, path: a.png, text: hi}", "cannot set text"},
		{"text with path", "          - {type: text, text: hi, path: a.png}", "cannot set path"},
	}
	for _, tc := range bad {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Parse([]byte(blockCase("user", tc.blocks)))
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err = %v, want containing %q", err, tc.want)
			}
		})
	}
	if _, err := Parse([]byte(blockCase("assistant", "          - {type: image, path: a.png}"))); err == nil || !strings.Contains(err.Error(), "only supported in user messages") {
		t.Fatalf("assistant image: %v", err)
	}
	if _, err := Parse([]byte(blockCase("system", "          - {type: text, text: hi}"))); err == nil || !strings.Contains(err.Error(), "content blocks need role user or assistant") {
		t.Fatalf("system blocks: %v", err)
	}
	if _, err := Parse([]byte(blockCase("user", "          - {type: image, path: eval/fixtures/x.png}"))); err != nil {
		t.Fatalf("valid media block: %v", err)
	}
}

func TestAdapterHintSkip(t *testing.T) {
	src := `
suite: lora
version: 1
model_hint:
  catalog: qwen2.5-0.5b
  env: TINGLY_QWEN
  adapter_env: TINGLY_EVAL_LORA_TEST
  adapter: astro
cases:
  - id: one
    tags: [t]
    messages: [{role: user, content: hi}]
    checks: [{type: contains, name: a, value: hi}]
`
	suite, err := Parse([]byte(src))
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("TINGLY_EVAL_LORA_TEST", "")
	if reason := suite.SkipReason(); !strings.Contains(reason, "TINGLY_EVAL_LORA_TEST") || !strings.Contains(reason, "astro") {
		t.Fatalf("SkipReason = %q", reason)
	}
	t.Setenv("TINGLY_EVAL_LORA_TEST", filepath.Join(t.TempDir(), "adapter.gguf"))
	if reason := suite.SkipReason(); reason != "" {
		t.Fatalf("SkipReason with env set = %q", reason)
	}

	for _, tc := range []struct {
		name string
		src  string
		want string
	}{
		{"env without adapter", strings.Replace(src, "  adapter: astro\n", "", 1), "adapter_env requires"},
		{"adapter without env", strings.Replace(src, "  adapter_env: TINGLY_EVAL_LORA_TEST\n", "", 1), "adapter requires models.adapter_env"},
		{"bad env name", strings.Replace(src, "TINGLY_EVAL_LORA_TEST", "bad-name", 1), "invalid environment variable name"},
		{"bad adapter name", strings.Replace(src, "adapter: astro", "adapter: \"bad name\"", 1), "invalid adapter name"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Parse([]byte(tc.src))
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err = %v, want containing %q", err, tc.want)
			}
		})
	}
}

func TestLoadAndLoadDir(t *testing.T) {
	dir := t.TempDir()
	// Suite names must match the label regex; overwrite the suite line per file.
	writeSuite := func(file, name string) {
		t.Helper()
		src := "suite: " + name + "\nversion: 1\nmodels: {catalog: qwen2.5-0.5b}\ncases:\n  - id: one\n    tags: [t]\n    messages: [{role: user, content: hi}]\n    checks: [{type: contains, name: a, value: hi}]\n"
		if err := os.WriteFile(filepath.Join(dir, file), []byte(src), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	writeSuite("b.yaml", "beta")
	writeSuite("a.yaml", "alpha")
	if err := os.WriteFile(filepath.Join(dir, "ignore.txt"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	suites, err := LoadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(suites) != 2 || suites[0].Name != "alpha" || suites[1].Name != "beta" {
		t.Fatalf("LoadDir order: %+v", suites)
	}
	if SuiteName("eval/suites/text.yaml") != "text" {
		t.Fatal("SuiteName")
	}
	path := filepath.Join(dir, "a.yaml")
	s, err := Load(path)
	if err != nil || s.Path != path || s.Name != "alpha" {
		t.Fatalf("Load: %+v %v", s, err)
	}
}
