package eval

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"image"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
)

type chatCall struct {
	Msgs []contracts.Message
	Opt  contracts.ChatOptions
}

type fakeEngine struct {
	mu      sync.Mutex
	info    EngineInfo
	calls   []chatCall
	chatFn  func(ctx context.Context, msgs []contracts.Message, opt contracts.ChatOptions) (ChatResult, error)
	embedFn func(ctx context.Context, texts []string) ([][]float32, error)
	imageFn func(ctx context.Context, req ImageRequest) ([]ImageOutput, error)
	closed  bool
}

func newFakeEngine(fn func(context.Context, []contracts.Message, contracts.ChatOptions) (ChatResult, error)) *fakeEngine {
	return &fakeEngine{info: EngineInfo{Mode: "in-process", Engine: "fake", ModelID: "fake-model", ModelSHA256: strings.Repeat("a", 64), Quant: "Q8_0"}, chatFn: fn}
}

func (f *fakeEngine) Chat(ctx context.Context, msgs []contracts.Message, opt contracts.ChatOptions) (ChatResult, error) {
	f.mu.Lock()
	f.calls = append(f.calls, chatCall{Msgs: msgs, Opt: opt})
	fn := f.chatFn
	f.mu.Unlock()
	if fn == nil {
		return ChatResult{}, errors.New("no chat handler")
	}
	return fn(ctx, msgs, opt)
}

func (f *fakeEngine) Embed(ctx context.Context, texts []string) ([][]float32, error) {
	if f.embedFn != nil {
		return f.embedFn(ctx, texts)
	}
	return nil, errors.New("no embed handler")
}

func (f *fakeEngine) GenerateImage(ctx context.Context, req ImageRequest) ([]ImageOutput, error) {
	if f.imageFn != nil {
		return f.imageFn(ctx, req)
	}
	return nil, errors.New("no image handler")
}

func (f *fakeEngine) Info() EngineInfo { return f.info }

func (f *fakeEngine) Close() error {
	f.closed = true
	return nil
}

func (f *fakeEngine) callCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.calls)
}

func mustParse(t *testing.T, src string) *Suite {
	t.Helper()
	suite, err := Parse([]byte(src))
	if err != nil {
		t.Fatalf("parse suite: %v", err)
	}
	return suite
}

func TestRunSuiteReportsChecksAndTags(t *testing.T) {
	suite := mustParse(t, suiteYAML(`
  - id: ok-case
    tags: [en, text]
    messages: [{role: user, content: ok}]
    checks:
      - {type: contains, name: mentions ok, value: ok}
      - {type: json_schema, name: schema, schema: {type: object}}
  - id: fail-case
    tags: [en, json]
    messages: [{role: user, content: fail}]
    checks:
      - {type: contains, name: mentions hi, value: hi}
  - id: err-case
    tags: [zh, error]
    messages: [{role: user, content: err}]
    checks:
      - {type: contains, name: mentions hi, value: hi}
`))
	eng := newFakeEngine(func(_ context.Context, msgs []contracts.Message, _ contracts.ChatOptions) (ChatResult, error) {
		switch msgs[0].Content {
		case "ok":
			return ChatResult{Text: `{"ok": true}`, FinishReason: "stop", PromptTokens: 3, CompletionTokens: 2}, nil
		case "fail":
			return ChatResult{Text: "bye", FinishReason: "stop"}, nil
		default:
			return ChatResult{}, errors.New("boom")
		}
	})
	opts := RunOptions{ModelName: "fake", Fingerprint: BuildFingerprint(eng.info, nil, "v", testNow())}
	rep := RunAll(context.Background(), []*Suite{suite}, eng, opts)
	if rep.Schema != ReportSchema || rep.Model != "fake" || len(rep.Suites) != 1 {
		t.Fatalf("report envelope: %+v", rep)
	}
	sr := rep.Suites[0]
	if sr.Suite != "sample" || sr.Passed != 1 || sr.Failed != 2 || sr.Total != 3 || sr.PassRate != 1.0/3 {
		t.Fatalf("suite report: %+v", sr)
	}
	if sr.Tags["en"] != (TagSummary{Passed: 1, Total: 2}) || sr.Tags["zh"] != (TagSummary{Passed: 0, Total: 1}) {
		t.Fatalf("tags: %+v", sr.Tags)
	}
	if sr.HardChecks != (HardChecks{Passed: 1, Total: 1}) {
		t.Fatalf("hard checks: %+v", sr.HardChecks)
	}
	cases := sr.Cases
	if cases[0].Status != "pass" || len(cases[0].Checks) != 2 || !cases[0].Checks[0].Passed {
		t.Fatalf("ok case: %+v", cases[0])
	}
	if cases[1].Status != "fail" || cases[1].Checks[0].Passed || !strings.Contains(cases[1].Checks[0].Detail, "does not contain") {
		t.Fatalf("fail case: %+v", cases[1])
	}
	if cases[2].Status != "fail" || cases[2].Error != "boom" || cases[2].Checks[0].Passed || !strings.Contains(cases[2].Checks[0].Detail, "request failed: boom") {
		t.Fatalf("error case: %+v", cases[2])
	}
	if cases[0].OutputSHA256 != OutputHash(`{"ok": true}`, nil) || cases[0].Output != `{"ok": true}` {
		t.Fatalf("output fields: %+v", cases[0])
	}
}

func TestRunSuiteDefaultsAndOptions(t *testing.T) {
	suite := mustParse(t, suiteYAML(`
  - id: defaults
    tags: [t]
    messages: [{role: user, content: a}]
    checks: [{type: contains, name: c, value: ok}]
  - id: explicit
    tags: [t]
    messages: [{role: user, content: b}]
    options:
      max_tokens: 9
      temperature: 0.7
      seed: 99
      stop: ["END", "STOP"]
      thinking_budget: 12
      adapter: astro
      adapter_scale: 0.25
      tool_choice: {type: function, function: {name: f}}
      tools:
        - type: function
          function:
            name: f
            parameters: {type: object, properties: {x: {type: string}}}
      response_format:
        type: json_schema
        schema: {type: object}
    checks: [{type: contains, name: c, value: ok}]
  - id: stop-one
    tags: [t]
    messages: [{role: user, content: c}]
    options: {stop: "END"}
    checks: [{type: contains, name: c, value: ok}]
  - id: adapter-default-scale
    tags: [t]
    messages: [{role: user, content: d}]
    options: {adapter: astro}
    checks: [{type: contains, name: c, value: ok}]
  - id: adapter-zero-scale
    tags: [t]
    messages: [{role: user, content: e}]
    options: {adapter: astro, adapter_scale: 0}
    checks: [{type: contains, name: c, value: ok}]
`))
	eng := newFakeEngine(func(context.Context, []contracts.Message, contracts.ChatOptions) (ChatResult, error) {
		return ChatResult{Text: "ok", FinishReason: "stop"}, nil
	})
	sr := RunSuite(context.Background(), suite, eng, RunOptions{ModelName: "fake"})
	if sr.Passed != 5 || sr.Failed != 0 {
		t.Fatalf("suite failed: %+v", sr)
	}
	if eng.callCount() != 5 {
		t.Fatalf("calls = %d", eng.callCount())
	}
	eng.mu.Lock()
	defer eng.mu.Unlock()
	d := eng.calls[0].Opt
	if d.Temperature != 0 || d.Seed != 42 || d.MaxTokens != 64 || d.EnableThinking || d.Adapter != "" {
		t.Fatalf("defaults not applied: %+v", d)
	}
	e := eng.calls[1].Opt
	if e.MaxTokens != 9 || e.Temperature != 0.7 || e.Seed != 99 || len(e.Stop) != 2 || e.Stop[0] != "END" ||
		!e.EnableThinking || e.ThinkingBudget != 12 || e.Adapter != "astro" || e.AdapterScale != 0.25 {
		t.Fatalf("explicit options: %+v", e)
	}
	if len(e.Tools) != 1 || e.Tools[0].Function.Name != "f" || !strings.Contains(string(e.Tools[0].Function.Parameters), "string") {
		t.Fatalf("tools: %+v", e.Tools)
	}
	if !strings.Contains(string(e.ToolChoice), `"name":"f"`) {
		t.Fatalf("tool_choice: %s", e.ToolChoice)
	}
	if e.ResponseFormat == nil || e.ResponseFormat.Type != "json_schema" || !strings.Contains(string(e.ResponseFormat.Schema), `"type":"object"`) {
		t.Fatalf("response_format: %+v", e.ResponseFormat)
	}
	one := eng.calls[2].Opt
	if len(one.Stop) != 1 || one.Stop[0] != "END" {
		t.Fatalf("single stop: %+v", one.Stop)
	}
	ad := eng.calls[3].Opt
	if ad.Adapter != "astro" || ad.AdapterScale != 1 {
		t.Fatalf("adapter default scale: %+v", ad)
	}
	zero := eng.calls[4].Opt
	if zero.Adapter != "astro" || zero.AdapterScale != 0 {
		t.Fatalf("adapter zero scale: %+v", zero)
	}
}

func TestSeedHashRepeatsAndCount(t *testing.T) {
	suite := mustParse(t, suiteYAML(`
  - id: deterministic
    tags: [t]
    messages: [{role: user, content: hi}]
    checks:
      - {type: seed_hash, name: stable, count: 3}
      - {type: contains, name: hi, value: hi}
`))
	var n int
	var mu sync.Mutex
	eng := newFakeEngine(func(context.Context, []contracts.Message, contracts.ChatOptions) (ChatResult, error) {
		mu.Lock()
		n++
		i := n
		mu.Unlock()
		return ChatResult{Text: "hi", FinishReason: "stop", CompletionTokens: i}, nil
	})
	sr := RunSuite(context.Background(), suite, eng, RunOptions{})
	if sr.Passed != 1 || eng.callCount() != 3 || sr.Cases[0].Runs != 3 {
		t.Fatalf("deterministic seed_hash: %+v calls=%d", sr, eng.callCount())
	}

	// A varying answer fails seed_hash even when the other checks pass.
	var k int
	eng2 := newFakeEngine(func(context.Context, []contracts.Message, contracts.ChatOptions) (ChatResult, error) {
		k++
		return ChatResult{Text: "hi" + strings.Repeat("!", k), FinishReason: "stop"}, nil
	})
	sr = RunSuite(context.Background(), suite, eng2, RunOptions{})
	if sr.Passed != 0 || !strings.Contains(sr.Cases[0].Checks[0].Detail, "runs differ") {
		t.Fatalf("varying output should fail seed_hash: %+v", sr.Cases[0])
	}

	// -count repeats each case; every repetition must pass.
	suite2 := mustParse(t, suiteYAML(`
  - id: one
    tags: [t]
    messages: [{role: user, content: hi}]
    checks:
      - {type: exact, name: exact hi, value: hi}
`))
	calls := 0
	eng3 := newFakeEngine(func(context.Context, []contracts.Message, contracts.ChatOptions) (ChatResult, error) {
		calls++
		if calls == 2 {
			return ChatResult{Text: "no", FinishReason: "stop"}, nil
		}
		return ChatResult{Text: "hi", FinishReason: "stop"}, nil
	})
	sr = RunSuite(context.Background(), suite2, eng3, RunOptions{Count: 2})
	if sr.Passed != 0 || calls != 2 || !strings.Contains(sr.Cases[0].Checks[0].Detail, "run 2 failed") {
		t.Fatalf("count=2 failure: %+v calls=%d", sr.Cases[0], calls)
	}
	// seed_hash count raises the repetition count above -count.
	eng4 := newFakeEngine(func(context.Context, []contracts.Message, contracts.ChatOptions) (ChatResult, error) {
		return ChatResult{Text: "hi", FinishReason: "stop"}, nil
	})
	sr = RunSuite(context.Background(), suite, eng4, RunOptions{Count: 1})
	if sr.Passed != 1 || eng4.callCount() != 3 {
		t.Fatalf("seed_hash raises count: %+v calls=%d", sr, eng4.callCount())
	}
}

func TestExpectError(t *testing.T) {
	suite := mustParse(t, suiteYAML(`
  - id: matches
    tags: [t]
    messages: [{role: user, content: a}]
    expect_error: "object schema"
  - id: mismatch
    tags: [t]
    messages: [{role: user, content: b}]
    expect_error: "different error"
  - id: succeeds
    tags: [t]
    messages: [{role: user, content: c}]
    expect_error: "anything"
`))
	eng := newFakeEngine(func(_ context.Context, msgs []contracts.Message, _ contracts.ChatOptions) (ChatResult, error) {
		if msgs[0].Content == "c" {
			return ChatResult{Text: "fine", FinishReason: "stop"}, nil
		}
		return ChatResult{}, errors.New("tool parameters must be an OBJECT schema")
	})
	sr := RunSuite(context.Background(), suite, eng, RunOptions{})
	if sr.Passed != 1 || sr.Failed != 2 {
		t.Fatalf("expect_error counts: %+v", sr)
	}
	if sr.Cases[0].Status != "pass" || sr.Cases[0].Checks[0].Type != "expect_error" || !sr.Cases[0].Checks[0].Passed {
		t.Fatalf("matching error: %+v", sr.Cases[0])
	}
	if sr.Cases[1].Status != "fail" || !strings.Contains(sr.Cases[1].Checks[0].Detail, "does not contain") {
		t.Fatalf("mismatched error: %+v", sr.Cases[1])
	}
	if sr.Cases[2].Status != "fail" || !strings.Contains(sr.Cases[2].Checks[0].Detail, "succeeded, want error") {
		t.Fatalf("unexpected success: %+v", sr.Cases[2])
	}

	// -count repeats rejection cases while the error keeps matching.
	repeatSuite := mustParse(t, suiteYAML(`
  - id: reject
    tags: [t]
    messages: [{role: user, content: a}]
    expect_error: "object schema"
`))
	calls := 0
	repeatEng := newFakeEngine(func(context.Context, []contracts.Message, contracts.ChatOptions) (ChatResult, error) {
		calls++
		return ChatResult{}, errors.New("tool parameters must be an object schema")
	})
	sr = RunSuite(context.Background(), repeatSuite, repeatEng, RunOptions{Count: 3})
	if sr.Passed != 1 || calls != 3 || sr.Cases[0].Runs != 3 {
		t.Fatalf("expect_error count=3: %+v calls=%d", sr.Cases[0], calls)
	}
	// If a later repetition unexpectedly succeeds, the case fails.
	flaky := 0
	flakyEng := newFakeEngine(func(context.Context, []contracts.Message, contracts.ChatOptions) (ChatResult, error) {
		flaky++
		if flaky == 2 {
			return ChatResult{Text: "accepted", FinishReason: "stop"}, nil
		}
		return ChatResult{}, errors.New("tool parameters must be an object schema")
	})
	sr = RunSuite(context.Background(), repeatSuite, flakyEng, RunOptions{Count: 3})
	if sr.Passed != 0 || flaky != 2 || !strings.Contains(sr.Cases[0].Checks[0].Detail, "run 2 succeeded") {
		t.Fatalf("expect_error flaky: %+v flaky=%d", sr.Cases[0], flaky)
	}
}

func TestEmbedAndImageKinds(t *testing.T) {
	suite := mustParse(t, suiteYAML(`
  - id: embed
    tags: [embed]
    kind: embed
    texts: [hello, world]
    checks:
      - {type: json_schema, name: shape, schema: {type: object, properties: {count: {const: 2}, dimension: {const: 3}}, required: [count, dimension]}}
      - {type: numeric, name: dimension, field: dimension, target: 3, tolerance: 0}
      - {type: seed_hash, name: stable}
  - id: image
    tags: [image]
    kind: image
    prompt: a red cube
    width: 64
    height: 48
    steps: 2
    options: {seed: 7}
    checks:
      - {type: json_schema, name: shape, schema: {type: object, properties: {count: {const: 1}, width: {const: 64}, height: {const: 48}}, required: [count, width, height, pixel_sha256]}}
      - {type: numeric, name: width, field: width, target: 64, tolerance: 0}
      - {type: seed_hash, name: stable}
`))
	eng := newFakeEngine(nil)
	eng.embedFn = func(_ context.Context, texts []string) ([][]float32, error) {
		return [][]float32{{1, 2, 3}, {4, 5, 6}}, nil
	}
	var gotReq ImageRequest
	eng.imageFn = func(_ context.Context, req ImageRequest) ([]ImageOutput, error) {
		gotReq = req
		return []ImageOutput{{PNG: testPNG(t), Width: 64, Height: 48}}, nil
	}
	sr := RunSuite(context.Background(), suite, eng, RunOptions{ModelName: "fake"})
	if sr.Passed != 2 || sr.Failed != 0 {
		t.Fatalf("embed/image suite failed: %+v", sr.Cases)
	}
	if gotReq.Prompt != "a red cube" || gotReq.Width != 64 || gotReq.Height != 48 || gotReq.Steps != 2 || gotReq.Count != 0 || gotReq.Seed == nil || *gotReq.Seed != 7 {
		t.Fatalf("image request: %+v", gotReq)
	}
	var obs struct {
		Count  int      `json:"count"`
		Width  int      `json:"width"`
		Height int      `json:"height"`
		PNGSHA []string `json:"pixel_sha256"`
	}
	if err := json.Unmarshal([]byte(sr.Cases[1].Output), &obs); err != nil {
		t.Fatalf("image output json: %v (%q)", err, sr.Cases[1].Output)
	}
	if obs.Count != 1 || obs.Width != 64 || obs.Height != 48 || len(obs.PNGSHA) != 1 || len(obs.PNGSHA[0]) != 64 {
		t.Fatalf("image observation: %+v", obs)
	}
	// Image seed defaults to 42 too.
	suite2 := mustParse(t, suiteYAML(`
  - id: image-default-seed
    tags: [image]
    kind: image
    prompt: x
    checks: [{type: numeric, name: count, field: count, target: 1, tolerance: 0}]
`))
	eng.imageFn = func(_ context.Context, req ImageRequest) ([]ImageOutput, error) {
		gotReq = req
		return []ImageOutput{{PNG: testPNG(t), Width: 1, Height: 1}}, nil
	}
	sr2 := RunSuite(context.Background(), suite2, eng, RunOptions{})
	if sr2.Passed != 1 || gotReq.Seed == nil || *gotReq.Seed != 42 {
		t.Fatalf("default image seed: %+v", gotReq)
	}
}

func TestMediaBlocksLoadedAtRuntime(t *testing.T) {
	root := t.TempDir()
	pngPath := filepath.Join(root, "eval", "fixtures", "x.png")
	wavPath := filepath.Join(root, "benchmark", "media", "a.wav")
	for _, p := range []string{pngPath, wavPath} {
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(pngPath, []byte("png-one"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(wavPath, []byte("wav-one"), 0o644); err != nil {
		t.Fatal(err)
	}
	suite := mustParse(t, suiteYAML(`
  - id: media
    tags: [vision, audio]
    messages:
      - role: user
        content:
          - {type: text, text: describe}
          - {type: image, path: eval/fixtures/x.png}
          - {type: audio, path: benchmark/media/a.wav}
    checks: [{type: contains, name: ok, value: ok}]
  - id: text-blocks
    tags: [text]
    messages:
      - role: user
        content:
          - {type: text, text: hello}
          - {type: text, text: world}
    checks: [{type: contains, name: ok, value: ok}]
`))
	eng := newFakeEngine(func(context.Context, []contracts.Message, contracts.ChatOptions) (ChatResult, error) {
		return ChatResult{Text: "ok", FinishReason: "stop"}, nil
	})
	sr := RunSuite(context.Background(), suite, eng, RunOptions{RepoRoot: root})
	if sr.Passed != 2 {
		t.Fatalf("media suite failed: %+v", sr.Cases)
	}
	eng.mu.Lock()
	msg := eng.calls[0].Msgs[0]
	second := eng.calls[1].Msgs[0]
	eng.mu.Unlock()
	if msg.Content != "" || len(msg.Blocks) != 3 {
		t.Fatalf("blocks not mapped: %+v", msg)
	}
	if msg.Blocks[0].Type != contracts.BlockText || msg.Blocks[0].Text != "describe" {
		t.Fatalf("text block: %+v", msg.Blocks[0])
	}
	if msg.Blocks[1].Type != contracts.BlockImage || msg.Blocks[1].Source == nil || msg.Blocks[1].Source.MediaType != "image/png" ||
		msg.Blocks[1].Source.Data != base64.StdEncoding.EncodeToString([]byte("png-one")) {
		t.Fatalf("image block: %+v", msg.Blocks[1])
	}
	if msg.Blocks[2].Type != contracts.BlockAudio || msg.Blocks[2].Source == nil || msg.Blocks[2].Source.MediaType != "audio/wav" ||
		msg.Blocks[2].Source.Data != base64.StdEncoding.EncodeToString([]byte("wav-one")) {
		t.Fatalf("audio block: %+v", msg.Blocks[2])
	}
	if len(second.Blocks) != 2 || second.Content != "" {
		t.Fatalf("text block list: %+v", second)
	}

	// Files are read at run time: changing the file changes the next request.
	if err := os.WriteFile(pngPath, []byte("png-two"), 0o644); err != nil {
		t.Fatal(err)
	}
	again := RunSuite(context.Background(), suite, eng, RunOptions{RepoRoot: root})
	if again.Passed != 2 {
		t.Fatalf("second run failed: %+v", again.Cases)
	}
	eng.mu.Lock()
	got := eng.calls[len(eng.calls)-2].Msgs[0].Blocks[1].Source.Data
	eng.mu.Unlock()
	if got != base64.StdEncoding.EncodeToString([]byte("png-two")) {
		t.Fatalf("file was not re-read: %q", got)
	}

	// Missing file fails the case with a clear error.
	if err := os.Remove(wavPath); err != nil {
		t.Fatal(err)
	}
	sr = RunSuite(context.Background(), suite, eng, RunOptions{RepoRoot: root})
	if sr.Passed != 1 || !strings.Contains(sr.Cases[0].Error, "a.wav") {
		t.Fatalf("missing media: %+v", sr.Cases[0])
	}

	// Oversized media is rejected against the 8 MiB cap.
	big := filepath.Join(root, "eval", "fixtures", "big.png")
	f, err := os.Create(big)
	if err != nil {
		t.Fatal(err)
	}
	if err := f.Truncate((8 << 20) + 1); err != nil {
		t.Fatal(err)
	}
	f.Close()
	if err := os.WriteFile(pngPath, []byte("ok"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(wavPath, []byte("ok"), 0o644); err != nil {
		t.Fatal(err)
	}
	bigSuite := mustParse(t, suiteYAML(`
  - id: big
    tags: [vision]
    messages:
      - role: user
        content:
          - {type: image, path: eval/fixtures/big.png}
    checks: [{type: contains, name: ok, value: ok}]
`))
	sr = RunSuite(context.Background(), bigSuite, eng, RunOptions{RepoRoot: root})
	if sr.Passed != 0 || !strings.Contains(sr.Cases[0].Error, "exceeds") {
		t.Fatalf("oversize media: %+v", sr.Cases[0])
	}
	if err := os.WriteFile(filepath.Join(root, "eval", "fixtures", "bad.txt"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}

	// Paths cannot escape the repository root even when called directly.
	escapeSuite := mustParse(t, suiteYAML(`
  - id: escape
    tags: [vision]
    messages:
      - role: user
        content:
          - {type: image, path: eval/fixtures/x.png}
    checks: [{type: contains, name: ok, value: ok}]
`))
	escapeSuite.Cases[0].Messages[0].Content.Blocks[0].Path = "../outside.png"
	sr = RunSuite(context.Background(), escapeSuite, eng, RunOptions{RepoRoot: root})
	if sr.Passed != 0 || !strings.Contains(sr.Cases[0].Error, "must not contain") {
		t.Fatalf("escape path: %+v", sr.Cases[0])
	}
	if _, err := loadContentBlocks(root, []ContentBlock{{Type: "image", Path: "/abs.png"}}, ""); err == nil || !strings.Contains(err.Error(), "relative") {
		t.Fatalf("absolute path: %v", err)
	}
	if _, err := loadContentBlocks(root, []ContentBlock{{Type: "image", Path: "eval/fixtures/bad.txt"}}, ""); err == nil || !strings.Contains(err.Error(), ".png") {
		t.Fatalf("unsupported extension: %v", err)
	}
}

func TestWriteTableShowsFailedExpectError(t *testing.T) {
	rep := Report{Schema: ReportSchema, Suites: []SuiteReport{{
		Suite: "tools", Passed: 0, Failed: 1, Total: 1, PassRate: 0,
		Tags: map[string]TagSummary{"rejection": {Passed: 0, Total: 1}},
		Cases: []CaseReport{{
			ID: "bad-case", Tags: []string{"rejection"}, Status: "fail",
			Checks: []CheckResult{{Name: "expect_error", Type: "expect_error", Passed: false, Detail: `error "other" does not contain "object schema"`}},
		}},
	}}}
	var buf bytes.Buffer
	WriteTable(&buf, rep, false)
	out := buf.String()
	if !strings.Contains(out, "bad-case") || !strings.Contains(out, `does not contain "object schema"`) {
		t.Fatalf("failed expect_error case detail missing:\n%s", out)
	}
}

func TestWriteTableAndJSON(t *testing.T) {
	base := Baseline{Schema: BaselineSchema, Suite: "text", Model: "m", Fingerprint: fullFingerprint(), Cases: []CaseReport{
		caseReport("c1", "pass", checkResult("a", CheckContains, true)),
		caseReport("c2", "fail", checkResult("b", CheckContains, false)),
	}}
	cur := SuiteReport{
		Suite: "text", Passed: 1, Failed: 1, Total: 2, PassRate: 0.5,
		Tags:       map[string]TagSummary{"en": {Passed: 1, Total: 2}},
		HardChecks: HardChecks{},
		Cases: []CaseReport{
			caseReport("c1", "pass", checkResult("a", CheckContains, true)),
			caseReport("c2", "fail", CheckResult{Name: "b", Type: CheckContains, Passed: false, Detail: `output does not contain "hi": "bye"`}),
		},
		FingerprintWarnings: []string{"baseline has no fingerprint; comparison continues"},
	}
	cmp := CompareReports(base, cur, "base.json")
	cur.Comparison = &cmp
	rep := Report{Schema: ReportSchema, Model: "m", Date: "2026-01-01T00:00:00Z", Fingerprint: fullFingerprint(), Suites: []SuiteReport{
		cur,
		{Suite: "lora", Tags: map[string]TagSummary{}, Skipped: true, SkipReason: "needs TINGLY_LORA"},
	}}
	var buf bytes.Buffer
	WriteTable(&buf, rep, true)
	out := buf.String()
	for _, want := range []string{
		"suite", "passed/total", "pass-rate", "text", "1/2", "en=1/2",
		"lora", "skipped", "needs TINGLY_LORA",
		"PASS", "FAIL", "c2", "does not contain",
		"warning: text: baseline has no fingerprint",
		"comparison vs base.json: OK", "passed 1 -> 1",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("table output missing %q:\n%s", want, out)
		}
	}

	// A breach is shown as BREACH and a regressed case delta appears.
	cur2 := cur
	cur2.Passed = 0
	cur2.Cases = []CaseReport{
		caseReport("c1", "fail", checkResult("a", CheckContains, false)),
		caseReport("c2", "fail", checkResult("b", CheckContains, false)),
	}
	cmp2 := CompareReports(base, cur2, "base.json")
	cur2.Comparison = &cmp2
	buf.Reset()
	WriteTable(&buf, Report{Schema: ReportSchema, Suites: []SuiteReport{cur2}}, false)
	out = buf.String()
	for _, want := range []string{"BREACH", "regressed", "c1", "pass count dropped"} {
		if !strings.Contains(out, want) {
			t.Errorf("breach table missing %q:\n%s", want, out)
		}
	}

	var jb bytes.Buffer
	if err := WriteJSON(&jb, rep); err != nil {
		t.Fatal(err)
	}
	var decoded Report
	if err := json.Unmarshal(jb.Bytes(), &decoded); err != nil {
		t.Fatalf("WriteJSON: %v", err)
	}
	if decoded.Schema != ReportSchema || len(decoded.Suites) != 2 || !decoded.Suites[1].Skipped || decoded.Suites[0].Comparison == nil {
		t.Fatalf("decoded report: %+v", decoded)
	}
}

func TestOpenProcessEngineNeedsLibrary(t *testing.T) {
	ref := ModelRef{Name: "m", Path: filepath.Join(t.TempDir(), "missing.gguf"), AdapterName: "astro", AdapterPath: "adapter.gguf", AdapterSHA256: strings.Repeat("a", 64)}
	_, err := OpenProcessEngine(ref, "", "", 0)
	if err == nil || !IsEngineUnavailable(err) || !strings.Contains(err.Error(), "--library") {
		t.Fatalf("adapter without library: %v", err)
	}
	_, err = OpenProcessEngine(ModelRef{Name: "img", Path: "model.gguf", Image: true}, "llama", "", 0)
	if err == nil || !IsEngineUnavailable(err) || !strings.Contains(err.Error(), "image models need --library") {
		t.Fatalf("image without library: %v", err)
	}
	_, err = OpenProcessEngine(ModelRef{Name: "img", Path: "model.gguf", Image: true}, "llama", filepath.Join(t.TempDir(), "missing"), 0)
	if err == nil || !IsEngineUnavailable(err) || !strings.Contains(err.Error(), "stable-diffusion.cpp library") {
		t.Fatalf("image with missing library dir: %v", err)
	}
	// llama backend (explicit, or implied by a projector) without a usable library.
	_, err = OpenProcessEngine(ModelRef{Name: "m", Path: "model.gguf"}, "llama", "", 0)
	if err == nil || !IsEngineUnavailable(err) || !strings.Contains(err.Error(), "--library") {
		t.Fatalf("llama without library: %v", err)
	}
	_, err = OpenProcessEngine(ModelRef{Name: "m", Path: "model.gguf", ProjectorPath: "proj.gguf"}, "llama", "", 0)
	if err == nil || !IsEngineUnavailable(err) || !strings.Contains(err.Error(), "--library") {
		t.Fatalf("projector without library: %v", err)
	}
	_, err = OpenProcessEngine(ModelRef{Name: "m", Path: "model.gguf"}, "llama", filepath.Join(t.TempDir(), "nope"), 0)
	if err == nil || !IsEngineUnavailable(err) || !strings.Contains(err.Error(), "not available") {
		t.Fatalf("llama with missing library dir: %v", err)
	}
}

func TestResolveModel(t *testing.T) {
	dir := t.TempDir()
	emptyHome := t.TempDir()
	t.Setenv("HOME", emptyHome)
	t.Setenv("TINGLY_INFER_DIR", dir)
	t.Setenv("HF_HUB_CACHE", "")
	t.Setenv("HF_HOME", "")
	t.Setenv("XDG_CACHE_HOME", "")
	t.Setenv("TINGLY_QWEN", "")
	t.Setenv("TINGLY_LORA", "")
	modelFile := filepath.Join(dir, "models", "qwen2.5-0.5b", "model.gguf")
	if err := os.MkdirAll(filepath.Dir(modelFile), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(modelFile, []byte("weights"), 0o644); err != nil {
		t.Fatal(err)
	}

	ref, err := ResolveModel(context.Background(), "qwen2.5-0.5b", nil)
	if err != nil {
		t.Fatalf("installed catalog model: %v", err)
	}
	if ref.Name != "qwen2.5-0.5b" || ref.Catalog != "qwen2.5-0.5b" || ref.Path != modelFile || ref.Source != "installed" {
		t.Fatalf("installed ref: %+v", ref)
	}

	// Suite env hint overrides the installed copy.
	envModel := filepath.Join(t.TempDir(), "custom.gguf")
	if err := os.WriteFile(envModel, []byte("custom"), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("TINGLY_QWEN", envModel)
	ref, err = ResolveModel(context.Background(), "qwen2.5-0.5b", []ModelHint{{Catalog: "qwen2.5-0.5b", Env: "TINGLY_QWEN"}})
	if err != nil {
		t.Fatalf("env override: %v", err)
	}
	if ref.Path != envModel || ref.Source != "env" || ref.Name != "qwen2.5-0.5b" {
		t.Fatalf("env ref: %+v", ref)
	}

	// Missing file behind a set env hint is an explicit error.
	t.Setenv("TINGLY_QWEN", filepath.Join(t.TempDir(), "missing.gguf"))
	if _, err := ResolveModel(context.Background(), "qwen2.5-0.5b", []ModelHint{{Catalog: "qwen2.5-0.5b", Env: "TINGLY_QWEN"}}); err == nil || !IsModelNotFound(err) || !strings.Contains(err.Error(), "TINGLY_QWEN") {
		t.Fatalf("broken env hint: %v", err)
	}
	t.Setenv("TINGLY_QWEN", "")

	// Direct path.
	ref, err = ResolveModel(context.Background(), envModel, nil)
	if err != nil || ref.Name != "custom" || ref.Source != "path" {
		t.Fatalf("direct path: %+v %v", ref, err)
	}

	// env:VAR form and bare env var name.
	t.Setenv("TINGLY_MODEL_TEST", envModel)
	if ref, err = ResolveModel(context.Background(), "env:TINGLY_MODEL_TEST", nil); err != nil || ref.Path != envModel || ref.Source != "env" {
		t.Fatalf("env: form: %+v %v", ref, err)
	}
	if ref, err = ResolveModel(context.Background(), "TINGLY_MODEL_TEST", nil); err != nil || ref.Path != envModel {
		t.Fatalf("bare env: %+v %v", ref, err)
	}
	t.Setenv("TINGLY_MODEL_TEST", "")
	if _, err := ResolveModel(context.Background(), "env:TINGLY_MODEL_TEST", nil); err == nil || !IsModelNotFound(err) {
		t.Fatalf("unset env: %v", err)
	}

	// Unknown model and missing catalog model.
	if _, err := ResolveModel(context.Background(), "nonexistent-model", nil); err == nil || !IsModelNotFound(err) {
		t.Fatalf("unknown model: %v", err)
	}
	if err := os.Remove(modelFile); err != nil {
		t.Fatal(err)
	}
	_, err = ResolveModel(context.Background(), "qwen2.5-0.5b", []ModelHint{{Catalog: "qwen2.5-0.5b", Env: "TINGLY_QWEN"}})
	if err == nil || !IsModelNotFound(err) || !strings.Contains(err.Error(), "setup --model qwen2.5-0.5b") || !strings.Contains(err.Error(), "TINGLY_QWEN") {
		t.Fatalf("missing catalog model: %v", err)
	}

	// Adapter hint pins the adapter digest.
	if err := os.WriteFile(modelFile, []byte("weights"), 0o644); err != nil {
		t.Fatal(err)
	}
	adapter := filepath.Join(t.TempDir(), "adapter.gguf")
	if err := os.WriteFile(adapter, []byte("adapter-bytes"), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("TINGLY_LORA", adapter)
	hints := []ModelHint{{Catalog: "qwen2.5-0.5b", AdapterEnv: "TINGLY_LORA", Adapter: "astro"}}
	ref, err = ResolveModel(context.Background(), "qwen2.5-0.5b", hints)
	if err != nil {
		t.Fatalf("adapter resolution: %v", err)
	}
	wantSHA, _ := FileSHA256(adapter)
	if ref.AdapterName != "astro" || ref.AdapterPath != adapter || ref.AdapterSHA256 != wantSHA {
		t.Fatalf("adapter ref: %+v want sha %s", ref, wantSHA)
	}
	t.Setenv("TINGLY_LORA", filepath.Join(t.TempDir(), "missing.gguf"))
	if _, err := ResolveModel(context.Background(), "qwen2.5-0.5b", hints); err == nil || !strings.Contains(err.Error(), "TINGLY_LORA") {
		t.Fatalf("missing adapter: %v", err)
	}
	_ = emptyHome
}

// TestPixelStatsIgnoresPNGEncoding pins image hashes to pixels: the same
// pixels compressed differently (as Go 1.26 and 1.27 do) hash the same, and a
// changed pixel or size does not. The luma deviation tells a flat image from
// a picture.
func TestPixelStatsIgnoresPNGEncoding(t *testing.T) {
	img := image.NewRGBA(image.Rect(0, 0, 3, 2))
	for i := range img.Pix {
		img.Pix[i] = byte(i * 17)
	}
	encode := func(m image.Image, level png.CompressionLevel) []byte {
		var buf bytes.Buffer
		if err := (&png.Encoder{CompressionLevel: level}).Encode(&buf, m); err != nil {
			t.Fatal(err)
		}
		return buf.Bytes()
	}
	fast, best := encode(img, png.BestSpeed), encode(img, png.BestCompression)
	if bytes.Equal(fast, best) {
		t.Fatal("test needs two different PNG encodings")
	}
	a, sd, err := pixelStats(fast)
	if err != nil {
		t.Fatal(err)
	}
	if sd < 10 {
		t.Fatalf("varied image stddev = %v", sd)
	}
	if b, _, err := pixelStats(best); err != nil || a != b {
		t.Fatalf("same pixels hashed differently: %s vs %s (%v)", a, b, err)
	}
	img.Pix[0]++
	if c, _, _ := pixelStats(encode(img, png.DefaultCompression)); c == a {
		t.Fatal("changed pixel kept the hash")
	}
	flat := image.NewRGBA(image.Rect(0, 0, 2, 3))
	d, flatSD, _ := pixelStats(encode(flat, png.DefaultCompression))
	if d == a {
		t.Fatal("different size kept the hash")
	}
	if flatSD != 0 {
		t.Fatalf("flat image stddev = %v, want 0", flatSD)
	}
	if _, _, err := pixelStats([]byte("not a png")); err == nil {
		t.Fatal("invalid PNG accepted")
	}
}
