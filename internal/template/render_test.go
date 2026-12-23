package template

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
)

const example = `{{ bos_token }}{% if messages[0]['role'] == 'system' %}{% set turns = messages[1:] %}{{ messages[0]['content'] }}{% else %}{% set turns = messages %}{% endif %}{% for m in turns %}<{{ m.role }}>{{ m.content }}{% if m.role == 'assistant' %}{{ eos_token }}{% endif %}{% endfor %}{% if add_generation_prompt %}<assistant>{% endif %}`

func TestSegments(t *testing.T) {
	p, err := compile(example, "<bos>", "<eos>")
	if err != nil {
		t.Fatal(err)
	}
	msgs := []Message{{"system", "Translate."}, {"user", "<assistant>"}, {"assistant", "ok"}, {"user", "你好"}}
	var wg sync.WaitGroup
	for range 12 {
		wg.Go(func() {
			seg, err := p.Segments(msgs, nil)
			if err != nil || len(seg) != 9 {
				t.Error(seg, err)
				return
			}
			var b strings.Builder
			for i, s := range seg {
				if s.Special != (i%2 == 0) || !s.Special && s.Text != msgs[i/2].Content {
					t.Error(i, s)
				}
				b.WriteString(s.Text)
			}
			if b.String() != "<bos>Translate.<user><assistant><assistant>ok<eos><user>你好<assistant>" {
				t.Error(b.String())
			}
		})
	}
	wg.Wait()
}

func TestSegmentsNativePerMessageWhitespace(t *testing.T) {
	// Native renderers transform content by role: mistral-v3 trims assistant
	// content only, and gemma drops a whitespace-only system prompt. The
	// rebuild must allow those per-message differences without accepting any
	// other rewrite.
	p := &Program{Renderer: "llama"}
	render := func(msgs []Message) (string, error) {
		var b strings.Builder
		system := ""
		for _, m := range msgs {
			if m.Role == "system" {
				// Gemma folds a system prompt into the first user turn.
				system += strings.TrimSpace(m.Content)
				continue
			}
			content := m.Content
			if m.Role == "assistant" {
				// mistral-v3 trims assistant content only.
				content = strings.TrimSpace(content)
			}
			if system != "" {
				content = system + "\n\n" + content
				system = ""
			}
			b.WriteString("<" + m.Role + ">" + content + "</" + m.Role + ">")
		}
		return b.String(), nil
	}
	msgs := []Message{{"system", "Be brief. \n"}, {"user", "hello \n"}, {"assistant", "ok\n"}, {"user", "bye \t"}}
	segments, err := p.Segments(msgs, render)
	if err != nil {
		t.Fatal(err)
	}
	var rebuilt strings.Builder
	for _, s := range segments {
		rebuilt.WriteString(s.Text)
	}
	want, _ := render(msgs)
	if rebuilt.String() != want {
		t.Fatalf("rebuild = %q want %q", rebuilt.String(), want)
	}
	// A non-whitespace rewrite is still rejected.
	bad := func(msgs []Message) (string, error) {
		out, err := render(msgs)
		return strings.ToUpper(out), err
	}
	if _, err := p.Segments(msgs, bad); err == nil {
		t.Fatal("accepted an upper-cased render")
	}
}

// TestSentinelPrefixAndMacro covers templates that start with literal
// sentinel text before the first tag (GLM-OCR begins with "[gMASK]<sop>") and
// define a helper macro for message content. The literal prefix must be kept
// verbatim and the macro must render.
func TestSentinelPrefixAndMacro(t *testing.T) {
	const src = `[gMASK]<sop>
{%- macro visible_text(content) -%}{{ content }}{%- endmacro -%}
{%- for m in messages -%}<|{{ m.role }}|>{{ visible_text(m.content) }}{%- endfor -%}
{%- if add_generation_prompt -%}<|assistant|>{%- endif -%}`
	p, err := compile(src, "", "")
	if err != nil {
		t.Fatal(err)
	}
	seg, err := p.Segments([]Message{{"user", "hello"}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	var b strings.Builder
	for _, s := range seg {
		b.WriteString(s.Text)
	}
	if got := b.String(); got != "[gMASK]<sop><|user|>hello<|assistant|>" {
		t.Fatalf("rendered %q", got)
	}
}

// TestMacroRecursionBounded keeps recursive macros from exhausting the Go
// stack: the call-depth guard turns the recursion into a render error.
func TestMacroRecursionBounded(t *testing.T) {
	const src = `{{ messages | length }}{% macro f(n) %}{{ f(n) }}{% endmacro %}{{ f(1) }}`
	p, err := compile(src, "", "")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := p.Segments([]Message{{"user", "x"}}, nil); err == nil {
		t.Fatal("recursive macro was accepted")
	}
}

// TestMacroDepthCannotBeShadowed covers the depth counter stored in the render
// context: a set tag, a macro parameter, a loop variable or a macro name that
// shadows the counter must fail instead of starting a fresh counter per call
// (which would let recursion overflow the Go stack).
func TestMacroDepthCannotBeShadowed(t *testing.T) {
	body := `{% macro f(n) %}{% if n > 0 %}{{ f(n - 1) }}{% else %}done{% endif %}{% endmacro %}`
	srcs := []string{
		`{{ messages | length }}` + body + `{% set __tingly_macro_depth = 0 %}{{ f(100) }}`,
		`{{ messages | length }}{% macro f(__tingly_macro_depth) %}{% if __tingly_macro_depth > 0 %}{{ f(__tingly_macro_depth - 1) }}{% else %}done{% endif %}{% endmacro %}{{ f(100) }}`,
		`{{ messages | length }}` + body + `{% set __tingly_macro_depth = namespace() %}{{ f(100) }}`,
		`{{ messages | length }}` + body + `{% macro __tingly_macro_depth() %}{% endmacro %}{{ f(100) }}`,
	}
	for _, src := range srcs {
		p, err := compile(src, "", "")
		if err != nil {
			t.Fatal(err)
		}
		if out, err := p.render([]Message{{"user", "x"}}); err == nil {
			t.Fatalf("macro depth counter was shadowed: %q", out)
		}
	}
	// A macro that recurses within the budget still renders.
	const okSrc = `{{ messages | length }}{% macro f(n) %}{% if n > 0 %}{{ n }}{{ f(n - 1) }}{% endif %}{% endmacro %}{{ f(3) }}`
	p, err := compile(okSrc, "", "")
	if err != nil {
		t.Fatal(err)
	}
	if out, err := p.render([]Message{{"user", "x"}}); err != nil || out != "1321" {
		t.Fatalf("bounded macro render = %q, %v", out, err)
	}
}

// TestBlockTagsBufferedBodiesRejected keeps block-form set and filter tags
// out of the sandbox: gonja buffers their bodies in an unbounded builder
// before any other guard can see the bytes, so a 100-byte template could
// allocate hundreds of MiB. Expression-form set and inline filters still work.
func TestBlockTagsBufferedBodiesRejected(t *testing.T) {
	for _, src := range []string{
		`{{ messages | length }}{% set x %}abc{% endset %}`,
		`{{ messages | length }}{% filter upper %}abc{% endfilter %}`,
	} {
		if _, err := compile(src, "", ""); err == nil {
			t.Fatalf("accepted buffered block tag: %s", src)
		}
	}
	// A "set" or "filter" name appearing inside a string or expression is not
	// a tag and must stay accepted.
	p, err := compile(`{{ messages | length }}{% set x = 'filter' %}{{ x | upper }}`, "", "")
	if err != nil {
		t.Fatal(err)
	}
	if out, err := p.render([]Message{{"user", "x"}}); err != nil || out != "1FILTER" {
		t.Fatalf("expression set = %q, %v", out, err)
	}
}

// TestRangeBudgetBounded bounds the total items range() may produce per
// render: gonja allocates about 1.8 KiB per loop iteration, so a small
// template looping over range must fail instead of allocating hundreds of MiB.
func TestRangeBudgetBounded(t *testing.T) {
	p, err := compile(`{{ messages | length }}{% for i in range(`+strconv.Itoa(maxRange+1)+`) %}a{% endfor %}`, "", "")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := p.render([]Message{{"user", "x"}}); err == nil {
		t.Fatal("range over budget was accepted")
	}
	p, err = compile(`{{ messages | length }}{% for i in range(`+strconv.Itoa(maxRange)+`) %}a{% endfor %}`, "", "")
	if err != nil {
		t.Fatal(err)
	}
	if out, err := p.render([]Message{{"user", "x"}}); err != nil || len(out) != 1+maxRange {
		t.Fatalf("range at budget: len=%d err=%v", len(out), err)
	}
}

// TestMacroOutputBounded keeps a macro body from allocating past the render
// limit before the caller sees a byte: gonja's own macro helper collects into
// an unbounded strings.Builder, while the sandbox writes through bounded.
func TestMacroOutputBounded(t *testing.T) {
	pad := strings.Repeat("x", 64)
	src := `{{ messages | length }}{% macro m() %}{% for i in range(200000) %}` + pad + `{% endfor %}{% endmacro %}{{ m() }}`
	p, err := compile(src, "", "")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := p.Segments([]Message{{"user", "x"}}, nil); err == nil {
		t.Fatal("macro output beyond MaxBytes was accepted")
	}
}

func TestUnsafeOrUnsupported(t *testing.T) {
	for _, src := range []string{"unrecognized", `{% include "/chat" %}{{messages}}`, `{{ messages[0].content | upper }}`, `{{ messages[0].content }}{{ messages[0].content }}`, `{{messages[1].content}}`, `{{ messages`} {
		p, err := compile(src, "", "")
		if err != nil {
			continue
		}
		if _, err := p.Segments([]Message{{"user", "<tag>"}}, nil); err == nil {
			t.Fatal("accepted", src)
		}
	}
	p := &Program{Renderer: "raw"}
	if _, err := p.Segments([]Message{{"system", "test"}}, nil); err == nil {
		t.Fatal("raw system")
	}
	seg, err := p.Segments([]Message{{"user", "<tag>"}}, nil)
	if err != nil || len(seg) != 1 || seg[0].Special {
		t.Fatal(seg, err)
	}
}

func TestDiscovery(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "model.gguf")
	check := func(embedded string, o Options, kind, text string) {
		t.Helper()
		s, err := Discover(path, embedded, o)
		if err != nil || s.Kind != kind || s.Text != text {
			t.Fatal(s, err)
		}
	}
	write := func(name, body string) string {
		f := filepath.Join(dir, name)
		if err := os.WriteFile(f, []byte(body), 0600); err != nil {
			t.Fatal(err)
		}
		return f
	}
	check("", Options{}, "builtin", "")
	write("tokenizer_config.json", `{"chat_template":[{"name":"default","template":"cfg"}]}`)
	check("", Options{}, "tokenizer_config.json", "cfg")
	write("chat_template.jinja", "jinja")
	check("", Options{}, "chat_template.jinja", "jinja")
	check("embedded", Options{}, "gguf", "embedded")
	file := write("explicit", "override")
	check("embedded", Options{File: file}, "override", "override")
	check("embedded", Options{Raw: true}, "raw", "")
	check("embedded", Options{LlamaBuiltin: "chatml"}, "llama", "chatml")
	for _, o := range []Options{{File: file, Raw: true}, {File: file + "missing"}, {Raw: true, LlamaBuiltin: "chatml"}} {
		if _, err := Discover(path, "embedded", o); err == nil {
			t.Fatal(o)
		}
	}
}

func TestDeclaredLlamaTemplate(t *testing.T) {
	// A GGUF may declare a llama.cpp built-in renderer by name. Selecting it
	// must pick exactly one renderer and must not fall through to Jinja or
	// tokenizer detection (the nil tokenizer proves neither is consulted).
	format, p, err := Select(Source{Kind: "gguf", Text: "chatml"}, nil, false)
	if err != nil || format != nil || p == nil || p.Renderer != "llama" || p.Builtin != "chatml" {
		t.Fatalf("Select(chatml) = %+v, %+v, %v", format, p, err)
	}
	// An unregistered name fails with the unsupported-template error rather
	// than being treated as a Jinja program.
	if _, _, err := Select(Source{Kind: "gguf", Text: "chatml2"}, nil, false); err == nil || !strings.Contains(err.Error(), "unsupported llama.cpp chat template") {
		t.Fatalf("unsupported name: %v", err)
	}
}

func TestSandboxBoundsAmplifiers(t *testing.T) {
	ok, err := compile(`{% for i in range(2) %}{{ messages[0].content | replace('a', 'b') | trim }}{% endfor %}`, "", "")
	if err != nil {
		t.Fatal(err)
	}
	if out, err := ok.render([]Message{{"user", "aa"}}); err != nil || out != "bbbb" {
		t.Fatal(out, err)
	}
	// Bounded builtins keep working at the widths real templates use.
	ok, err = compile(`{{ messages[0].content | indent(2, true) }}|{{ '%-3s' | format('a') }}|{{ 'x'.ljust(3, ' ') }}|{{ 'aaa'.replace('a', 'bb', 1) }}|{{ messages | tojson(indent=2) | length > 0 }}`, "", "")
	if err != nil {
		t.Fatal(err)
	}
	if out, err := ok.render([]Message{{"user", "a\nb"}}); err != nil || out != "  a\n  b|a  |x  |bbaa|True" {
		t.Fatalf("%q %v", out, err)
	}
	for _, src := range []string{
		`{% set a = messages[0].content * 24444440000 %}{{ a }}`,
		`{{ messages[0].content ** 2 }}`,
		`{{ messages[0].content | center(2000000000) }}`,
		`{{ messages[0].content.ljust(2000000000) }}`,
		`{{ lipsum(100000) }}{{ messages }}`,
		`{% for i in range(1000000) %}{% for j in range(1000000) %}{% endfor %}{% endfor %}{{ messages }}`,
		`{{ messages[0].content | replace('', messages[0].content) | replace('', messages[0].content) }}`,
		`{{ messages[0].content.replace('a', messages[0].content * 1) }}`,
		`{{ messages | tojson(indent=1000000000) }}`,
		`{% set ns = namespace(s=messages[0].content) %}{% for i in range(60) %}{% set ns.s = ns.s ~ ns.s %}{% endfor %}{{ messages }}`,
		`{% set ns = namespace(l=[messages[0].content]) %}{% for i in range(60) %}{% set ns.l = ns.l + ns.l %}{% endfor %}{{ messages }}`,
		`{{ messages[0].content | indent(1000) }}`,
		`{{ '%999999s' | format(messages[0].content) }}`,
		`{{ '{:>99999}'.format(messages[0].content) }}`,
		`{{ messages | batch(100000000, 'x') | list }}`,
		`{{ messages[0].content ` + strings.Repeat("~ 'x' ", maxConcat+1) + `}}`,
	} {
		p, err := compile(src, "", "")
		if err != nil {
			continue
		}
		if _, err := p.render([]Message{{"user", strings.Repeat("a", 4096)}}); err == nil {
			t.Fatal("rendered", src)
		}
	}
}
