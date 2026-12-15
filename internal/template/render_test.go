package template

import (
	"os"
	"path/filepath"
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
