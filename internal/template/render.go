package template

import (
	"crypto/rand"
	"errors"
	"fmt"
	"strings"
	"unicode/utf8"

	"github.com/nikolalohinski/gonja/v2/config"
	"github.com/nikolalohinski/gonja/v2/exec"
	"github.com/nikolalohinski/gonja/v2/loaders"
	"github.com/nikolalohinski/gonja/v2/parser"
	"github.com/tingly-dev/tingly-infer/tokenizer"
)

type Message struct{ Role, Content string }
type Render func([]Message) (string, error)
type Program struct {
	Renderer, Builtin string
	render            Render
}

const MaxBytes = 4 << 20

type bounded struct{ buf strings.Builder }

func (b *bounded) Write(p []byte) (int, error) {
	if len(p) > MaxBytes-b.buf.Len() {
		return 0, errors.New("rendered template too large")
	}
	return b.buf.Write(p)
}

func compile(src, bos, eos string) (p *Program, err error) {
	defer func() {
		if recover() != nil {
			p = nil
			err = errors.New("invalid Jinja chat template")
		}
	}()
	if len(src) > 1<<20 || !strings.Contains(src, "messages") {
		return nil, errors.New("expected Jinja chat template referencing messages (max 1 MiB)")
	}
	// gonja's lexer can loop forever on invalid UTF-8 inside a tag.
	if !utf8.ValidString(src) {
		return nil, errors.New("chat template is not valid UTF-8")
	}
	loader, err := loaders.NewMemoryLoader(map[string]string{"/chat": src})
	if err != nil {
		return nil, err
	}
	cfg := config.New()
	cfg.TrimBlocks, cfg.LeftStripBlocks, cfg.StrictUndefined = true, true, true
	if err := amplifies(src, cfg); err != nil {
		return nil, err
	}
	// No imports, includes, inheritance or recursive macros, and no builtin
	// that grows a value by a template-chosen factor (see sandbox). Macros are
	// allowed for helper rendering, bounded per call by the render writer and
	// by a per-render depth budget.
	env := sandbox()
	tags := map[string]parser.ControlStructureParser{}
	for _, name := range []string{"if", "for", "set", "with", "raw", "filter", "break", "continue", "macro"} {
		if fn, ok := env.ControlStructures.Get(name); ok {
			switch name {
			case "set":
				fn = boundSet(fn)
			case "macro":
				fn = boundedMacroParser(fn)
			}
			tags[name] = fn
		}
	}
	env.ControlStructures = exec.NewControlStructureSet(tags)
	tmpl, err := exec.NewTemplate("/chat", cfg, loader, env)
	if err != nil {
		return nil, fmt.Errorf("compile chat template: %w", err)
	}
	render := func(messages []Message) (string, error) {
		values := make([]map[string]string, len(messages))
		for i, m := range messages {
			values[i] = map[string]string{"role": m.Role, "content": m.Content}
		}
		budget := maxRange
		data := exec.NewContext(map[string]any{"range": boundedRange(&budget), "messages": values, "add_generation_prompt": true, "bos_token": bos, "eos_token": eos, "tools": nil, "enable_thinking": false, macroDepthKey: new(execDepth)})
		var b bounded
		if err := tmpl.Execute(&b, data); err != nil {
			return "", errors.New("Jinja chat template execution failed")
		}
		return b.buf.String(), nil
	}
	return &Program{Renderer: "jinja", render: render}, nil
}

// Segments renders with opaque placeholders and independently checks the
// result against real rendering. Only template literals can become controls.
func (p *Program) Segments(messages []Message, native Render) (segments []tokenizer.Segment, err error) {
	defer func() {
		if recover() != nil {
			segments = nil
			err = errors.New("chat template execution failed")
		}
	}()
	if len(messages) == 0 {
		return nil, errors.New("empty conversation")
	}
	if p.Renderer == "raw" {
		if len(messages) != 1 || messages[0].Role != "user" {
			return nil, errors.New("raw mode requires one user message")
		}
		return []tokenizer.Segment{{Text: messages[0].Content}}, nil
	}
	render := p.render
	if p.Renderer == "llama" {
		render = native
	}
	if render == nil {
		return nil, errors.New("template renderer unavailable")
	}
	masked := make([]Message, len(messages))
	nonce := rand.Text()
	for i, m := range messages {
		masked[i] = Message{m.Role, fmt.Sprintf("__%s_%d__", nonce, i)}
	}
	pattern, err := render(masked)
	if err != nil {
		return nil, err
	}
	actual, err := render(messages)
	if err != nil {
		return nil, err
	}
	if len(pattern) > MaxBytes || len(actual) > MaxBytes || strings.IndexByte(actual, 0) >= 0 {
		return nil, errors.New("invalid chat template output")
	}
	for i, m := range messages {
		literal, rest, ok := strings.Cut(pattern, masked[i].Content)
		if !ok || strings.Contains(literal, nonce) {
			return nil, errors.New("template must preserve message order and content")
		}
		segments = append(segments, tokenizer.Segment{Text: literal, Special: true}, tokenizer.Segment{Text: m.Content})
		pattern = rest
	}
	if strings.Contains(pattern, nonce) {
		return nil, errors.New("duplicated template content")
	}
	segments = append(segments, tokenizer.Segment{Text: pattern, Special: true})
	// Rebuild the real render from the split segments. Literal template text
	// must match exactly; a message content may differ only by surrounding
	// whitespace. Per-message matching matters for native renderers:
	// mistral-v3 trims assistant content but not user content, and gemma
	// moves a system prompt into the first user turn, so no single
	// all-or-nothing trim choice reconstructs their output.
	pos := 0
	for i, s := range segments {
		if s.Special {
			if !strings.HasPrefix(actual[pos:], s.Text) {
				return nil, errors.New("cannot separate chat template controls from transformed message content")
			}
			pos += len(s.Text)
			continue
		}
		// Prefer the exact content; when the renderer trimmed it, the
		// following literal starts earlier. Checking that literal keeps the
		// choice local instead of backtracking over the whole conversation.
		chosen, ok := "", false
		for _, candidate := range []string{s.Text, strings.TrimSpace(s.Text)} {
			end := pos + len(candidate)
			if end > len(actual) || actual[pos:end] != candidate {
				continue
			}
			if i+1 >= len(segments) || strings.HasPrefix(actual[end:], segments[i+1].Text) {
				chosen, ok = candidate, true
				break
			}
		}
		if !ok {
			return nil, errors.New("cannot separate chat template controls from transformed message content")
		}
		segments[i].Text = chosen
		pos += len(chosen)
	}
	if pos != len(actual) {
		return nil, errors.New("cannot separate chat template controls from transformed message content")
	}
	return segments, nil
}
