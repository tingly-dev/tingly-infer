// Package template resolves trusted local chat templates and renders text prompts.
// It does not choose devices, load weights or interpret generated tokens.
package template

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"unicode/utf8"

	"github.com/tingly-dev/tingly-infer/internal/chat"
	"github.com/tingly-dev/tingly-infer/llama"
	"github.com/tingly-dev/tingly-infer/tokenizer"
)

// Options selects at most one override. Zero values prefer embedded metadata.
type Options struct {
	File         string
	LlamaBuiltin string
	Raw          bool
}

type Source struct{ Kind, Text string }

func (s Source) Digest() string {
	return fmt.Sprintf("%x", sha256.Sum256([]byte(s.Kind+"\x00"+s.Text)))
}

// Native reports whether Select resolves s to a renderer the llama.cpp backend
// executes itself. Select never reads the Go tokenizer for those sources, so a
// caller that only needs the program may skip building the vocabulary and
// attach it later, when generation needs it to decode output.
func (s Source) Native() bool {
	switch s.Kind {
	case "llama":
		return true
	case "gguf":
		return declaredTemplateName(s.Text) && llama.IsBuiltinChatTemplate(s.Text)
	}
	return false
}

func read(path string) (string, error) {
	st, err := os.Lstat(path)
	if err != nil {
		return "", err
	}
	if !st.Mode().IsRegular() {
		return "", fmt.Errorf("expected regular template file %s", path)
	}
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	const limit = 4 << 20
	b, err := io.ReadAll(io.LimitReader(f, limit+1))
	if err != nil {
		return "", err
	}
	if len(b) > limit || !utf8.Valid(b) || len(strings.TrimSpace(string(b))) == 0 {
		return "", fmt.Errorf("invalid or oversized template file %s", path)
	}
	return string(b), nil
}

func Discover(path, embedded string, o Options) (Source, error) {
	if o.File != "" && (o.Raw || o.LlamaBuiltin != "") || o.Raw && o.LlamaBuiltin != "" {
		return Source{}, errors.New("choose only one template override")
	}
	if o.Raw {
		return Source{Kind: "raw"}, nil
	}
	if o.LlamaBuiltin != "" {
		return Source{"llama", o.LlamaBuiltin}, nil
	}
	if o.File != "" {
		s, err := read(o.File)
		return Source{"override", s}, err
	}
	if embedded != "" {
		return Source{"gguf", embedded}, nil
	}
	if path != "" {
		for _, name := range []string{"chat_template.jinja", "tokenizer_config.json"} {
			text, err := read(filepath.Join(filepath.Dir(path), name))
			if errors.Is(err, os.ErrNotExist) {
				continue
			}
			if err != nil {
				return Source{}, err
			}
			if name == "tokenizer_config.json" {
				var config struct {
					Template json.RawMessage `json:"chat_template"`
				}
				if err := json.Unmarshal([]byte(text), &config); err != nil {
					return Source{}, err
				}
				if len(config.Template) == 0 || string(config.Template) == "null" {
					continue
				}
				if err := json.Unmarshal(config.Template, &text); err != nil {
					var entries []struct {
						Name     string
						Template string
					}
					if err := json.Unmarshal(config.Template, &entries); err != nil {
						return Source{}, err
					}
					text = ""
					for _, e := range entries {
						if e.Name == "default" {
							text = e.Template
							break
						}
					}
				}
			}
			return Source{name, text}, nil
		}
	}
	return Source{Kind: "builtin"}, nil
}

// Select prefers internal/chat's structured tool and reasoning templates. Explicit
// files always execute their own formatting even if they contain known markers.
func Select(src Source, tok *tokenizer.Tokenizer, structured bool) (*chat.Template, *Program, error) {
	switch src.Kind {
	case "raw":
		return nil, &Program{Renderer: "raw"}, nil
	case "llama":
		return nil, &Program{Renderer: "llama", Builtin: src.Text}, nil
	case "builtin", "gguf":
		// A checkpoint may declare a llama.cpp built-in renderer by name
		// instead of embedding a Jinja program. That is a whole-renderer
		// choice: the request uses the native renderer alone, never a mix
		// with the Go or Jinja paths. An unknown name is rejected here so a
		// typo cannot silently fall through to another renderer.
		if src.Kind == "gguf" && declaredTemplateName(src.Text) {
			if !llama.IsBuiltinChatTemplate(src.Text) {
				return nil, nil, fmt.Errorf("tokenizer.chat_template declares unsupported llama.cpp chat template %q", src.Text)
			}
			return nil, &Program{Renderer: "llama", Builtin: src.Text}, nil
		}
		if src.Kind == "gguf" && !structured && strings.Contains(src.Text, "messages") {
			break
		}
		f, err := chat.Detect(chat.Meta{ChatTemplate: tok.ChatTemplate(), HasToken: tok.Has})
		if err == nil {
			prepareTokenizer(f, tok)
			return f, nil, nil
		}
		if src.Kind == "builtin" || !errors.Is(err, chat.ErrUnknownTemplate) {
			return nil, nil, err
		}
	}
	special := tok.Special()
	p, err := compile(src.Text, string(tok.TokenText(special.BOS)), string(tok.TokenText(special.EOS)))
	return nil, p, err
}

// declaredTemplateName reports whether text is shaped like a llama.cpp
// renderer name rather than a Jinja program. Registered names are lowercase
// identifiers with dots, dashes or underscores; Jinja templates contain
// braces, whitespace or message markers. The shape check is what lets an
// unregistered name fail with the unsupported-template error instead of a
// generic Jinja compile error, while an embedded text template still reaches
// the tokenizer-detected or Jinja paths.
func declaredTemplateName(text string) bool {
	if text == "" || len(text) > 64 {
		return false
	}
	for i := 0; i < len(text); i++ {
		c := text[i]
		switch {
		case c >= 'a' && c <= 'z', c >= '0' && c <= '9', c == '-', c == '_', c == '.':
		default:
			return false
		}
	}
	return true
}
