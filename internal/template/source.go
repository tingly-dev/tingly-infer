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

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/tokenizer"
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

// Select preserves GoInfer's structured tool and reasoning templates. Explicit
// files always execute their own formatting even if they contain known markers.
func Select(src Source, tok *tokenizer.Tokenizer, structured bool) (*chat.Template, *Program, error) {
	switch src.Kind {
	case "raw":
		return nil, &Program{Renderer: "raw"}, nil
	case "llama":
		return nil, &Program{Renderer: "llama", Builtin: src.Text}, nil
	case "builtin", "gguf":
		if src.Kind == "gguf" && !structured && strings.Contains(src.Text, "messages") {
			break
		}
		f, err := chat.DetectFor(tok)
		if err == nil {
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
