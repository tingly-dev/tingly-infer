package chat

import (
	"strings"
	"unicode"
)

// Each constructor returns a family's renderer, matching HuggingFace's
// apply_chat_template for the checkpoint's template byte for byte on the
// shapes the census covers (testdata/codec). Renderers only sp() genuine
// special tokens of the family; everything else is ct() text.

// Gemma3 is "<bos>" then "<start_of_turn>{role}\n{content}<end_of_turn>\n"
// per turn (assistant renders as model). It has no system role: the system
// prompt is folded into the first user turn.
func Gemma3() *Template {
	return newTemplate("gemma3", []string{"<end_of_turn>"}, func(_ *Template, system string, turns []Turn) []Segment {
		var b segBuf
		b.sp("<bos>")
		first := true
		for _, t := range turns {
			role, content := "user", t.Content
			if t.Role == "assistant" {
				role = "model"
			} else if first {
				first = false
				if system != "" {
					content = system + "\n\n" + content
				}
			}
			b.sp("<start_of_turn>")
			b.ct(role + "\n" + content)
			b.sp("<end_of_turn>")
			b.ct("\n")
		}
		b.sp("<start_of_turn>")
		b.ct("model\n")
		return b.segs
	})
}

// Gemma4 is "<bos>", a system turn "<|turn>system\n{system}<turn|>\n", one
// "<|turn>{role}\n{content}<turn|>\n" per turn, and the generation prompt with
// the closed thinking scaffold "<|turn>model\n<|channel>thought\n<channel|>".
func Gemma4() *Template {
	return newTemplate("gemma4", []string{"<turn|>"}, func(_ *Template, system string, turns []Turn) []Segment {
		return gemma4Segments(system, turns, gemma4Opts{scaffold: true})
	})
}

// gemma4Opts are the choices of a Gemma 4 render.
type gemma4Opts struct {
	think    bool // enable_thinking=true: the system turn opens with <|think|>
	hist     bool // assistant reasoning follows the template's history rule
	old      bool // the first template: reasoning is kept only with a tool call
	scaffold bool // the thinking-off prompt carries the closed channel
}

func gemma4Segments(system string, turns []Turn, o gemma4Opts) []Segment {
	var b segBuf
	b.sp("<bos>")
	if system != "" || o.think {
		b.sp("<|turn>")
		if o.think {
			b.ct("system\n")
			b.sp("<|think|>")
			b.ct("\n" + system)
		} else {
			b.ct("system\n" + system)
		}
		b.sp("<turn|>")
		b.ct("\n")
	}
	lu := lastUserIndex(turns)
	for i, t := range turns {
		model := t.Role == "assistant"
		// With the history rule, consecutive assistant messages are one model
		// turn, as the template writes them.
		joinsPrev := model && o.hist && i > 0 && turns[i-1].Role == "assistant"
		joinsNext := model && o.hist && i+1 < len(turns) && turns[i+1].Role == "assistant"
		if !joinsPrev {
			b.sp("<|turn>")
		}
		switch {
		case model && o.hist:
			if !joinsPrev {
				b.ct("model\n")
			}
			// The tool loop in progress keeps its reasoning; earlier turns do not.
			if t.Reasoning != "" && i > lu && !o.old {
				b.sp("<|channel>")
				b.ct("thought\n" + t.Reasoning + "\n")
				b.sp("<channel|>")
			}
			b.ct(stripChannels(t.Content))
		case model:
			b.ct("model\n" + t.Content)
		default:
			b.ct("user\n" + t.Content)
		}
		if !joinsNext {
			b.sp("<turn|>")
			b.ct("\n")
		}
	}
	b.sp("<|turn>")
	b.ct("model\n")
	if !o.think && o.scaffold {
		b.sp("<|channel>")
		b.ct("thought\n")
		b.sp("<channel|>")
	}
	return b.segs
}

// ChatML (Qwen and most byte-level families) is
// "<|im_start|>{role}\n{content}<|im_end|>\n" per turn, a leading system turn
// when given, and the generation prompt "<|im_start|>assistant\n".
func ChatML() *Template {
	return newTemplate("chatml", []string{"<|im_end|>"}, func(_ *Template, system string, turns []Turn) []Segment {
		return chatMLSegments(system, turns, histNone)
	})
}

// Mellum2 (JetBrains) renders ChatML; Detect names it from its
// normalize_content macro.
func Mellum2() *Template {
	t := ChatML()
	t.name = "mellum2"
	return t
}

// chatMLSegments renders ChatML with the history rule hist for assistant
// turns; histNone renders each turn's content as given.
func chatMLSegments(system string, turns []Turn, hist histKind) []Segment {
	var b segBuf
	if system != "" {
		b.sp("<|im_start|>")
		b.ct("system\n" + system)
		b.sp("<|im_end|>")
		b.ct("\n")
	}
	lq := lastQueryIndex(turns)
	for i, t := range turns {
		b.sp("<|im_start|>")
		if t.Role == "assistant" && hist != histNone {
			block, reasoning, content := qwenAssistant(hist, t, i, lq, i == len(turns)-1)
			if block {
				b.ct("assistant\n")
				b.sp("<think>")
				b.ct("\n" + reasoning + "\n")
				b.sp("</think>")
				b.ct("\n\n" + content)
			} else {
				b.ct("assistant\n" + content)
			}
		} else {
			b.ct(t.Role + "\n" + t.Content)
		}
		b.sp("<|im_end|>")
		b.ct("\n")
	}
	b.sp("<|im_start|>")
	b.ct("assistant\n")
	return b.segs
}

// Phi3 is Phi-3-mini-4k-instruct's current template:
// "<|{role}|>\n{content}<|end|>\n" per turn, a leading system turn when given,
// and the generation prompt "<|assistant|>\n". No BOS.
func Phi3() *Template {
	return newTemplate("phi3", []string{"<|end|>", "<|endoftext|>"}, func(_ *Template, system string, turns []Turn) []Segment {
		var b segBuf
		if system != "" {
			b.sp("<|system|>")
			b.ct("\n" + system)
			b.sp("<|end|>")
			b.ct("\n")
		}
		for _, t := range turns {
			b.sp("<|" + t.Role + "|>")
			b.ct("\n" + t.Content)
			b.sp("<|end|>")
			b.ct("\n")
		}
		b.sp("<|assistant|>")
		b.ct("\n")
		return b.segs
	})
}

// Phi3Orig is the template Phi-3-mini-4k-instruct first shipped (and its q4
// GGUF carries): "<s>", each user turn followed by the generation prompt, and
// no system branch, so a system prompt is dropped as HF drops it.
func Phi3Orig() *Template {
	return newTemplate("phi3_orig", []string{"<|end|>", "<|endoftext|>"}, func(_ *Template, _ string, turns []Turn) []Segment {
		var b segBuf
		b.sp("<s>")
		for _, t := range turns {
			if t.Role == "assistant" {
				b.ct(t.Content)
				b.sp("<|end|>")
				b.ct("\n")
				continue
			}
			b.sp("<|user|>")
			b.ct("\n" + t.Content)
			b.sp("<|end|>")
			b.ct("\n")
			b.sp("<|assistant|>")
			b.ct("\n")
		}
		return b.segs
	})
}

// GlmOCR is zai-org/GLM-OCR's template: "[gMASK]<sop>", an optional
// "<|system|>\n{system}", "<|user|>\n{content}" or
// "<|assistant|>\n<think></think>\n{content}" per turn, and "<|assistant|>\n".
// The next role marker closes a turn. Tools and thinking are not rendered.
func GlmOCR() *Template {
	return newTemplate("glm_ocr", []string{"<|endoftext|>", "<|user|>"}, func(_ *Template, system string, turns []Turn) []Segment {
		var b segBuf
		b.sp("[gMASK]")
		b.sp("<sop>")
		if system != "" {
			b.sp("<|system|>")
			b.ct("\n" + system)
		}
		for _, t := range turns {
			if t.Role == "assistant" {
				b.sp("<|assistant|>")
				b.ct("\n")
				b.sp("<think>")
				b.sp("</think>")
				b.ct("\n" + strings.TrimSpace(t.Content))
				continue
			}
			b.sp("<|user|>")
			b.ct("\n" + t.Content)
		}
		b.sp("<|assistant|>")
		b.ct("\n")
		return b.segs
	})
}

// Llama3 is "<|begin_of_text|>", a system block that always carries the
// knowledge-cutoff and current-date preamble, one header-framed block per
// turn and the assistant generation header.
func Llama3() *Template {
	return newTemplate("llama3", []string{"<|eot_id|>"}, func(_ *Template, system string, turns []Turn) []Segment {
		var b segBuf
		b.sp("<|begin_of_text|>")
		b.sp("<|start_header_id|>")
		b.ct("system")
		b.sp("<|end_header_id|>")
		b.ct("\n\n" + llama3Preamble() + system)
		b.sp("<|eot_id|>")
		for _, t := range turns {
			b.sp("<|start_header_id|>")
			b.ct(t.Role)
			b.sp("<|end_header_id|>")
			b.ct("\n\n" + t.Content)
			b.sp("<|eot_id|>")
		}
		b.sp("<|start_header_id|>")
		b.ct("assistant")
		b.sp("<|end_header_id|>")
		b.ct("\n\n")
		return b.segs
	})
}

func llama3Preamble() string {
	return "Cutting Knowledge Date: December 2023\nToday Date: " + timeNow().Format("02 Jan 2006") + "\n\n"
}

// mistralMarks are Mistral's markers. Which of them are tokens depends on
// the version ([INST] is text in v0.1 and a token from v0.3), so the
// renderer asks the vocabulary.
var mistralMarks = []string{"<s>", "</s>", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_CALLS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[INST]", "[/INST]"}

// Mistral is "<s>" once, "[INST] {content}[/INST]" per user turn and
// " {content}</s>" per assistant turn. The system prompt is folded into the
// last user turn.
func Mistral() *Template {
	return newTemplate("mistral", []string{"</s>"}, func(t *Template, system string, turns []Turn) []Segment {
		last := -1
		for i, m := range turns {
			if m.Role != "assistant" {
				last = i
			}
		}
		b := newMarkBuf(t.has, mistralMarks...)
		b.lit("<s>")
		for i, m := range turns {
			if m.Role == "assistant" {
				b.txt(" " + m.Content)
				b.lit("</s>")
				continue
			}
			content := m.Content
			if i == last && system != "" {
				content = system + "\n\n" + content
			}
			b.lit("[INST] ")
			b.txt(content)
			b.lit("[/INST]")
		}
		return b.out()
	})
}

// Ministral is Ministral 3's template: "<s>", the system prompt in its own
// [SYSTEM_PROMPT] block, "[INST]{content}[/INST]" per user turn and
// "{content}</s>" per assistant turn. Its default system message, which names
// Mistral's products, is deliberately not replicated. Tools are not wired.
func Ministral() *Template {
	return newTemplate("ministral", []string{"</s>"}, func(_ *Template, system string, turns []Turn) []Segment {
		var b segBuf
		b.sp("<s>")
		if system != "" {
			b.sp("[SYSTEM_PROMPT]")
			b.ct(system)
			b.sp("[/SYSTEM_PROMPT]")
		}
		for _, t := range turns {
			if t.Role == "assistant" {
				b.ct(t.Content)
				b.sp("</s>")
				continue
			}
			b.sp("[INST]")
			b.ct(t.Content)
			b.sp("[/INST]")
		}
		return b.segs
	})
}

// NemotronH is Nemotron-H's template: "<SPECIAL_10>System", the system prompt,
// and per user turn "\n<SPECIAL_11>User\n{content}\n<SPECIAL_11>Assistant\n"
// (the generation prompt is part of every user turn), every message stripped
// as Python's str.strip does. It has no tools or reasoning.
func NemotronH() *Template {
	return newTemplate("nemotron_h", []string{"<SPECIAL_11>"}, func(_ *Template, system string, turns []Turn) []Segment {
		var b segBuf
		b.sp("<SPECIAL_10>")
		gap := "System"
		if system != "" {
			gap += "\n" + pyStrip(system)
		}
		gap += "\n"
		for _, t := range turns {
			switch t.Role {
			case "user":
				b.ct(gap + "\n")
				b.sp("<SPECIAL_11>")
				b.ct("User\n" + pyStrip(t.Content) + "\n")
				b.sp("<SPECIAL_11>")
				gap = "Assistant\n"
			case "assistant":
				gap += pyStrip(t.Content)
			}
		}
		b.ct(gap)
		return b.segs
	})
}

// pyStrip is Python's str.strip(), which also strips the \x1c-\x1f separators.
func pyStrip(s string) string {
	return strings.TrimFunc(s, func(r rune) bool { return unicode.IsSpace(r) || r >= 0x1c && r <= 0x1f })
}
