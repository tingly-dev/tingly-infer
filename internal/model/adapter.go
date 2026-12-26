package model

import (
	"fmt"
	"slices"
	"strings"

	tpl "github.com/tingly-dev/tingly-infer/internal/template"
	"github.com/tingly-dev/tingly-infer/tokenizer"
	"github.com/townsendmerino/goinfer/chat"
)

// Component roles name the files a model descriptor declares. The projector
// is a component of its own, not part of the weights. An audio-only projector
// keeps a distinct role so a descriptor names which encoder it carries.
const (
	RoleWeights        = "weights"
	RoleProjector      = "projector"
	RoleAudioProjector = "audio-projector"
)

// Component is one hashed file of a model descriptor. Identity covers every
// declared component, so the same weights with another projector are not the
// same model.
type Component struct {
	Role   string `json:"role"`
	SHA256 string `json:"sha256"`
	Size   int64  `json:"size"`
}

// Info is a path-free snapshot. Capabilities are upper bounds before backend
// configuration and request policy. Pinned means a built-in digest matched.
type Info struct {
	TemplateSource  string `json:"template_source"`
	Renderer        string `json:"renderer"`
	TemplateSHA     string `json:"template_sha256"`
	ID              string `json:"id"`
	SHA256          string `json:"sha256"`
	Pinned          bool   `json:"pinned"`
	Name            string `json:"name"`
	Architecture    string `json:"architecture"`
	FileType        uint64 `json:"file_type"`
	Quantization    string `json:"quantization"`
	Context         int    `json:"context"`
	Tokenizer       string `json:"tokenizer"`
	PreTokenizer    string `json:"pre_tokenizer"`
	Template        string `json:"template"`
	Adapter         string `json:"adapter"`
	NativeTokenizer bool   `json:"native_tokenizer"`
	MaxContext      int    `json:"max_context"`
	LlamaOnly       bool   `json:"llama_only"`
	Tools           bool   `json:"tools"`
	Thinking        bool   `json:"thinking"`
	Sequences       bool   `json:"sequences"`
	// Vision and Audio report that the deployment's projector declares that
	// encoder. The backend's Capabilities confirm mtmd actually initialized it.
	Vision bool `json:"vision"`
	Audio  bool `json:"audio,omitempty"`
	// Identity hashes every declared component: the weights and, when
	// supplied, the projector. A renamed projector keeps identity; changed
	// projector content does not. The public ID still comes from the weights.
	Identity string `json:"identity"`
	// Projector is the declared mmproj component. Its zero value means the
	// deployment did not supply one; Role is RoleProjector, or
	// RoleAudioProjector for an audio-only projector, when set.
	Projector             Component `json:"projector,omitzero"`
	ProjectorArchitecture string    `json:"projector_architecture,omitempty"`
	// Embedding reports a model whose GGUF declares a pooling type. Pooling is
	// mean, cls or last. EmbeddingDim is the expected pooled vector length.
	Embedding bool `json:"embedding,omitempty"`
	// EmbeddingOnly marks a model without decoder tensors or a chat template,
	// so it is usable through Embed only.
	EmbeddingOnly bool   `json:"embedding_only,omitempty"`
	Pooling       string `json:"pooling,omitempty"`
	EmbeddingDim  int    `json:"embedding_dim,omitempty"`
	// Hadamard is prism.hadamard.version, zero when the weights are not
	// Hadamard-folded. llama.cpp cannot split folded weights by tensor.
	Hadamard uint64 `json:"hadamard,omitempty"`
	// Experts is the GGUF <arch>.expert_count of a mixture-of-experts
	// checkpoint, zero for a dense one. Placement may keep the routed
	// experts in host memory (ExpertBytes sizes them).
	Experts uint64 `json:"experts,omitempty"`
	// ExpertsUsed is <arch>.expert_used_count: experts routed per token.
	ExpertsUsed uint64 `json:"experts_used,omitempty"`
}

// Spec belongs to a single loaded checkpoint. Never share a mutable tokenizer
// through a global model registry.
type Spec struct {
	Program *tpl.Program
	Info
	Tokens *tokenizer.Tokenizer
	Format *chat.Template
	KV     KVGeometry
	// Weights is the GGUF tensor table summarised for device planning; nil
	// when the header could not be sized, which falls back to file size.
	Weights        *Weights
	NativeExperts  bool
	SingleSequence bool
	// MLX is set for an MLX safetensors directory resolved by ResolveMLX.
	MLX *MLX
	// qwen3OffSuffix is the Qwen3 template's thinking-off generation-prompt
	// suffix, captured when the same template's thinking-on prompt adds none.
	// It lets thinking-off history use the plain thinking-on history rule and
	// still end the generation prompt like the checkpoint's own template.
	qwen3OffSuffix []tokenizer.Segment
}

func (m Spec) CheckBackend(backend string) error {
	if backend != "llama" && m.LlamaOnly {
		return fmt.Errorf("%s needs the llama backend and a trusted library", m.ID)
	}
	return nil
}

func isQwen(arch, pre string) bool {
	return (arch == "qwen2" || arch == "qwen3" || arch == "qwen35") && (pre == "qwen2" || pre == "qwen35")
}

// selectAdapter uses tokenizer and template evidence, never the display name.
// New architectures start with text chat only.
func selectAdapter(m *Spec) error {
	arch, pre, t := m.Architecture, m.PreTokenizer, m.Template
	m.Adapter = "generic"
	m.MaxContext = m.Context
	m.LlamaOnly = true
	m.NativeTokenizer = true
	if m.EmbeddingOnly {
		// No decoder graph and no chat template: only llama.cpp's embedding
		// context can run this checkpoint.
		m.Adapter = "embedding"
		return nil
	}
	if arch == "inkling2_loop" {
		m.SingleSequence = true
		m.MaxContext = min(512, m.Context)
	}
	if m.Program != nil {
		if isQwen(arch, pre) && m.Renderer != "llama" && m.Tokens != nil && m.Tokens.PreTokenizerDecline() == "" {
			m.LlamaOnly = checkpoints[m.SHA256].LlamaOnly
			m.NativeTokenizer = false
		}
		// Sequence removal is a decoder property, independent of prompt rendering.
		switch arch {
		case "llama", "qwen2", "qwen3", "hunyuan-dense":
			m.Sequences = true
		}
		return nil
	}
	switch {
	case arch == "inkling2_loop":
		if t != "inkling2" || pre != "inkling2" {
			return fmt.Errorf("incompatible Inkling template or tokenizer")
		}
		m.Adapter = "inkling2"
		m.NativeExperts = true
		m.LlamaOnly = false
		m.NativeTokenizer = false
		m.Tools = m.Format.SupportsTools()
	case arch == "llama" && pre == "smollm" && t == "chatml":
		m.Adapter = "smollm2"
		m.Sequences = true
	case isQwen(arch, pre) && t == "chatml":
		m.Adapter = arch
		m.Sequences = arch != "qwen35"
		m.Thinking = arch != "qwen2" && m.Format.Reasoning() != nil
		m.Tools = m.Format.SupportsTools()
		m.LlamaOnly = checkpoints[m.SHA256].LlamaOnly
		m.NativeTokenizer = false
		if (m.ID == Qwen3ID || m.ID == Qwen35ID) && !m.Thinking {
			return fmt.Errorf("Qwen3 template lacks thinking support")
		}
	case arch == "llama" && t == "llama3":
		m.Adapter = "llama3"
		m.Sequences = true
	}
	if m.Tokens != nil && m.Tokens.PreTokenizerDecline() != "" {
		m.NativeTokenizer = true
		m.LlamaOnly = true
	}
	if m.Adapter == "generic" && (t == "inkling2" || strings.HasPrefix(arch, "inkling")) {
		return fmt.Errorf("unsupported Inkling architecture or template")
	}
	m.captureQwen3OffSuffix()
	return nil
}

// captureQwen3OffSuffix records the thinking-off generation-prompt segments
// when the template's thinking-on prompt appends none. The standard Qwen3
// template qualifies; a variant that opens <think> when thinking is on does
// not, and keeps the structured per-turn history rule.
func (m *Spec) captureQwen3OffSuffix() {
	// PreTokenizer qwen35 marks a Qwen3.5 checkpoint whose GGUF reports the
	// qwen3 architecture; its template keeps the scaffold in both modes.
	if m.Adapter != "qwen3" || m.PreTokenizer != "qwen2" || m.Format == nil {
		return
	}
	on := chatSegments(m.Format.WithThinking(chat.ThinkOn).RenderSegments("", nil))
	off := chatSegments(m.Format.WithThinking(chat.ThinkOff).RenderSegments("", nil))
	if len(off) <= len(on) || segmentText(off[:len(on)]) != segmentText(on) {
		return
	}
	m.qwen3OffSuffix = slices.Clone(off[len(on):])
}

// Prompt derives a per-request template. Only names validated by the tool
// planner may be used as control tokens in the assistant prefill.
func (m Spec) Prompt(thinking, tools, required bool, allowed map[string]bool) (*chat.Template, string, error) {
	template := m.Format
	if thinking && !m.Thinking {
		return nil, "", fmt.Errorf("thinking unavailable for this template")
	}
	if m.Thinking {
		mode := chat.ThinkOff
		if thinking {
			mode = chat.ThinkOn
		}
		template = template.WithThinking(mode)
	}
	var answerStart string
	if m.Adapter == "inkling2" {
		// With effort zero the model can still open a thinking message.
		// Prefill the text-channel header and initialize the matching parser.
		template = template.WithThinking(chat.ThinkOff)
		if required {
			// Inkling uses a channel, not ChatML wrappers. Only validated
			// function identifiers may appear in the trusted channel header.
			name := ""
			if len(allowed) == 1 {
				for n := range allowed {
					name = n
				}
			}
			answerStart = "<|message_model|>" + name + "<|content_invoke_tool_json|>"
		} else if !tools {
			answerStart = "<|message_model|><|content_text|>"
		}
	}
	if required {
		// Forced calls need the JSON grammar. Auto follows native XML
		// when the checkpoint declares that template.
		template = template.WithToolFormat(chat.ToolFormatHermes)
	} else if tools && template.DeclaresNativeTools() {
		template = template.WithToolFormat(chat.ToolFormatTemplate)
	}
	if tools && !template.SupportsTools() {
		return nil, "", fmt.Errorf("unsupported tool template")
	}
	return template, answerStart, nil
}

// RenderPrompt renders system and turns with the adapter's history rule. Most
// templates render themselves; Qwen3 with thinking off does not, because
// GoInfer's structured template writes an empty <think> block on every
// assistant history turn to keep the KV prefix stable across turns
// (goinfer/chat/history.go, HistQwen3). Qwen3's own HF template renders history
// turns plain and writes the closed block only on the generation prompt. Render
// that history with the template's thinking-on rule, which keeps a turn's
// reasoning and the conditional newline before a replayed tool call, then
// append the template's own thinking-off suffix captured at load time.
func (m Spec) RenderPrompt(t *chat.Template, system string, turns []chat.Turn, tools []chat.Tool) []tokenizer.Segment {
	segments := m.renderPrompt(t, system, turns, tools)
	// Both ChatML families share toolwire.RenderChatML's non-history branch.
	if t != nil && (t.Name() == "chatml" || t.Name() == "mellum2") {
		segments = dropEmptyToolCallNewline(segments)
	}
	return segments
}

func (m Spec) renderPrompt(t *chat.Template, system string, turns []chat.Turn, tools []chat.Tool) []tokenizer.Segment {
	if t == nil {
		return nil
	}
	// A trailing assistant message is the HF loop.last prefill case, which
	// writes the scaffold inside that turn; our request validation does not
	// accept one, and the structured template already matches it.
	if len(m.qwen3OffSuffix) == 0 || t.ThinkMode() != chat.ThinkOff || trailingAssistant(turns) {
		return chatSegments(t.RenderToolsSegments(system, turns, tools))
	}
	segments := chatSegments(t.WithThinking(chat.ThinkOn).RenderToolsSegments(system, turns, tools))
	return append(segments, m.qwen3OffSuffix...)
}

// chatSegments converts goinfer's template segments into this module's
// tokenizer segments so the rest of the pipeline does not depend on the
// upstream segment type.
func chatSegments(in []chat.Segment) []tokenizer.Segment {
	if in == nil {
		return nil
	}
	out := make([]tokenizer.Segment, len(in))
	for i, s := range in {
		out[i] = tokenizer.Segment{Text: s.Text, Special: s.Special}
	}
	return out
}

// dropEmptyToolCallNewline removes one newline the ChatML tool renderer writes
// twice. In goinfer v0.27 toolwire.RenderChatML, the non-history branch emits
// "<|im_start|>assistant\n" and then "\n<tool_call>", so an assistant turn with
// no content gains a blank line. The HF templates (Qwen2.5, Qwen3) and
// llama.cpp write the role newline only when the turn has content, and the
// Qwen3 history branch already does. The shape is unambiguous: the role text is
// template-controlled, so only an empty-content tool call produces it.
func dropEmptyToolCallNewline(segments []tokenizer.Segment) []tokenizer.Segment {
	for i := 1; i+1 < len(segments); i++ {
		if segments[i-1].Special && segments[i-1].Text == "<|im_start|>" &&
			!segments[i].Special && segments[i].Text == "assistant\n\n" &&
			segments[i+1].Special && segments[i+1].Text == "<tool_call>" {
			segments[i].Text = "assistant\n"
		}
	}
	return segments
}

func trailingAssistant(turns []chat.Turn) bool {
	return len(turns) > 0 && turns[len(turns)-1].Role == "assistant"
}

func segmentText(segments []tokenizer.Segment) string {
	var b strings.Builder
	for _, segment := range segments {
		b.WriteString(segment.Text)
	}
	return b.String()
}

// ToolCallWrapper matches the grammar to the header emitted by Prompt.
func (m Spec) ToolCallWrapper(t *chat.Template) (prefix, suffix, key string, array, ok bool) {
	if m.Adapter == "inkling2" {
		// The invocation channel header was already included in the prompt.
		return "", "", "args", false, true
	}
	return t.ToolCallWrapper()
}

// ToolCallTrigger returns the literal that opens an enveloped tool call: the
// template prefix without its separating whitespace. A lazy grammar keys on
// it, so the model's own plain answers are not constrained. A template whose
// call has no marker (llama3's bare object) has nothing to trigger on.
func (m Spec) ToolCallTrigger(t *chat.Template) string {
	prefix, _, _, _, ok := m.ToolCallWrapper(t)
	if !ok {
		return ""
	}
	return strings.TrimRight(prefix, " \t\r\n")
}
