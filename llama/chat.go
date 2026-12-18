package llama

import (
	"fmt"
	"runtime"
	"strings"
	"unsafe"
)

// ChatMessage is one role/content pair for ChatApplyTemplate. llama.cpp's
// built-in renderers understand the usual system, user, assistant and tool
// roles; a role the chosen renderer does not know is ignored by it.
type ChatMessage struct {
	Role    string
	Content string
}

// maxChatTemplateBytes bounds one rendered prompt. It matches the 4 MiB
// caller-side rendering limit so a hostile or mistaken template cannot make
// the wrapper materialise a prompt the caller will reject anyway.
const maxChatTemplateBytes = 4 << 20

// builtinChatTemplates is the renderer name list llama.cpp b13368 registers in
// src/llama-chat.cpp (LLM_CHAT_TEMPLATES), sorted like the C++ std::map. It is
// static so adapter selection can classify a declared name without loading a
// library; Library.ChatBuiltinTemplates and the live surface test verify it
// against the loaded build.
var builtinChatTemplates = []string{
	"bailing",
	"bailing-think",
	"bailing2",
	"chatglm3",
	"chatglm4",
	"chatml",
	"command-r",
	"deepseek",
	"deepseek-ocr",
	"deepseek2",
	"deepseek3",
	"exaone-moe",
	"exaone3",
	"exaone4",
	"falcon3",
	"gemma",
	"gigachat",
	"glmedge",
	"gpt-oss",
	"granite",
	"granite-4.0",
	"granite-4.1",
	"grok-2",
	"hunyuan-dense",
	"hunyuan-moe",
	"hunyuan-vl",
	"kimi-k2",
	"llama2",
	"llama2-sys",
	"llama2-sys-bos",
	"llama2-sys-strip",
	"llama3",
	"llama4",
	"megrez",
	"minicpm",
	"mistral-v1",
	"mistral-v3",
	"mistral-v3-tekken",
	"mistral-v7",
	"mistral-v7-tekken",
	"monarch",
	"openchat",
	"orion",
	"pangu-embedded",
	"phi3",
	"phi4",
	"rwkv-world",
	"seed_oss",
	"smolvlm",
	"solar-open",
	"vicuna",
	"vicuna-orca",
	"yandex",
	"zephyr",
}

// BuiltinChatTemplates returns the built-in chat renderer names of the pinned
// llama.cpp release. It needs no library; the returned slice is a copy.
func BuiltinChatTemplates() []string {
	return append([]string(nil), builtinChatTemplates...)
}

// IsBuiltinChatTemplate reports whether name is one of the renderer names the
// pinned llama.cpp release registers. Comparison is exact, like llama.cpp's
// own name lookup.
func IsBuiltinChatTemplate(name string) bool {
	for _, candidate := range builtinChatTemplates {
		if candidate == name {
			return true
		}
	}
	return false
}

// ChatBuiltinTemplates returns the renderer names the loaded library reports
// through llama_chat_builtin_templates. It is the dynamic counterpart of
// BuiltinChatTemplates; the live surface test compares the two so drift
// between the pinned list and the library is caught before release.
func (l *Library) ChatBuiltinTemplates() ([]string, error) {
	if err := l.ready(); err != nil {
		return nil, err
	}
	for attempt := 0; attempt < 4; attempt++ {
		// The probe returns the total count and writes nothing.
		n := int(l.sym.llamaChatBuiltinTemplates(nil, 0))
		if n < 0 {
			return nil, fmt.Errorf("%w: library reports %d built-in chat templates", ErrBadParam, n)
		}
		if n == 0 {
			return nil, nil
		}
		if n > 4096 {
			return nil, fmt.Errorf("%w: library reports %d built-in chat templates", ErrBadParam, n)
		}
		ptrs := make([]*byte, n)
		got := int(l.sym.llamaChatBuiltinTemplates(&ptrs[0], uintptr(len(ptrs))))
		if got < 0 {
			return nil, fmt.Errorf("%w: library reports %d built-in chat templates", ErrBadParam, got)
		}
		if got > n {
			// The list grew between the probe and the fill; retry with the
			// larger size the library just reported.
			continue
		}
		if got < n {
			ptrs = ptrs[:got]
		}
		out := make([]string, len(ptrs))
		for i, p := range ptrs {
			out[i] = goCString(p)
		}
		return out, nil
	}
	return nil, fmt.Errorf("%w: built-in chat template list kept changing", ErrBadParam)
}

// ChatApplyTemplate renders messages with one llama.cpp built-in renderer.
// llama.cpp does not evaluate Jinja here: it recognises a registered renderer
// name or, failing that, infers one from the template text's markers. The
// returned prompt ends with the assistant opening when addAssistant is true.
//
// An unknown renderer name is an error, never an empty prompt, and so is an
// empty conversation. Use IsBuiltinChatTemplate to accept only names this pin
// registers.
func (l *Library) ChatApplyTemplate(template string, messages []ChatMessage, addAssistant bool) (string, error) {
	if err := l.ready(); err != nil {
		return "", err
	}
	if strings.IndexByte(template, 0) >= 0 {
		return "", fmt.Errorf("%w: NUL in chat template name", ErrBadParam)
	}
	if len(messages) == 0 {
		return "", fmt.Errorf("%w: empty chat", ErrBadParam)
	}
	native := make([]chatMessage, len(messages))
	roles := make([][]byte, len(messages))
	contents := make([][]byte, len(messages))
	for i, message := range messages {
		if strings.IndexByte(message.Role, 0) >= 0 || strings.IndexByte(message.Content, 0) >= 0 {
			return "", fmt.Errorf("%w: NUL in chat message", ErrBadParam)
		}
		roles[i] = append([]byte(message.Role), 0)
		contents[i] = append([]byte(message.Content), 0)
		native[i] = chatMessage{role: &roles[i][0], content: &contents[i][0]}
	}
	var chat *chatMessage
	if len(native) > 0 {
		chat = &native[0]
	}
	apply := func(buf *byte, size int32) int32 {
		return l.sym.llamaChatApplyTemplate(template, chat, uintptr(len(native)), addAssistant, buf, size)
	}
	// llama_chat_apply_template returns the full size even when buf is too
	// small (buf == nil and size == 0 is the probe), so one growth step after
	// the probe is enough; the loop also covers a longer second render.
	size := apply(nil, 0)
	if size < 0 {
		return "", fmt.Errorf("%w: unsupported chat template %q", ErrBadParam, template)
	}
	for {
		if size > maxChatTemplateBytes {
			return "", fmt.Errorf("%w: rendered chat prompt is %d bytes (limit %d)", ErrBadParam, size, maxChatTemplateBytes)
		}
		buf := make([]byte, int(size)+1)
		got := apply(&buf[0], int32(len(buf)))
		runtime.KeepAlive(native)
		runtime.KeepAlive(roles)
		runtime.KeepAlive(contents)
		if got < 0 {
			return "", fmt.Errorf("%w: unsupported chat template %q", ErrBadParam, template)
		}
		if got > int32(len(buf)) {
			size = got
			continue
		}
		if got > int32(size) {
			// The re-render grew; the returned size is authoritative.
			size = got
		}
		return string(buf[:got]), nil
	}
}

// ChatTemplate returns the model's chat template metadata. An empty name asks
// for the default template of the checkpoint; a non-empty name reads the
// named template entry. An absent template is "" with no error, matching
// llama_model_chat_template returning nullptr.
func (m *Model) ChatTemplate(name string) (string, error) {
	if err := m.usable(); err != nil {
		return "", err
	}
	var ptr *byte
	var keep []byte
	if name != "" {
		if strings.IndexByte(name, 0) >= 0 {
			return "", fmt.Errorf("%w: NUL in template name", ErrBadParam)
		}
		keep = append([]byte(name), 0)
		ptr = &keep[0]
	}
	got := m.lib.sym.llamaModelChatTemplate(m.h, ptr)
	runtime.KeepAlive(keep)
	return got, nil
}

// goCString copies a null-terminated C string. A nil pointer is "".
func goCString(p *byte) string {
	if p == nil {
		return ""
	}
	var n int
	for *(*byte)(unsafe.Add(unsafe.Pointer(p), n)) != 0 {
		n++
	}
	return string(unsafe.Slice(p, n))
}
