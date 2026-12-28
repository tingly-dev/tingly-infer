package llama_test

import (
	"bytes"
	"encoding/binary"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/model"
	tpl "github.com/tingly-dev/tingly-infer/internal/template"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
	"github.com/tingly-dev/tingly-infer/llama"
)

// TestBuiltinChatTemplatesSurface compares the static pinned name list with the
// one the loaded library reports through llama_chat_builtin_templates.
func TestBuiltinChatTemplatesSurface(t *testing.T) {
	lib := liveLibrary(t)
	got, err := lib.ChatBuiltinTemplates()
	if err != nil {
		t.Fatal(err)
	}
	static := llama.BuiltinChatTemplates()
	if !slices.Equal(got, static) {
		t.Fatalf("static built-in list differs from the library\nstatic: %v\nlibrary: %v", static, got)
	}
	for _, name := range got {
		if !llama.IsBuiltinChatTemplate(name) {
			t.Fatalf("IsBuiltinChatTemplate(%q) = false", name)
		}
	}
	if llama.IsBuiltinChatTemplate("chatml2") {
		t.Fatal("unregistered name reported as built-in")
	}
}

// TestChatApplyTemplateRenders renders the same conversations through every
// registered renderer, including a message long enough to force buffer growth.
// The renderer is the committed implementation, so the test pins the stable
// chatml layout literally and checks that each renderer is deterministic and
// carries the message content.
func TestChatApplyTemplateRenders(t *testing.T) {
	lib := liveLibrary(t)
	builtins, err := lib.ChatBuiltinTemplates()
	if err != nil {
		t.Fatal(err)
	}
	messages := []llama.ChatMessage{
		{Role: "system", Content: "You are concise."},
		{Role: "user", Content: "Name three primary colours."},
		{Role: "assistant", Content: "Red\nBlue\nYellow"},
		{Role: "user", Content: "And the capital of France?"},
	}
	long := slices.Clone(messages)
	// Some built-in renderers (for example command-r and llama3) trim leading
	// and trailing whitespace from message content, so end without a space to
	// check the complete repeated payload survives buffer growth.
	long[1].Content = strings.TrimRight(strings.Repeat("long message ", 4096), " ")
	for _, addAssistant := range []bool{false, true} {
		for _, name := range builtins {
			first, err := lib.ChatApplyTemplate(name, messages, addAssistant)
			if err != nil {
				t.Fatalf("%s (add_assistant=%v): %v", name, addAssistant, err)
			}
			second, err := lib.ChatApplyTemplate(name, messages, addAssistant)
			if err != nil || first != second {
				t.Fatalf("%s (add_assistant=%v) is not deterministic", name, addAssistant)
			}
			if !strings.Contains(first, "Name three primary colours.") {
				t.Fatalf("%s (add_assistant=%v) dropped the user content: %q", name, addAssistant, first)
			}
		}
	}
	for _, name := range builtins {
		got, err := lib.ChatApplyTemplate(name, long, true)
		if err != nil {
			t.Fatalf("%s long prompt: %v", name, err)
		}
		if !strings.Contains(got, long[1].Content) {
			t.Fatalf("%s long prompt lost content (%d bytes)", name, len(got))
		}
	}
	// The default chatml layout is stable enough to pin literally, so a
	// regression that changes the wrapper is still visible.
	got, err := lib.ChatApplyTemplate("chatml", messages[:2], true)
	if err != nil {
		t.Fatal(err)
	}
	want := "<|im_start|>system\nYou are concise.<|im_end|>\n<|im_start|>user\nName three primary colours.<|im_end|>\n<|im_start|>assistant\n"
	if got != want {
		t.Fatalf("chatml rendering:\n%q\nwant\n%q", got, want)
	}
}

// TestChatApplyTemplateRejectsUnknown proves an unregistered name is an error,
// not a silent empty or fallback prompt.
func TestChatApplyTemplateRejectsUnknown(t *testing.T) {
	lib := liveLibrary(t)
	if _, err := lib.ChatApplyTemplate("chatml2", []llama.ChatMessage{{Role: "user", Content: "hi"}}, true); err == nil || !strings.Contains(err.Error(), `unsupported chat template "chatml2"`) {
		t.Fatalf("unknown renderer error = %v", err)
	}
}

// TestModelChatTemplateSurface reads the default and a named template from a
// real checkpoint. The empty name passes NULL to llama_model_chat_template,
// which is the documented "default template" request.
func TestModelChatTemplateSurface(t *testing.T) {
	lib := liveLibrary(t)
	m := liveModel(t, lib, "TINGLY_QWEN")
	got, err := m.ChatTemplate("")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(got, "messages") {
		t.Fatalf("default chat template = %q", got)
	}
	if named, err := m.ChatTemplate("default"); err != nil || named != "" {
		t.Fatalf("named template absent from this checkpoint = %q, %v", named, err)
	}
}

// TestSyntheticDeclaredTemplate renders a checkpoint that declares the chatml
// built-in name instead of a Jinja program. The local pinned checkpoints all
// embed Jinja, so this fixture is the adapter-selection and rendering case.
func TestSyntheticDeclaredTemplate(t *testing.T) {
	lib := liveLibrary(t)
	path := filepath.Join(t.TempDir(), "declared.gguf")
	if err := os.WriteFile(path, chatFixture(t, "chatml"), 0o600); err != nil {
		t.Fatal(err)
	}
	spec, err := model.Resolve(path, false)
	if err != nil {
		t.Fatal(err)
	}
	if spec.Renderer != "llama" || spec.Program == nil || spec.Program.Builtin != "chatml" {
		t.Fatalf("adapter selection: renderer=%q template=%q program=%+v", spec.Renderer, spec.Template, spec.Program)
	}
	messages := []tpl.Message{
		{Role: "system", Content: "You are concise."},
		{Role: "user", Content: "Name three primary colours."},
	}
	native := func(input []tpl.Message) (string, error) {
		converted := make([]llama.ChatMessage, len(input))
		for i, m := range input {
			converted[i] = llama.ChatMessage{Role: m.Role, Content: m.Content}
		}
		return lib.ChatApplyTemplate(spec.Program.Builtin, converted, true)
	}
	segments, err := spec.Program.Segments(messages, native)
	if err != nil {
		t.Fatal(err)
	}
	var ours strings.Builder
	for _, segment := range segments {
		ours.WriteString(segment.Text)
	}
	chatMessages := make([]llama.ChatMessage, len(messages))
	for i, m := range messages {
		chatMessages[i] = llama.ChatMessage{Role: m.Role, Content: m.Content}
	}
	want, err := lib.ChatApplyTemplate("chatml", chatMessages, true)
	if err != nil {
		t.Fatal(err)
	}
	if ours.String() != want {
		t.Fatalf("synthetic checkpoint rendering differs\nours: %q\nwant: %q", ours.String(), want)
	}
}

// TestNativeSegmentsReconstruct runs the adapter's placeholder split against
// renderers that transform content by role. mistral-v3 trims assistant
// content only and gemma moves a system prompt into the first user turn, so a
// single all-or-nothing trim would reject them. The rebuilt prompt must equal
// the direct render exactly.
func TestNativeSegmentsReconstruct(t *testing.T) {
	lib := liveLibrary(t)
	messages := []tpl.Message{
		{Role: "system", Content: "You are concise.\n"},
		{Role: "user", Content: "Name three colours.\n"},
		{Role: "assistant", Content: "Red, blue, yellow.\n"},
		{Role: "user", Content: "Thanks!\t\n"},
	}
	for _, name := range []string{"chatml", "mistral-v3", "gemma", "llama2", "llama3"} {
		_, program, err := tpl.Select(tpl.Source{Kind: "gguf", Text: name}, nil, false)
		if err != nil {
			t.Fatalf("%s: select: %v", name, err)
		}
		render := func(input []tpl.Message) (string, error) {
			converted := make([]llama.ChatMessage, len(input))
			for i, m := range input {
				converted[i] = llama.ChatMessage{Role: m.Role, Content: m.Content}
			}
			return lib.ChatApplyTemplate(name, converted, true)
		}
		segments, err := program.Segments(messages, render)
		if err != nil {
			t.Fatalf("%s: segments: %v", name, err)
		}
		var rebuilt strings.Builder
		for _, segment := range segments {
			rebuilt.WriteString(segment.Text)
		}
		want, err := render(messages)
		if err != nil {
			t.Fatal(err)
		}
		if rebuilt.String() != want {
			t.Fatalf("%s: rebuilt %q, want %q", name, rebuilt.String(), want)
		}
	}
}

func liveLibraryPath(t *testing.T) string {
	t.Helper()
	path := testassets.Getenv("LLAMA_LIB")
	if path == "" {
		path = testassets.Getenv("YZMA_LIB")
	}
	if path == "" {
		testassets.Skip(t, "set LLAMA_LIB or YZMA_LIB to run")
	}
	return path
}

// chatFixture writes the smallest inspectable GGUF whose tokenizer.chat_template
// declares a renderer name instead of Jinja. It is never loaded as weights.
func chatFixture(t testing.TB, template string) []byte {
	t.Helper()
	var b bytes.Buffer
	write := func(v any) {
		if err := binary.Write(&b, binary.LittleEndian, v); err != nil {
			t.Fatal(err)
		}
	}
	str := func(s string) { write(uint64(len(s))); b.WriteString(s) }
	b.WriteString("GGUF")
	write(uint32(3))
	write(uint64(2))
	write(uint64(9))
	for _, kv := range [][2]string{
		{"general.name", "Chat Template Fixture"},
		{"general.architecture", "llama"},
		{"tokenizer.ggml.model", "gpt2"},
		{"tokenizer.ggml.pre", "smollm"},
		{"tokenizer.chat_template", template},
	} {
		str(kv[0])
		write(uint32(8))
		str(kv[1])
	}
	for _, kv := range []struct {
		key string
		n   uint32
	}{{"llama.context_length", 1024}, {"general.file_type", 15}, {"split.count", 1}} {
		str(kv.key)
		write(uint32(4))
		write(kv.n)
	}
	str("tokenizer.ggml.tokens")
	write(uint32(9))
	write(uint32(8))
	write(uint64(3))
	str("<|im_start|>")
	str("<|im_end|>")
	str("x")
	str("token_embd.weight")
	write(uint32(2))
	write(uint64(2))
	write(uint64(3))
	write(uint32(0))
	write(uint64(0))
	str("blk.0.attn_norm.weight")
	write(uint32(1))
	write(uint64(2))
	write(uint32(0))
	write(uint64(32))
	return append(b.Bytes(), make([]byte, 96)...)
}
