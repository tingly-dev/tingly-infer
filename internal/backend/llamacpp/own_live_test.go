package llamacpp

import (
	"math"
	"os"
	"runtime"
	"strings"
	"testing"

	yzma "github.com/hybridgroup/yzma/pkg/llama"
	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/model"
	tpl "github.com/tingly-dev/tingly-infer/internal/template"
	llamabind "github.com/tingly-dev/tingly-infer/llama"
)

// TestOwnBindingABLive compares the self-owned binding with yzma on one
// Qwen2.5-0.5B checkpoint: tokenization, prefill logits, then 32 greedy
// tokens decoded step by step from each binding's own context. Both bindings
// load into this process through the production initializers, so the test
// also proves they can coexist and that the library is initialized once.
//
// It loads the own binding first on purpose: the parity harness opens yzma
// first, so this covers the other order. Run it alone to guarantee that
// ordering (-run TestOwnBindingABLive).
func TestOwnBindingABLive(t *testing.T) {
	path, lib := os.Getenv("TINGLY_QWEN"), os.Getenv("YZMA_LIB")
	if path == "" || lib == "" {
		t.Skip("set TINGLY_QWEN and YZMA_LIB")
	}
	ownLib, err := initOwnLlama(lib)
	if err != nil {
		t.Fatalf("own library: %v", err)
	}
	if err := initLlama(lib); err != nil {
		t.Fatalf("yzma library: %v", err)
	}

	params, err := ownLib.DefaultModelParams()
	if err != nil {
		t.Fatal(err)
	}
	ownModel, err := ownLib.LoadModel(path, params)
	if err != nil {
		t.Fatalf("own model: %v", err)
	}
	defer ownModel.Free()

	yparams := yzma.ModelDefaultParams()
	yparams.SetCPUOnly()
	yzmaModel, err := yzma.ModelLoadFromFile(path, yparams)
	if err != nil {
		t.Fatalf("yzma model: %v", err)
	}
	defer yzma.ModelFree(yzmaModel)

	vocab, err := ownModel.VocabSize()
	if err != nil {
		t.Fatal(err)
	}
	threads := int32(min(runtime.GOMAXPROCS(0), 8))
	ownCP, err := ownLib.DefaultContextParams()
	if err != nil {
		t.Fatal(err)
	}
	ownCP.NCtx, ownCP.NBatch, ownCP.NUbatch = 512, 256, 256
	ownCP.NSeqMax, ownCP.NThreads, ownCP.NThreadsBatch = 1, threads, threads
	ownCP.OffloadKQV, ownCP.OpOffload = false, false
	ownCtx, err := ownLib.NewContext(ownModel, ownCP)
	if err != nil {
		t.Fatalf("own context: %v", err)
	}
	defer ownCtx.Free()

	yCP := yzma.ContextDefaultParams()
	yCP.NCtx, yCP.NBatch, yCP.NUbatch = 512, 256, 256
	yCP.NSeqMax, yCP.NThreads, yCP.NThreadsBatch = 1, threads, threads
	yCP.Offload_kqv, yCP.OpOffload = 0, 0
	yCtx, err := yzma.InitFromModel(yzmaModel, yCP)
	if err != nil {
		t.Fatalf("yzma context: %v", err)
	}
	defer yzma.Free(yCtx)

	prompt := "<|im_start|>user\nName the capital of France.<|im_end|>\n<|im_start|>assistant\n"
	ownTokens, err := ownModel.Tokenize(prompt, true, true)
	if err != nil {
		t.Fatal(err)
	}
	yzmaTokens := yzma.Tokenize(yzma.ModelGetVocab(yzmaModel), prompt, true, true)
	if len(ownTokens) != len(yzmaTokens) {
		t.Fatalf("token count %d != yzma %d", len(ownTokens), len(yzmaTokens))
	}
	for i := range ownTokens {
		if ownTokens[i] != int32(yzmaTokens[i]) {
			t.Fatalf("token %d: own %d != yzma %d", i, ownTokens[i], yzmaTokens[i])
		}
	}
	t.Logf("prompt tokens: %d", len(ownTokens))

	pos := 0
	for start := 0; start < len(ownTokens); start += 256 {
		chunk := ownTokens[start:min(start+256, len(ownTokens))]
		ownLogits := ownPrefill(t, ownLib, ownCtx, chunk, pos)
		yLogits := yzmaPrefill(t, yCtx, chunk, pos, vocab)
		pos += len(chunk)
		if start+len(chunk) == len(ownTokens) {
			compareLogits(t, "prefill", ownLogits, yLogits)
		}
	}

	ownGen := make([]int32, 0, 32)
	yGen := make([]int32, 0, 32)
	ownLogits := ownCtxMustLogits(t, ownCtx)
	yLogits := yzmaMustLogits(t, yCtx, vocab)
	compareLogits(t, "step 0", ownLogits, yLogits)
	for step := 0; step < 32; step++ {
		ownTok := argmax(ownLogits)
		yTok := argmax(yLogits)
		if ownTok != yTok {
			t.Fatalf("step %d: own token %d != yzma %d", step, ownTok, yTok)
		}
		ownGen = append(ownGen, int32(ownTok))
		yGen = append(yGen, int32(yTok))

		ownLogits = ownDecodeOne(t, ownLib, ownCtx, int32(ownTok), pos)
		yzmaLogits := yzmaDecodeOne(t, yCtx, yzma.Token(yTok), vocab)
		pos++
		compareLogits(t, "step", ownLogits, yzmaLogits)
		yLogits = yzmaLogits
	}
	for i := range ownGen {
		if ownGen[i] != yGen[i] {
			t.Fatalf("greedy token %d: own %d != yzma %d", i, ownGen[i], yGen[i])
		}
	}
	t.Logf("32 greedy tokens identical: %v", ownGen)
}

func ownPrefill(t *testing.T, lib *llamabind.Library, ctx *llamabind.Context, ids []int32, pos int) []float32 {
	t.Helper()
	batch, err := lib.NewBatch(len(ids))
	if err != nil {
		t.Fatal(err)
	}
	defer batch.Free()
	for i, id := range ids {
		if err := batch.Add(id, int32(pos+i), 0, i == len(ids)-1); err != nil {
			t.Fatal(err)
		}
	}
	if err := ctx.Decode(batch); err != nil {
		t.Fatalf("own prefill: %v", err)
	}
	return ownCtxMustLogits(t, ctx)
}

func yzmaPrefill(t *testing.T, ctx yzma.Context, ids []int32, pos, vocab int) []float32 {
	t.Helper()
	batch := yzma.BatchInit(int32(len(ids)), 0, 1)
	defer yzma.BatchFree(batch)
	for i, id := range ids {
		if err := batch.Add(yzma.Token(id), yzma.Pos(pos+i), []yzma.SeqId{0}, i == len(ids)-1); err != nil {
			t.Fatal(err)
		}
	}
	if code, err := yzma.Decode(ctx, batch); err != nil || code != 0 {
		t.Fatalf("yzma prefill %d (%v)", code, err)
	}
	return yzmaMustLogits(t, ctx, vocab)
}

func ownDecodeOne(t *testing.T, lib *llamabind.Library, ctx *llamabind.Context, token int32, pos int) []float32 {
	t.Helper()
	batch, err := lib.NewBatch(1)
	if err != nil {
		t.Fatal(err)
	}
	defer batch.Free()
	if err := batch.Add(token, int32(pos), 0, true); err != nil {
		t.Fatal(err)
	}
	if err := ctx.Decode(batch); err != nil {
		t.Fatalf("own decode: %v", err)
	}
	return ownCtxMustLogits(t, ctx)
}

func yzmaDecodeOne(t *testing.T, ctx yzma.Context, token yzma.Token, vocab int) []float32 {
	t.Helper()
	batch := yzma.BatchGetOne([]yzma.Token{token})
	if code, err := yzma.Decode(ctx, batch); err != nil || code != 0 {
		t.Fatalf("yzma decode %d (%v)", code, err)
	}
	return yzmaMustLogits(t, ctx, vocab)
}

func ownCtxMustLogits(t *testing.T, ctx *llamabind.Context) []float32 {
	t.Helper()
	logits, err := ctx.Logits(-1)
	if err != nil || len(logits) == 0 {
		t.Fatalf("own logits: %v", err)
	}
	return logits
}

func yzmaMustLogits(t *testing.T, ctx yzma.Context, vocab int) []float32 {
	t.Helper()
	logits, err := yzma.GetLogitsIth(ctx, -1, vocab)
	if err != nil || len(logits) == 0 {
		t.Fatalf("yzma logits: %v", err)
	}
	return logits
}

func compareLogits(t *testing.T, label string, own, yzmaLogits []float32) {
	t.Helper()
	if len(own) != len(yzmaLogits) {
		t.Fatalf("%s: logits width %d != %d", label, len(own), len(yzmaLogits))
	}
	var maxAbs float64
	var at int
	for i := range own {
		d := math.Abs(float64(own[i]) - float64(yzmaLogits[i]))
		if d > maxAbs {
			maxAbs, at = d, i
		}
	}
	if maxAbs != 0 {
		t.Fatalf("%s: logits differ: max abs %.9g at %d", label, maxAbs, at)
	}
}

func argmax(logits []float32) int {
	best := 0
	for i := 1; i < len(logits); i++ {
		if logits[i] > logits[best] {
			best = i
		}
	}
	return best
}

// TestOwnDeviceEnumerationLive checks the public device surface through the
// production initializer. A CPU-only build must expose the CPU device, and a
// GPU offload request must fail with the clear "CPU only" message instead of
// letting llama.cpp fall back silently.
func TestOwnDeviceEnumerationLive(t *testing.T) {
	libPath := os.Getenv("YZMA_LIB")
	if libPath == "" {
		t.Skip("set YZMA_LIB to run")
	}
	lib, err := initOwnLlama(libPath)
	if err != nil {
		t.Fatal(err)
	}
	devices, err := lib.Devices()
	if err != nil {
		t.Fatal(err)
	}
	if len(devices) == 0 {
		t.Fatal("no devices enumerated")
	}
	var cpu, gpus int
	for _, d := range devices {
		t.Logf("device %d: %s (%s, %s) free=%d total=%d", d.Index, d.Name, d.Backend, d.Type, d.FreeBytes, d.TotalBytes)
		if d.Type == llamabind.DeviceTypeCPU {
			cpu++
			if d.TotalBytes == 0 {
				t.Errorf("CPU device reports total=0")
			}
		}
		if (d.Type == llamabind.DeviceTypeGPU || d.Type == llamabind.DeviceTypeIGPU) && d.Backend != "RPC" {
			gpus++
		}
	}
	if cpu == 0 {
		t.Fatalf("no CPU device in %+v", devices)
	}
	if gpus != 0 {
		t.Skip("GPU present; the CPU-only rejection path does not apply")
	}
	if _, err := ownOffloadDevices(lib, ""); err == nil || !strings.Contains(err.Error(), "CPU only") {
		t.Fatalf("automatic GPU device: %v", err)
	}
	// The production loader must reject before touching the model file.
	_, err = loadOwn("/nonexistent.gguf", model.Spec{}, backend.Config{Library: libPath, GPULayers: -1, Context: 64})
	if err == nil || !strings.Contains(err.Error(), "CPU only") {
		t.Fatalf("loadOwn GPU offload: %v", err)
	}
}

// TestOwnBindingBuiltinTemplateLive drives the production own adapter with a
// checkpoint whose adapter selected a llama.cpp built-in renderer. The pinned
// Qwen checkpoint embeds Jinja, so the explicit override makes the resolved
// Spec take the same path a GGUF declaring "chatml" would.
func TestOwnBindingBuiltinTemplateLive(t *testing.T) {
	path, lib := os.Getenv("TINGLY_QWEN"), os.Getenv("YZMA_LIB")
	if path == "" || lib == "" {
		t.Skip("set TINGLY_QWEN and YZMA_LIB")
	}
	spec, err := model.ResolveWith(path, false, nil, tpl.Options{LlamaBuiltin: "chatml"})
	if err != nil {
		t.Fatal(err)
	}
	if spec.Program == nil || spec.Program.Renderer != "llama" || spec.Program.Builtin != "chatml" {
		t.Fatalf("adapter selection: renderer=%q program=%+v", spec.Renderer, spec.Program)
	}
	engine, err := loadOwn(path, spec, backend.Config{Library: lib, Context: 512, LlamaBinding: BindingOwn})
	if err != nil {
		t.Fatal(err)
	}
	defer engine.Close()
	if engine.Chat.NativeRender == nil {
		t.Fatal("own engine has no native renderer for a declared built-in template")
	}
	rendered, err := engine.Chat.NativeRender([]tpl.Message{{Role: "user", Content: "Hi"}})
	if err != nil {
		t.Fatal(err)
	}
	if want := "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"; rendered != want {
		t.Fatalf("rendered %q, want %q", rendered, want)
	}
	result, err := engine.Chat.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "The capital of France is"}}, contracts.ChatOptions{MaxTokens: 1}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if result.CompletionTokens != 1 || result.Text == "" {
		t.Fatalf("generation through the built-in renderer: %+v", result)
	}
}
