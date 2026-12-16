package llama_test

import (
	"math"
	"os"
	"testing"

	yzma "github.com/hybridgroup/yzma/pkg/llama"
	"github.com/tingly-dev/tingly-infer/llama"
)

// TestParityYzma drives the existing yzma wrapper and this binding against the
// same library and model and compares the first decoded token. It is the
// migration gate: both paths must agree before a call site moves.
func TestParityYzma(t *testing.T) {
	libPath := os.Getenv("LLAMA_LIB")
	modelPath := firstEnv("TINGLY_QWEN", "LLAMART_MODEL")
	if libPath == "" || modelPath == "" {
		t.Skip("set LLAMA_LIB and TINGLY_QWEN (or LLAMART_MODEL) to run the parity test")
	}
	const prompt = "Hello"

	// Path A: the generated binding.
	lib, err := llama.New(llama.Options{LibraryPath: libPath})
	if err != nil {
		t.Fatal(err)
	}
	mp, err := lib.DefaultModelParams()
	if err != nil {
		t.Fatal(err)
	}
	model, err := lib.LoadModel(modelPath, mp)
	if err != nil {
		lib.Close()
		t.Fatal(err)
	}
	nVocab, err := model.VocabSize()
	if err != nil {
		t.Fatal(err)
	}
	cp, err := lib.DefaultContextParams()
	if err != nil {
		t.Fatal(err)
	}
	cp.NCtx, cp.NBatch, cp.NThreads, cp.NThreadsBatch = 2048, 512, 4, 4
	ctx, err := lib.NewContext(model, cp)
	if err != nil {
		t.Fatal(err)
	}
	oursTokens, err := model.Tokenize(prompt, true, false)
	if err != nil {
		t.Fatal(err)
	}
	oursBatch, err := lib.NewBatch(len(oursTokens))
	if err != nil {
		t.Fatal(err)
	}
	for i, tok := range oursTokens {
		if err := oursBatch.Add(tok, int32(i), 0, i == len(oursTokens)-1); err != nil {
			t.Fatal(err)
		}
	}
	if err := ctx.Decode(oursBatch); err != nil {
		t.Fatal(err)
	}
	oursLogits, err := ctx.Logits(-1)
	if err != nil {
		t.Fatal(err)
	}
	oursArgmax := argmax(oursLogits)

	// Free the first path before yzma initializes the same process-wide
	// backend. Both wrappers keep their own dlopen handle.
	oursBatch.Free()
	ctx.Free()
	model.Free()

	// Path B: yzma.
	if err := yzma.Load(libPath); err != nil {
		t.Fatalf("yzma.Load: %v", err)
	}
	if err := yzma.Init(); err != nil {
		t.Fatalf("yzma.Init: %v", err)
	}
	yzm, err := yzma.ModelLoadFromFile(modelPath, yzma.ModelDefaultParams())
	if err != nil {
		t.Fatalf("yzma.ModelLoadFromFile: %v", err)
	}
	defer yzma.ModelFree(yzm)
	ycp := yzma.ContextDefaultParams()
	ycp.NCtx, ycp.NBatch, ycp.NThreads, ycp.NThreadsBatch = 2048, 512, 4, 4
	yctx, err := yzma.InitFromModel(yzm, ycp)
	if err != nil {
		t.Fatalf("yzma.InitFromModel: %v", err)
	}
	defer yzma.Free(yctx)

	yzTokens := yzma.Tokenize(yzma.ModelGetVocab(yzm), prompt, true, false)
	if len(yzTokens) != len(oursTokens) {
		t.Fatalf("token count: llama=%v yzma=%v", oursTokens, yzTokens)
	}
	for i := range yzTokens {
		if int32(yzTokens[i]) != oursTokens[i] {
			t.Fatalf("tokens differ at %d: llama=%v yzma=%v", i, oursTokens, yzTokens)
		}
	}
	yb := yzma.BatchGetOne(yzTokens)
	if code, err := yzma.Decode(yctx, yb); err != nil || code != 0 {
		t.Fatalf("yzma.Decode: %d %v", code, err)
	}
	yzLogits, err := yzma.GetLogitsIth(yctx, -1, nVocab)
	if err != nil {
		t.Fatalf("yzma.GetLogitsIth: %v", err)
	}
	yzArgmax := argmax(yzLogits)
	if yzArgmax != oursArgmax {
		t.Fatalf("argmax differs: llama=%d yzma=%d", oursArgmax, yzArgmax)
	}
	var maxDiff float64
	for i := range oursLogits {
		if d := math.Abs(float64(oursLogits[i] - yzLogits[i])); d > maxDiff {
			maxDiff = d
		}
	}
	t.Logf("tokens=%v argmax=%d max-logit-diff=%.6g", oursTokens, oursArgmax, maxDiff)
	if err := lib.Close(); err != nil {
		t.Fatal(err)
	}
}

func argmax(v []float32) int {
	best := 0
	for i := range v {
		if v[i] > v[best] {
			best = i
		}
	}
	return best
}
