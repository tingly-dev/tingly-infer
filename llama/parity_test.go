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
	// Cleanups run LIFO: every handle is freed before llama_backend_free, even
	// when an assertion fails.
	t.Cleanup(func() {
		if err := lib.Close(); err != nil {
			t.Errorf("close library: %v", err)
		}
	})
	mp, err := lib.DefaultModelParams()
	if err != nil {
		t.Fatal(err)
	}
	model, err := lib.LoadModel(modelPath, mp)
	if err != nil {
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
	t.Cleanup(func() {
		ctx.Free()
		model.Free()
	})
	oursTokens, err := model.Tokenize(prompt, true, false)
	if err != nil {
		t.Fatal(err)
	}
	oursBatch, err := lib.NewBatch(len(oursTokens))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { oursBatch.Free() })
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
	// Record EOG classification while the binding's model is alive; the yzma
	// side is compared after the first path is freed.
	oursEOG := make([]bool, nVocab)
	eogCount := 0
	for i := range oursEOG {
		eog, err := model.IsEOG(int32(i))
		if err != nil {
			t.Fatalf("IsEOG(%d): %v", i, err)
		}
		oursEOG[i] = eog
		if eog {
			eogCount++
		}
	}
	if eogCount == 0 {
		t.Fatal("binding reports no end-of-generation tokens")
	}
	for _, id := range []int32{-1, int32(nVocab)} {
		if eog, err := model.IsEOG(id); err != nil || eog {
			t.Fatalf("IsEOG(%d) = %v, %v; want false, nil", id, eog, err)
		}
	}
	// Apply a grammar sampler to the first-step row so the masking path is
	// compared too, not just raw logits.
	const grammar = `root ::= "yes" | "no"`
	g, err := model.NewGrammarSampler(grammar, "root")
	if err != nil {
		t.Fatalf("NewGrammarSampler: %v", err)
	}
	oursData := make([]llama.TokenData, nVocab)
	for i, v := range oursLogits {
		oursData[i] = llama.TokenData{ID: int32(i), Logit: v}
	}
	if err := g.Apply(oursData); err != nil {
		t.Fatalf("Apply: %v", err)
	}
	g.Free()
	oursMasked := make([]float32, nVocab)
	allowed := 0
	for i := range oursData {
		oursMasked[i] = oursData[i].Logit
		if !math.IsInf(float64(oursMasked[i]), -1) {
			allowed++
		}
	}
	if allowed == 0 {
		t.Fatal("grammar masked every token")
	}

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
	ycp := yzma.ContextDefaultParams()
	ycp.NCtx, ycp.NBatch, ycp.NThreads, ycp.NThreadsBatch = 2048, 512, 4, 4
	yctx, err := yzma.InitFromModel(yzm, ycp)
	if err != nil {
		yzma.ModelFree(yzm)
		t.Fatalf("yzma.InitFromModel: %v", err)
	}
	t.Cleanup(func() {
		yzma.Free(yctx)
		yzma.ModelFree(yzm)
	})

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
	yzVocab := yzma.ModelGetVocab(yzm)
	for i, got := range oursEOG {
		if want := yzma.VocabIsEOG(yzVocab, yzma.Token(i)); want != got {
			t.Fatalf("IsEOG(%d) differs: llama=%v yzma=%v", i, got, want)
		}
	}
	ygs := yzma.SamplerInitGrammar(yzVocab, grammar, "root")
	if ygs == 0 {
		t.Fatal("yzma.SamplerInitGrammar returned no sampler")
	}
	yzData := make([]yzma.TokenData, nVocab)
	for i, v := range yzLogits {
		yzData[i] = yzma.TokenData{Id: yzma.Token(i), Logit: v}
	}
	arr := yzma.TokenDataArray{Data: &yzData[0], Size: uint64(nVocab), Selected: -1}
	yzma.SamplerApply(ygs, &arr)
	yzma.SamplerFree(ygs)
	for i := range oursMasked {
		if math.Float32bits(oursMasked[i]) != math.Float32bits(yzData[i].Logit) {
			t.Fatalf("grammar-masked logit %d differs: llama=%v yzma=%v", i, oursMasked[i], yzData[i].Logit)
		}
	}
	t.Logf("grammar allowed %d/%d tokens", allowed, nVocab)
	var maxDiff float64
	for i := range oursLogits {
		if d := math.Abs(float64(oursLogits[i] - yzLogits[i])); d > maxDiff {
			maxDiff = d
		}
	}
	t.Logf("tokens=%v argmax=%d max-logit-diff=%.6g", oursTokens, oursArgmax, maxDiff)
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
