package llama_test

import (
	"fmt"

	"github.com/tingly-dev/tingly-infer/llama"
)

// ExampleNew shows the load/self-check flow. It has no Output comment because
// it needs a real llama.cpp library; ExampleNew is compiled by go test to keep
// the public API honest but is not executed.
func ExampleNew() {
	lib, err := llama.New(llama.Options{LibraryPath: "/opt/llama"})
	if err != nil {
		fmt.Println(err)
		return
	}
	defer lib.Close()

	info, err := lib.Info()
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(info.ReportedVersion)
}

// ExampleModel_Tokenize shows the smallest text path: load, tokenize, decode
// one row and read the logits. It is compile-only for the same reason.
func ExampleModel_Tokenize() {
	lib, err := llama.New(llama.Options{LibraryPath: "/opt/llama"})
	if err != nil {
		return
	}
	defer lib.Close()
	mp, _ := lib.DefaultModelParams()
	model, err := lib.LoadModel("/models/model.gguf", mp)
	if err != nil {
		return
	}
	defer model.Free()
	cp, _ := lib.DefaultContextParams()
	cp.NCtx = 2048
	ctx, err := lib.NewContext(model, cp)
	if err != nil {
		return
	}
	defer ctx.Free()
	tokens, _ := model.Tokenize("Hello", true, false)
	batch, _ := lib.NewBatch(len(tokens))
	defer batch.Free()
	for i, tok := range tokens {
		_ = batch.Add(tok, int32(i), 0, i == len(tokens)-1)
	}
	_ = ctx.Decode(batch)
	logits, _ := ctx.Logits(-1)
	_ = logits
}
