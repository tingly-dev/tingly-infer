// Command llama-smoke loads one GGUF model with the public llama package,
// tokenizes a prompt, decodes it, prints logits and samples one token.
//
// It is intentionally small and standalone: it uses only the exported API.
// Without LLAMA_LIB and a model path it prints a skip line and exits 0, so it
// can run unconditionally in test scripts.
//
//	LLAMA_LIB=lib/b13171/linux-amd64-cpu \
//	TINGLY_QWEN=$HOME/.cache/models/qwen2.5-0.5b-q8_0.gguf \
//	go run ./script/llamart-smoke
package main

import (
	"flag"
	"fmt"
	"os"
	"sort"

	"github.com/tingly-dev/tingly-infer/llama"
)

func main() {
	libPath := flag.String("lib", os.Getenv("LLAMA_LIB"), "llama.cpp library directory or file")
	modelPath := flag.String("model", firstEnv("TINGLY_QWEN", "LLAMART_MODEL"), "GGUF model path")
	prompt := flag.String("prompt", "Hello", "prompt text")
	flag.Parse()

	if *libPath == "" || *modelPath == "" {
		fmt.Println("llama-smoke: skipped (set LLAMA_LIB and TINGLY_QWEN or -lib/-model)")
		return
	}
	if err := run(*libPath, *modelPath, *prompt); err != nil {
		fmt.Fprintln(os.Stderr, "llama-smoke:", err)
		os.Exit(1)
	}
}

func firstEnv(names ...string) string {
	for _, n := range names {
		if v := os.Getenv(n); v != "" {
			return v
		}
	}
	return ""
}

func run(libPath, modelPath, prompt string) error {
	lib, err := llama.New(llama.Options{LibraryPath: libPath})
	if err != nil {
		return err
	}
	defer lib.Close()
	info, err := lib.Info()
	if err != nil {
		return err
	}
	fmt.Printf("library: %s (%s, %d symbols)\n", info.ReportedVersion, info.LlamaCPPVersion, len(info.Symbols))
	for _, d := range info.Devices {
		fmt.Printf("device %d: %s [%s] %s\n", d.Index, d.Name, d.Type, d.Description)
	}

	mp, err := lib.DefaultModelParams()
	if err != nil {
		return err
	}
	model, err := lib.LoadModel(modelPath, mp)
	if err != nil {
		return err
	}
	defer model.Free()
	nVocab, err := model.VocabSize()
	if err != nil {
		return err
	}
	fmt.Printf("model: %s (%d tokens)\n", modelPath, nVocab)

	cp, err := lib.DefaultContextParams()
	if err != nil {
		return err
	}
	cp.NCtx = 2048
	cp.NBatch = 512
	cp.NThreads = 4
	cp.NThreadsBatch = 4
	ctx, err := lib.NewContext(model, cp)
	if err != nil {
		return err
	}
	defer ctx.Free()

	tokens, err := model.Tokenize(prompt, true, false)
	if err != nil {
		return err
	}
	fmt.Printf("tokens(%q): %v\n", prompt, tokens)

	batch, err := lib.NewBatch(len(tokens))
	if err != nil {
		return err
	}
	defer batch.Free()
	for i, tok := range tokens {
		if err := batch.Add(tok, int32(i), 0, i == len(tokens)-1); err != nil {
			return err
		}
	}
	if err := ctx.Decode(batch); err != nil {
		return err
	}
	logits, err := ctx.Logits(-1)
	if err != nil {
		return err
	}

	argmax := 0
	for i, v := range logits {
		if v > logits[argmax] {
			argmax = i
		}
	}
	top := make([]int, len(logits))
	for i := range top {
		top[i] = i
	}
	sort.Slice(top, func(a, b int) bool { return logits[top[a]] > logits[top[b]] })
	fmt.Printf("logits: %d rows, top5:", len(logits))
	for _, i := range top[:5] {
		piece, _ := model.TokenToPiece(int32(i), false)
		fmt.Printf(" %d=%.4f(%q)", i, logits[i], piece)
	}
	fmt.Printf("\nargmax: %d (%.6f)\n", argmax, logits[argmax])

	chain, err := lib.NewSamplerChain()
	if err != nil {
		return err
	}
	defer chain.Free()
	greedy, err := lib.NewGreedySampler()
	if err != nil {
		return err
	}
	if err := chain.Add(greedy); err != nil {
		return err
	}
	sampled, err := ctx.Sample(chain, -1)
	if err != nil {
		return err
	}
	if err := chain.Accept(sampled); err != nil {
		return err
	}
	piece, err := model.TokenToPiece(sampled, false)
	if err != nil {
		return err
	}
	fmt.Printf("greedy sample: %d (%q)\n", sampled, piece)
	if int(sampled) != argmax {
		fmt.Printf("greedy sample differs from argmax: %d != %d\n", sampled, argmax)
	}

	mem, err := ctx.Memory()
	if err != nil {
		return err
	}
	ok, err := mem.SeqRm(0, 0, -1)
	if err != nil {
		return err
	}
	fmt.Printf("memory seq_rm(0, [0,inf)): %v\n", ok)
	return nil
}
