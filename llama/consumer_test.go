package llama_test

import (
	"errors"
	"fmt"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/testassets"
	"github.com/tingly-dev/tingly-infer/llama"
)

func firstEnv(names ...string) string { return testassets.First(names...) }

// TestNewRequiresPath checks the explicit-path contract: no environment or
// system search, and a typed error callers can match.
func TestNewRequiresPath(t *testing.T) {
	_, err := llama.New(llama.Options{})
	if !errors.Is(err, llama.ErrLoad) {
		t.Fatalf("empty path: err = %v, want ErrLoad", err)
	}
	var missing *llama.MissingSymbolsError
	if errors.As(err, &missing) {
		t.Fatalf("unexpected MissingSymbolsError for an empty path")
	}
}

func TestNewMissingFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "does-not-exist")
	_, err := llama.New(llama.Options{LibraryPath: path})
	if !errors.Is(err, llama.ErrLoad) {
		t.Fatalf("missing path: err = %v, want ErrLoad", err)
	}
}

func TestZeroLibrary(t *testing.T) {
	var lib llama.Library
	if _, err := lib.Info(); !errors.Is(err, llama.ErrNotLoaded) {
		t.Fatalf("Info on zero Library: %v, want ErrNotLoaded", err)
	}
	if err := lib.Close(); !errors.Is(err, llama.ErrNotLoaded) {
		t.Fatalf("Close on zero Library: %v, want ErrNotLoaded", err)
	}
	var model llama.Model
	if err := model.Free(); !errors.Is(err, llama.ErrClosed) {
		t.Fatalf("zero Model Free: %v, want ErrClosed", err)
	}
	var ctx llama.Context
	if err := ctx.Free(); !errors.Is(err, llama.ErrClosed) {
		t.Fatalf("zero Context Free: %v, want ErrClosed", err)
	}
	if ctx.VocabSize() != 0 {
		t.Fatalf("zero Context VocabSize = %d", ctx.VocabSize())
	}
	var batch llama.Batch
	if err := batch.Free(); !errors.Is(err, llama.ErrClosed) {
		t.Fatalf("zero Batch Free: %v, want ErrClosed", err)
	}
	if err := batch.Add(1, 0, 0, false); !errors.Is(err, llama.ErrClosed) {
		t.Fatalf("zero Batch Add: %v, want ErrClosed", err)
	}
	var sampler llama.Sampler
	if err := sampler.Accept(1); !errors.Is(err, llama.ErrClosed) {
		t.Fatalf("zero Sampler Accept: %v, want ErrClosed", err)
	}
	if err := sampler.Free(); !errors.Is(err, llama.ErrClosed) {
		t.Fatalf("zero Sampler Free: %v, want ErrClosed", err)
	}
	var memory llama.Memory
	if _, err := memory.SeqRm(0, 0, -1); !errors.Is(err, llama.ErrClosed) {
		t.Fatalf("zero Memory SeqRm: %v, want ErrClosed", err)
	}
	var device llama.Device
	if _, _, err := device.Memory(); !errors.Is(err, llama.ErrNotLoaded) {
		t.Fatalf("zero Device Memory: %v, want ErrNotLoaded", err)
	}
}

type testLogger struct{ lines []string }

func (l *testLogger) Printf(format string, args ...any) {
	l.lines = append(l.lines, fmt.Sprintf(format, args...))
}

// TestLive exercises the full text path against a real library and model.
// It skips when LLAMA_LIB or a model path is absent.
func TestLive(t *testing.T) {
	libPath := testassets.Getenv("LLAMA_LIB")
	modelPath := firstEnv("TINGLY_QWEN", "LLAMART_MODEL")
	if libPath == "" || modelPath == "" {
		testassets.Skip(t, "set LLAMA_LIB and TINGLY_QWEN (or LLAMART_MODEL) to run the live test")
	}

	var progress atomic.Int32
	logger := &testLogger{}
	lib, err := llama.New(llama.Options{
		LibraryPath: libPath,
		Logger:      logger,
		Progress:    func(llama.Progress) { progress.Add(1) },
	})
	if err != nil {
		t.Fatal(err)
	}
	defer lib.Close()

	info, err := lib.Info()
	if err != nil {
		t.Fatal(err)
	}
	if info.ReportedVersion != llama.LibraryVersion {
		t.Fatalf("reported version %q, want %q", info.ReportedVersion, llama.LibraryVersion)
	}
	if len(info.Symbols) == 0 {
		t.Fatal("empty symbol list")
	}
	if len(logger.lines) == 0 {
		t.Fatal("logger received no lines")
	}
	foundCPU := false
	for _, d := range info.Devices {
		if d.Type == llama.DeviceTypeCPU {
			foundCPU = true
		}
	}
	if !foundCPU {
		t.Fatalf("no CPU device in %+v", info.Devices)
	}

	mp, err := lib.DefaultModelParams()
	if err != nil {
		t.Fatal(err)
	}
	model, err := lib.LoadModel(modelPath, mp)
	if err != nil {
		t.Fatal(err)
	}
	if err := model.Free(); err != nil {
		t.Fatal(err)
	}
	if err := model.Free(); err != nil {
		t.Fatalf("second Free: %v", err)
	}
	if progress.Load() == 0 {
		t.Log("note: llama.cpp did not report load progress for this model")
	}

	// Load again for inference; the first model was only a lifecycle check.
	model, err = lib.LoadModel(modelPath, mp)
	if err != nil {
		t.Fatal(err)
	}
	defer model.Free()
	nVocab, err := model.VocabSize()
	if err != nil || nVocab <= 0 {
		t.Fatalf("VocabSize = %d, %v", nVocab, err)
	}

	cp, err := lib.DefaultContextParams()
	if err != nil {
		t.Fatal(err)
	}
	cp.NCtx = 2048
	cp.NBatch = 512
	cp.NThreads = 4
	cp.NThreadsBatch = 4
	ctx, err := lib.NewContext(model, cp)
	if err != nil {
		t.Fatal(err)
	}
	if err := ctx.Free(); err != nil {
		t.Fatal(err)
	}
	if err := ctx.Decode(nil); !errors.Is(err, llama.ErrClosed) {
		t.Fatalf("Decode on freed context: %v, want ErrClosed", err)
	}

	ctx, err = lib.NewContext(model, cp)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.Free()
	if n := ctx.NSeqMax(); n == 0 || n > cp.NSeqMax {
		t.Fatalf("NSeqMax = %d (requested %d)", n, cp.NSeqMax)
	}
	if n := ctx.NCtxSeq(); n == 0 || n > cp.NCtx {
		t.Fatalf("NCtxSeq = %d (requested %d)", n, cp.NCtx)
	}

	tokens, err := model.Tokenize("Hello", true, false)
	if err != nil {
		t.Fatal(err)
	}
	if len(tokens) == 0 {
		t.Fatal("tokenized to nothing")
	}
	batch, err := lib.NewBatch(len(tokens))
	if err != nil {
		t.Fatal(err)
	}
	defer batch.Free()
	for i, tok := range tokens {
		if err := batch.Add(tok, int32(i), 0, i == len(tokens)-1); err != nil {
			t.Fatal(err)
		}
	}
	if batch.Len() != len(tokens) {
		t.Fatalf("batch len = %d, want %d", batch.Len(), len(tokens))
	}
	if err := ctx.Decode(batch); err != nil {
		t.Fatal(err)
	}
	logits, err := ctx.Logits(-1)
	if err != nil {
		t.Fatal(err)
	}
	if len(logits) != nVocab {
		t.Fatalf("logits len = %d, want %d", len(logits), nVocab)
	}
	argmax := 0
	for i, v := range logits {
		if v > logits[argmax] {
			argmax = i
		}
	}

	chain, err := lib.NewSamplerChain()
	if err != nil {
		t.Fatal(err)
	}
	defer chain.Free()
	greedy, err := lib.NewGreedySampler()
	if err != nil {
		t.Fatal(err)
	}
	if err := greedy.Add(chain); !errors.Is(err, llama.ErrBadParam) {
		t.Fatalf("Add on a non-chain sampler: %v, want ErrBadParam", err)
	}
	if err := chain.Add(chain); !errors.Is(err, llama.ErrBadParam) {
		t.Fatalf("chain.Add(chain): %v, want ErrBadParam", err)
	}
	if err := chain.Add(greedy); err != nil {
		t.Fatal(err)
	}
	sampled, err := ctx.Sample(chain, -1)
	if err != nil {
		t.Fatal(err)
	}
	if int(sampled) != argmax {
		t.Fatalf("greedy sampler = %d, argmax = %d", sampled, argmax)
	}
	piece, err := model.TokenToPiece(sampled, false)
	if err != nil {
		t.Fatal(err)
	}
	if piece == "" {
		t.Log("note: sampled token renders as an empty piece")
	}

	mem, err := ctx.Memory()
	if err != nil {
		t.Fatal(err)
	}
	if ok, err := mem.SeqRm(0, 0, -1); err != nil || !ok {
		t.Fatalf("SeqRm = %v, %v", ok, err)
	}
	if err := batch.Clear(); err != nil {
		t.Fatal(err)
	}
	if batch.Len() != 0 {
		t.Fatalf("batch len after Clear = %d", batch.Len())
	}

	// Freeing the model must not invalidate a live context; the context holds
	// the model's last reference until it is freed.
	if err := model.Free(); err != nil {
		t.Fatal(err)
	}
	if _, err := ctx.Logits(-1); err != nil {
		t.Fatalf("Logits after model.Free with a live context: %v", err)
	}
	if _, err := ctx.Memory(); err != nil {
		t.Fatalf("Memory after model.Free with a live context: %v", err)
	}

	// A closed library refuses new handles but existing handles still Free.
	if err := lib.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := lib.NewBatch(4); !errors.Is(err, llama.ErrClosed) {
		t.Fatalf("NewBatch after Close: %v, want ErrClosed", err)
	}
	if err := ctx.Free(); err != nil {
		t.Fatalf("Free after Close: %v", err)
	}
	if err := model.Free(); err != nil {
		t.Fatalf("model Free after Close: %v", err)
	}
}

// TestCheck is the standalone self-check entry point.
func TestCheck(t *testing.T) {
	libPath := testassets.Getenv("LLAMA_LIB")
	if libPath == "" {
		testassets.Skip(t, "set LLAMA_LIB to run the self-check")
	}
	info, err := llama.Check(llama.Options{LibraryPath: libPath})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(info.Path, "libllama") && !strings.Contains(info.Path, "llama") {
		t.Fatalf("unexpected path %q", info.Path)
	}
	if info.ReportedVersion != llama.LibraryVersion {
		t.Fatalf("version = %q", info.ReportedVersion)
	}
}
