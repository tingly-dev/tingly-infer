package llama_test

import (
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/testassets"
	"github.com/tingly-dev/tingly-infer/llama"
)

// These tests exercise surfaces the parity harness also covers, but through the
// public API alone. They load real weights and a llama.cpp library, so they
// skip unless the environment names both.

func liveLibrary(t *testing.T) *llama.Library {
	t.Helper()
	path := testassets.Getenv("LLAMA_LIB")
	if path == "" {
		path = testassets.Getenv("YZMA_LIB")
	}
	if path == "" {
		testassets.Skip(t, "set LLAMA_LIB or YZMA_LIB to run")
	}
	lib, err := llama.New(llama.Options{LibraryPath: path})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { lib.Close() })
	return lib
}

func liveModel(t *testing.T, lib *llama.Library, env string) *llama.Model {
	t.Helper()
	path := testassets.Getenv(env)
	if path == "" {
		testassets.Skipf(t, "set %s to run", env)
	}
	params, err := lib.DefaultModelParams()
	if err != nil {
		t.Fatal(err)
	}
	model, err := lib.LoadModel(path, params)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { model.Free() })
	return model
}

// TestEmbeddingsSurface loads an encoder-only embedding checkpoint, encodes
// one text and reads the pooled sequence vector.
func TestEmbeddingsSurface(t *testing.T) {
	lib := liveLibrary(t)
	model := liveModel(t, lib, "TINGLY_EMBED")
	dim, err := model.NEmbdOut()
	if err != nil {
		t.Fatal(err)
	}
	if dim <= 0 {
		t.Fatalf("output width = %d", dim)
	}
	tokens, err := model.Tokenize("The capital of France is Paris.", true, false)
	if err != nil {
		t.Fatal(err)
	}
	if len(tokens) == 0 {
		t.Fatal("empty tokenization")
	}
	params, err := lib.DefaultContextParams()
	if err != nil {
		t.Fatal(err)
	}
	params.Embeddings = true
	params.NSeqMax = 1
	params.NCtx = uint32(max(len(tokens), 256))
	params.NBatch = uint32(len(tokens))
	params.NUbatch = params.NBatch
	ctx, err := lib.NewContext(model, params)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.Free()
	batch, err := lib.NewBatch(len(tokens))
	if err != nil {
		t.Fatal(err)
	}
	defer batch.Free()
	for i, token := range tokens {
		if err := batch.Add(token, int32(i), 0, i == len(tokens)-1); err != nil {
			t.Fatal(err)
		}
	}
	// The pinned bge checkpoint is encoder-only, so it needs llama_encode.
	if err := ctx.Encode(batch); err != nil {
		t.Fatal(err)
	}
	vec, err := ctx.EmbeddingsSeq(0, dim)
	if err != nil {
		t.Fatal(err)
	}
	if len(vec) != dim {
		t.Fatalf("vector width = %d, want %d", len(vec), dim)
	}
	var norm float64
	for _, v := range vec {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("non-finite embedding value %v", v)
		}
		norm += float64(v) * float64(v)
	}
	if norm == 0 {
		t.Fatal("embedding has zero norm")
	}
}

// TestAdapterSurface loads the pinned LoRA adapter, reads its metadata, and
// proves that scale one changes the logits while scale zero matches the base.
func TestAdapterSurface(t *testing.T) {
	lib := liveLibrary(t)
	model := liveModel(t, lib, "TINGLY_QWEN")
	path := os.Getenv("TINGLY_LORA")
	if path == "" {
		t.Skip("set TINGLY_LORA to run")
	}
	adapter, err := lib.LoadAdapter(model, path)
	if err != nil {
		t.Fatal(err)
	}
	defer adapter.Free()
	count, err := adapter.MetaCount()
	if err != nil {
		t.Fatal(err)
	}
	if count == 0 {
		t.Fatal("adapter exposes no metadata")
	}
	if kind, err := adapter.MetaValue("adapter.type"); err != nil || kind != "lora" {
		t.Fatalf("adapter.type = %q, %v", kind, err)
	}
	if value, err := adapter.MetaValueAt(0); err != nil || value == "" {
		t.Fatalf("metadata value 0 = %q, %v", value, err)
	}
	if key, err := adapter.MetaKey(0); err != nil || key == "" {
		t.Fatalf("metadata key 0 = %q, %v", key, err)
	}

	logitsFor := func(scale float32, withAdapter bool) []float32 {
		params, err := lib.DefaultContextParams()
		if err != nil {
			t.Fatal(err)
		}
		params.NCtx, params.NBatch, params.NThreads, params.NThreadsBatch = 512, 128, 4, 4
		ctx, err := lib.NewContext(model, params)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.Free()
		if withAdapter {
			if err := ctx.SetAdapters([]*llama.Adapter{adapter}, []float32{scale}); err != nil {
				t.Fatal(err)
			}
		}
		tokens, err := model.Tokenize("Write a short sentence about the moon.", true, false)
		if err != nil {
			t.Fatal(err)
		}
		batch, err := lib.NewBatch(len(tokens))
		if err != nil {
			t.Fatal(err)
		}
		defer batch.Free()
		for i, token := range tokens {
			if err := batch.Add(token, int32(i), 0, i == len(tokens)-1); err != nil {
				t.Fatal(err)
			}
		}
		if err := ctx.Decode(batch); err != nil {
			t.Fatal(err)
		}
		row, err := ctx.Logits(-1)
		if err != nil {
			t.Fatal(err)
		}
		return row
	}

	base := logitsFor(0, false)
	zero := logitsFor(0, true)
	adapted := logitsFor(1, true)
	for i := range base {
		if base[i] != zero[i] {
			t.Fatalf("scale zero differs from base at %d: %v vs %v", i, zero[i], base[i])
		}
	}
	var changed int
	for i := range base {
		if base[i] != adapted[i] {
			changed++
		}
	}
	if changed == 0 {
		t.Fatal("adapter at scale one did not change any logit")
	}
}

// TestProjectorSurface loads the pinned SmolVLM projector, tokenizes an image
// prompt and evaluates it through the mtmd helper.
func TestProjectorSurface(t *testing.T) {
	lib := liveLibrary(t)
	model := liveModel(t, lib, "TINGLY_VLM")
	projectorPath := testassets.Getenv("TINGLY_MMPROJ")
	if projectorPath == "" {
		testassets.Skip(t, "set TINGLY_MMPROJ to run")
	}
	mtmd, err := lib.MTMD()
	if err != nil {
		t.Fatal(err)
	}
	projector, err := mtmd.LoadProjector(model, projectorPath, mtmd.DefaultProjectorParams())
	if err != nil {
		t.Fatal(err)
	}
	defer projector.Free()
	if !projector.SupportsVision() {
		t.Fatal("projector does not report vision support")
	}
	marker := projector.Marker()
	if marker == "" {
		t.Fatal("projector has no media marker")
	}
	bitmap, err := projector.BitmapFromFile("../benchmark/media/parity.png")
	if err != nil {
		t.Fatal(err)
	}
	defer bitmap.Free()
	chunks, err := projector.NewChunks()
	if err != nil {
		t.Fatal(err)
	}
	defer chunks.Free()
	if err := projector.Tokenize(chunks, marker+"Describe the image in one word.", []*llama.Bitmap{bitmap}); err != nil {
		t.Fatal(err)
	}
	positions := int(chunks.PositionCount())
	if positions == 0 {
		t.Fatal("media prompt produced no positions")
	}
	params, err := lib.DefaultContextParams()
	if err != nil {
		t.Fatal(err)
	}
	params.NCtx = uint32(positions + 64)
	params.NBatch = uint32(min(max(positions, 1), 2048))
	params.NUbatch = params.NBatch
	params.NSeqMax = 1
	ctx, err := lib.NewContext(model, params)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.Free()
	next, err := projector.EvalChunks(ctx, chunks, 0, 0, int32(params.NBatch), true)
	if err != nil {
		t.Fatal(err)
	}
	if next <= 0 {
		t.Fatalf("eval ended at position %d", next)
	}
	logits, err := ctx.Logits(-1)
	if err != nil {
		t.Fatal(err)
	}
	if len(logits) != mustVocab(t, model) {
		t.Fatalf("logits width = %d", len(logits))
	}
}

func mustVocab(t *testing.T, model *llama.Model) int {
	t.Helper()
	n, err := model.VocabSize()
	if err != nil {
		t.Fatal(err)
	}
	return n
}

// TestDevicesSurface enumerates the registered devices through the public API.
// A CPU build must expose the CPU device, and its memory snapshot must be
// readable both from enumeration and the refresh method.
func TestDevicesSurface(t *testing.T) {
	lib := liveLibrary(t)
	devices, err := lib.Devices()
	if err != nil {
		t.Fatal(err)
	}
	if len(devices) == 0 {
		t.Fatal("no devices enumerated")
	}
	var cpu bool
	for _, d := range devices {
		if d.Name == "" || d.Backend == "" || d.Description == "" {
			t.Errorf("incomplete device: %+v", d)
		}
		if d.BusID != strings.ToLower(d.BusID) || strings.ContainsAny(d.BusID, " /") {
			t.Errorf("%s bus id %q is not a lower-case PCI address", d.Name, d.BusID)
		}
		t.Logf("device %s bus id %q", d.Name, d.BusID)
		if d.Type != llama.DeviceTypeCPU {
			continue
		}
		cpu = true
		free, total, err := d.Memory()
		if err != nil {
			t.Fatalf("%s memory: %v", d.Name, err)
		}
		if total == 0 || free > total || total != d.TotalBytes {
			t.Errorf("%s memory: free=%d total=%d snapshot=%d/%d", d.Name, free, total, d.FreeBytes, d.TotalBytes)
		}
		t.Logf("device %d: %s (%s, %s) free=%d total=%d", d.Index, d.Name, d.Backend, d.Type, free, total)
	}
	if !cpu {
		t.Fatalf("no CPU device in %+v", devices)
	}
}

// TestModelParamsRejectForeignDevices proves LoadModel rejects a device that
// did not come from this Library before it touches the file or the native
// loader.
func TestModelParamsRejectForeignDevices(t *testing.T) {
	lib := liveLibrary(t)
	params, err := lib.DefaultModelParams()
	if err != nil {
		t.Fatal(err)
	}
	params.Devices = []llama.Device{{Name: "not-a-device"}}
	if _, err := lib.LoadModel(filepath.Join(t.TempDir(), "missing.gguf"), params); !errors.Is(err, llama.ErrBadParam) {
		t.Fatalf("foreign device: %v, want ErrBadParam", err)
	}
	params.Devices = nil
	params.TensorSplit = []float32{1, -1}
	if _, err := lib.LoadModel(filepath.Join(t.TempDir(), "missing.gguf"), params); !errors.Is(err, llama.ErrBadParam) {
		t.Fatalf("negative split: %v, want ErrBadParam", err)
	}
}
