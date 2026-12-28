package eval

import (
	"context"
	"os"
	"testing"

	infer "github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
)

// TestMain lets the test binary act as the isolated image worker that
// OpenProcessEngine starts for diffusion models.
func TestMain(m *testing.M) {
	infer.MaybeRunWorker()
	os.Exit(m.Run())
}

// TestLlamaThenImageEngineLive reproduces `eval --suite all`: a llama.cpp
// suite loads one ggml build into the process, then the image suite loads
// stable-diffusion.cpp, which ships a different ggml build. The image engine
// must run in a worker so the second load does not trip the ggml guard.
func TestLlamaThenImageEngineLive(t *testing.T) {
	llamaLib, qwen := testassets.Getenv("YZMA_LIB"), testassets.Getenv("TINGLY_QWEN")
	sdLib, sdModel := testassets.Getenv("TINGLY_SD_LIB"), testassets.Getenv("TINGLY_SD_MODEL")
	if llamaLib == "" || qwen == "" || sdLib == "" || sdModel == "" {
		testassets.Skip(t, "set YZMA_LIB, TINGLY_QWEN, TINGLY_SD_LIB and TINGLY_SD_MODEL")
	}
	ctx := context.Background()
	text, err := OpenProcessEngine(ModelRef{Name: "qwen", Path: qwen}, "llama", llamaLib, 512)
	if err != nil {
		t.Fatal(err)
	}
	defer text.Close()
	if _, err := text.Chat(ctx, []contracts.Message{{Role: "user", Content: "Say hi."}}, contracts.ChatOptions{MaxTokens: 4}); err != nil {
		t.Fatal(err)
	}
	img, err := OpenProcessEngine(ModelRef{Name: "sd", Path: sdModel, Image: true}, "", sdLib, 0)
	if err != nil {
		t.Fatalf("image engine after llama.cpp: %v", err)
	}
	defer img.Close()
	out, err := img.GenerateImage(ctx, ImageRequest{Prompt: "a red square", Width: 128, Height: 128, Steps: 1, Count: 1})
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != 1 || len(out[0].PNG) == 0 {
		t.Fatalf("got %d images", len(out))
	}
	if info := img.Info(); info.Engine != "sdcpp" || info.EngineVersion == "" {
		t.Fatalf("image engine info %+v", info)
	}
}
