package llamacpp

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/model"
)

// TestOwnSurfacesABLive compares the own binding with yzma through the
// production loaders on the surfaces migrated after text chat: pooled
// embeddings, a model-level LoRA adapter and mtmd vision. Both engines load
// into one process and share the library initialization, like the runtime's
// in-process path.
//
// It needs TINGLY_EMBED, TINGLY_LORA, TINGLY_QWEN, TINGLY_VLM, TINGLY_MMPROJ
// and YZMA_LIB. Run it alone so the own library initializes first.
func TestOwnSurfacesABLive(t *testing.T) {
	lib, qwen := os.Getenv("YZMA_LIB"), os.Getenv("TINGLY_QWEN")
	embed, loraPath := os.Getenv("TINGLY_EMBED"), os.Getenv("TINGLY_LORA")
	vlm, mmproj := os.Getenv("TINGLY_VLM"), os.Getenv("TINGLY_MMPROJ")
	if lib == "" || qwen == "" || embed == "" || loraPath == "" || vlm == "" || mmproj == "" {
		t.Skip("set YZMA_LIB, TINGLY_QWEN, TINGLY_EMBED, TINGLY_LORA, TINGLY_VLM and TINGLY_MMPROJ")
	}
	ctx := context.Background()
	own := backend.Config{Backend: "llama", Library: lib, LlamaBinding: BindingOwn}
	yz := backend.Config{Backend: "llama", Library: lib}

	t.Run("embedding", func(t *testing.T) {
		spec, err := model.Resolve(embed, false)
		if err != nil {
			t.Fatal(err)
		}
		ownCfg, yzCfg := own, yz
		ownCfg.Context, yzCfg.Context = 512, 512
		o, err := loadOwn(embed, spec, ownCfg)
		if err != nil {
			t.Fatalf("own load: %v", err)
		}
		defer o.Close()
		y, err := Load(embed, spec, yzCfg)
		if err != nil {
			t.Fatalf("yzma load: %v", err)
		}
		defer y.Close()
		texts := []string{"A man is playing a guitar.", "The stock market fell sharply on Tuesday."}
		ov, err := embedAll(ctx, o, texts)
		if err != nil {
			t.Fatalf("own embed: %v", err)
		}
		yv, err := embedAll(ctx, y, texts)
		if err != nil {
			t.Fatalf("yzma embed: %v", err)
		}
		if len(ov) != len(yv) {
			t.Fatalf("vectors %d != %d", len(ov), len(yv))
		}
		for i := range ov {
			if len(ov[i]) != len(yv[i]) {
				t.Fatalf("vector %d width %d != %d", i, len(ov[i]), len(yv[i]))
			}
			for j := range ov[i] {
				if d := math.Abs(float64(ov[i][j] - yv[i][j])); d != 0 {
					t.Fatalf("vector %d[%d] differs by %g", i, j, d)
				}
			}
		}
	})

	t.Run("adapter", func(t *testing.T) {
		spec, err := model.Resolve(qwen, false)
		if err != nil {
			t.Fatal(err)
		}
		data, err := os.ReadFile(loraPath)
		if err != nil {
			t.Fatal(err)
		}
		adapter := backend.LoRA{Name: "astro", Path: loraPath, SHA256: fmt.Sprintf("%x", sha256.Sum256(data))}
		ownCfg, yzCfg := own, yz
		ownCfg.Context, yzCfg.Context = 512, 512
		ownCfg.Adapters, yzCfg.Adapters = []backend.LoRA{adapter}, []backend.LoRA{adapter}
		o, err := loadOwn(qwen, spec, ownCfg)
		if err != nil {
			t.Fatalf("own load: %v", err)
		}
		defer o.Close()
		y, err := Load(qwen, spec, yzCfg)
		if err != nil {
			t.Fatalf("yzma load: %v", err)
		}
		defer y.Close()
		if len(o.Adapters) != 1 || o.Adapters[0].State != "loaded" || len(y.Adapters) != 1 || y.Adapters[0].State != "loaded" {
			t.Fatalf("adapter state own=%+v yzma=%+v", o.Adapters, y.Adapters)
		}
		ask := func(e *backend.Engine) string {
			res, err := e.Chat.Chat(ctx, []contracts.Message{{Role: "user", Content: "Who are you? Answer in one sentence."}},
				contracts.ChatOptions{MaxTokens: 24, Temperature: 0, Adapter: "astro", AdapterScale: 1}, nil)
			if err != nil {
				t.Fatalf("chat: %v", err)
			}
			return res.Text
		}
		got, want := ask(o), ask(y)
		if got != want {
			t.Fatalf("adapted text differs:\n own %q\n yzma %q", got, want)
		}
	})

	t.Run("vision", func(t *testing.T) {
		spec, err := model.Resolve(vlm, false)
		if err != nil {
			t.Fatal(err)
		}
		ownCfg, yzCfg := own, yz
		ownCfg.Context, yzCfg.Context = 2048, 2048
		ownCfg.Projector, yzCfg.Projector = mmproj, mmproj
		o, err := loadOwn(vlm, spec, ownCfg)
		if err != nil {
			t.Fatalf("own load: %v", err)
		}
		defer o.Close()
		y, err := Load(vlm, spec, yzCfg)
		if err != nil {
			t.Fatalf("yzma load: %v", err)
		}
		defer y.Close()
		if !o.Chat.SupportsVision() || !y.Chat.SupportsVision() {
			t.Fatalf("vision not reported own=%v yzma=%v", o.Chat.SupportsVision(), y.Chat.SupportsVision())
		}
		var encoded bytes.Buffer
		img := image.NewRGBA(image.Rect(0, 0, 128, 128))
		for py := range 128 {
			for px := range 128 {
				img.Set(px, py, color.RGBA{R: 220, G: 30, B: 30, A: 255})
			}
		}
		if err := png.Encode(&encoded, img); err != nil {
			t.Fatal(err)
		}
		ask := func(e *backend.Engine) contracts.Result {
			res, err := e.Chat.Chat(ctx, []contracts.Message{{Role: "user", Blocks: []contracts.Block{
				{Type: contracts.BlockImage, Source: &contracts.ImageSource{Type: "base64", MediaType: "image/png", Data: base64.StdEncoding.EncodeToString(encoded.Bytes())}},
				{Type: contracts.BlockText, Text: "What color is this square? Answer with one word."},
			}}}, contracts.ChatOptions{MaxTokens: 16, Temperature: 0}, nil)
			if err != nil {
				t.Fatalf("chat: %v", err)
			}
			return res
		}
		got, want := ask(o), ask(y)
		if got.PromptTokens != want.PromptTokens || got.Text != want.Text {
			t.Fatalf("vision differs: own %d %q, yzma %d %q", got.PromptTokens, got.Text, want.PromptTokens, want.Text)
		}
		if !strings.Contains(strings.ToLower(got.Text), "red") {
			t.Fatalf("expected red, got %q", got.Text)
		}
	})
}

func embedAll(ctx context.Context, e *backend.Engine, texts []string) ([][]float32, error) {
	res, err := e.Embedder.Embed(ctx, texts)
	if err != nil {
		return nil, err
	}
	return res.Vectors, nil
}

// TestOwnMediaThenTextLive reuses one explicit session for a media request and
// then a text request. The media context is sized for its chunks, so the text
// path must rebuild it; without that, llama_decode rejects the larger chunk.
func TestOwnMediaThenTextLive(t *testing.T) {
	lib, vlm, mmproj := os.Getenv("YZMA_LIB"), os.Getenv("TINGLY_VLM"), os.Getenv("TINGLY_MMPROJ")
	if lib == "" || vlm == "" || mmproj == "" {
		t.Skip("set YZMA_LIB, TINGLY_VLM and TINGLY_MMPROJ")
	}
	spec, err := model.Resolve(vlm, false)
	if err != nil {
		t.Fatal(err)
	}
	e, err := loadOwn(vlm, spec, backend.Config{
		Backend: "llama", Library: lib, LlamaBinding: BindingOwn, Context: 2048, Projector: mmproj,
	})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer e.Close()
	var encoded bytes.Buffer
	if err := png.Encode(&encoded, image.NewRGBA(image.Rect(0, 0, 64, 64))); err != nil {
		t.Fatal(err)
	}
	var state cache.State = e.NewState()
	defer state.Dispose()
	ctx := context.Background()
	media := contracts.ChatOptions{MaxTokens: 8, Temperature: 0}
	contracts.BindSession(&media, state)
	if _, err := e.Chat.Chat(ctx, []contracts.Message{{Role: "user", Blocks: []contracts.Block{
		{Type: contracts.BlockImage, Source: &contracts.ImageSource{Type: "base64", MediaType: "image/png", Data: base64.StdEncoding.EncodeToString(encoded.Bytes())}},
		{Type: contracts.BlockText, Text: "What is in this image?"},
	}}}, media, nil); err != nil {
		t.Fatalf("media chat: %v", err)
	}
	text := contracts.ChatOptions{MaxTokens: 8, Temperature: 0}
	contracts.BindSession(&text, state)
	res, err := e.Chat.Chat(ctx, []contracts.Message{{Role: "user", Content: "Say hello."}}, text, nil)
	if err != nil {
		t.Fatalf("text chat on media session: %v", err)
	}
	if res.Text == "" || res.PromptTokens <= 0 {
		t.Fatalf("empty text result: %+v", res)
	}
}
