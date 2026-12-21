// Run from the infer repository root with `task ocr`, or
// `go run ./script/example/ocr -image eval/fixtures/ocr-invoice-en.png`.
//
// The example opens the pinned Qwen2.5-VL-3B-Instruct weights with its mtmd
// vision projector through llama.cpp, sends one image plus an OCR prompt and
// prints the answer. It is the smallest end-to-end OCR entry point for the
// existing runtime; serving the same pair with `task start -- -mmproj ...`
// exposes vision on the HTTP endpoints.
package main

import (
	"context"
	"encoding/base64"
	"errors"
	"flag"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/catalog"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/media"
	"github.com/tingly-dev/tingly-infer/internal/modelfetch"
	"github.com/tingly-dev/tingly-infer/profile"
)

const (
	// modelName is the catalog entry this example pins. Fetching derives the
	// repository, revision and digests from it instead of duplicating them.
	modelName = "qwen2.5-vl-3b"
	// defaultDir holds both files; setup installs the same pair under
	// ${TINGLY_INFER_DIR:-~/.tingly-infer}/models/qwen2.5-vl-3b/.
	defaultDir = ".local/qwen2.5-vl-3b"
)

func main() {
	if err := run(); err != nil {
		log.Fatal(err)
	}
}

func run() error {
	image := flag.String("image", "", "path to a PNG, JPEG or GIF image to read (required unless -fetch)")
	prompt := flag.String("prompt", "Read all the text in the image and output it exactly.", "instruction sent with the image")
	weights := flag.String("model", filepath.Join(defaultDir, "model.gguf"), "Qwen2.5-VL weights GGUF")
	mmproj := flag.String("mmproj", filepath.Join(defaultDir, "mmproj.gguf"), "Qwen2.5-VL vision projector GGUF")
	lib := flag.String("lib", "auto", "llama.cpp library directory")
	device := flag.String("profile", "cpu", "device profile: cpu, metal, cuda or amd")
	maxTokens := flag.Int("max-tokens", 256, "maximum answer tokens")
	contextSize := flag.Int("context", 4096, "model context window")
	fetch := flag.Bool("fetch", false, "download the pinned weights and projector, then exit")
	flag.Parse()

	if *fetch {
		return fetchModel(context.Background(), *weights, *mmproj)
	}
	if strings.TrimSpace(*image) == "" {
		return errors.New("set -image to a PNG, JPEG or GIF file to read (or -fetch to download the model)")
	}
	if err := transcribe(*weights, *mmproj, *lib, *device, *image, *prompt, *maxTokens, *contextSize); err != nil {
		return err
	}
	return nil
}

// fetchModel resolves the catalog pin through hfcache (cache first,
// mirror-aware, offline-aware) and verifies both digests. Files that already
// verify are left alone; missing or altered files are fetched to a temporary
// name and renamed into place, so a half-populated directory recovers without
// a manual cleanup.
func fetchModel(ctx context.Context, weights, mmproj string) error {
	cat, err := catalog.Load()
	if err != nil {
		return err
	}
	m, ok := cat.Get(modelName)
	if !ok {
		return fmt.Errorf("catalog has no %s entry", modelName)
	}
	primary, ok := m.Primary()
	if !ok {
		return fmt.Errorf("%s has no weights file", modelName)
	}
	projector, ok := m.Projector()
	if !ok {
		return fmt.Errorf("%s has no projector file", modelName)
	}

	items := []struct {
		file catalog.File
		dest string
	}{{primary, weights}, {projector, mmproj}}
	type staged struct{ tmp, dest string }
	var reqs []modelfetch.Request
	var pending []staged
	for _, item := range items {
		if err := catalog.VerifyFile(item.dest, item.file.Size, item.file.SHA256); err == nil {
			fmt.Fprintf(os.Stderr, "%s: already present and verified\n", item.dest)
			continue
		}
		tmp := fmt.Sprintf("%s.fetch-%d", item.dest, time.Now().UnixNano())
		reqs = append(reqs, modelfetch.Request{
			Repo: item.file.Repo, Revision: item.file.Revision, File: item.file.Path,
			Dest: tmp, SHA256: item.file.SHA256, MaxBytes: item.file.Size,
		})
		pending = append(pending, staged{tmp: tmp, dest: item.dest})
	}
	if len(reqs) == 0 {
		return nil
	}
	defer func() {
		for _, s := range pending {
			os.Remove(s.tmp)
		}
	}()
	results, err := modelfetch.FetchMany(ctx, reqs, nil)
	if err != nil {
		return err
	}
	for i, s := range pending {
		if err := os.Remove(s.dest); err != nil && !errors.Is(err, os.ErrNotExist) {
			return fmt.Errorf("replace %s: %w", s.dest, err)
		}
		if err := os.Rename(s.tmp, s.dest); err != nil {
			return fmt.Errorf("publish %s: %w", s.dest, err)
		}
		results[i].Dest = s.dest
		fmt.Fprintln(os.Stderr, results[i].Describe())
	}
	return nil
}

func transcribe(weights, mmproj, lib, device, image, prompt string, maxTokens, contextSize int) error {
	info, err := os.Stat(image)
	if err != nil {
		return err
	}
	if info.Size() > int64(media.DefaultMaxImageBytes) {
		return fmt.Errorf("%s is %d bytes, exceeds the %d-byte image limit", image, info.Size(), media.DefaultMaxImageBytes)
	}
	data, err := os.ReadFile(image)
	if err != nil {
		return err
	}
	mediaType, err := mediaType(image)
	if err != nil {
		return err
	}
	dir, err := profile.Library(device, lib, true)
	if err != nil {
		return err
	}
	opts := infer.CPUOptions{Backend: "llama", Library: dir, MMProj: mmproj, Context: contextSize}
	switch device {
	case "metal":
		opts.GPULayers = infer.AutoMetal
	case "cpu":
	default:
		devices, err := infer.LlamaGPUs(dir)
		if err != nil {
			return err
		}
		opts.GPUDevice, err = profile.Device(device, "", devices)
		if err != nil {
			return err
		}
		opts.GPULayers = -1
	}
	r, err := infer.Open(weights, opts)
	if err != nil {
		return fmt.Errorf("%w (run task ocr:fetch and task llama:fetch first)", err)
	}
	defer r.Close()
	if !r.Capabilities().Vision {
		return fmt.Errorf("%s loaded without a vision projector", weights)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	res, err := r.Chat(ctx, []infer.Message{{Role: "user", Blocks: []infer.Block{
		{Type: contracts.BlockImage, Source: &contracts.MediaSource{
			Type: "base64", MediaType: mediaType, Data: base64.StdEncoding.EncodeToString(data),
		}},
		{Type: contracts.BlockText, Text: prompt},
	}}}, infer.ChatOptions{MaxTokens: maxTokens, Temperature: 0, Seed: 42}, nil)
	if err != nil {
		return err
	}
	fmt.Println(res.Text)
	fmt.Fprintf(os.Stderr, "prompt %d tokens, completion %d tokens, finish %s\n",
		res.PromptTokens, res.CompletionTokens, res.FinishReason)
	return nil
}

func mediaType(path string) (string, error) {
	switch strings.ToLower(filepath.Ext(path)) {
	case ".png":
		return "image/png", nil
	case ".jpg", ".jpeg":
		return "image/jpeg", nil
	case ".gif":
		return "image/gif", nil
	}
	return "", fmt.Errorf("%s: image must end in .png, .jpg, .jpeg or .gif", path)
}
