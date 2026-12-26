// Translate English into Chinese with the GGUF's own embedded template.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"os"
	"time"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/internal/modelfetch"
	"github.com/tingly-dev/tingly-infer/profile"
)

const (
	hyRepo     = "tencent/HY-MT1.5-1.8B-GGUF"
	hyRevision = "265b2e615a7dc9b06c435dc878829ad99a512ba2"
	hyFile     = "HY-MT1.5-1.8B-Q4_K_M.gguf"
	hySHA256   = "4383ac0c3c8e476de98ff979c2a3f069f8c4fb385e7860cf2d28da896cc477c7"
	hyBytes    = 1133080512
)

func main() {
	if err := run(); err != nil {
		log.Fatal(err)
	}
}
func run() error {
	file := flag.String("model", ".local/hy-mt.gguf", "trusted HY-MT GGUF")
	lib := flag.String("lib", "auto", "llama.cpp library directory")
	device := flag.String("profile", "cpu", "device profile")
	fetch := flag.Bool("fetch", false, "download official Q4_K_M and exit")
	text := flag.String("text", "The weather is nice today.", "source text")
	target := flag.String("target", "中文", "target language")
	flag.Parse()
	if *fetch {
		res, err := fetchModel(context.Background(), *file, hySHA256)
		if err != nil {
			return err
		}
		fmt.Fprintln(os.Stderr, res.Describe())
		return nil
	}
	dir, err := profile.Library(*device, *lib, true)
	if err != nil {
		return err
	}
	opts := infer.CPUOptions{Backend: "llama", Library: dir}
	if *device == "metal" {
		opts.OffloadLayers = infer.AutoMetal
	} else if *device != "cpu" {
		devices, err := infer.LlamaDevices(dir)
		if err != nil {
			return err
		}
		opts.Devices, err = profile.Device(*device, "", devices)
		if err != nil {
			return err
		}
		opts.OffloadLayers = -1
	}
	r, err := infer.Open(*file, opts)
	if err != nil {
		return err
	}
	defer r.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()
	prompt := fmt.Sprintf("将以下文本翻译为%s，注意只需要输出翻译后的结果，不要额外解释：\n\n%s", *target, *text)
	res, err := r.Chat(ctx, []infer.Message{{Role: "user", Content: prompt}}, infer.ChatOptions{MaxTokens: 256}, nil)
	if err != nil {
		return err
	}
	fmt.Println(res.Text)
	return nil
}

// fetchModel resolves the pinned HY-MT checkpoint through hfcache (cache first,
// mirror-aware, offline-aware), verifies the pinned SHA-256 and publishes it.
func fetchModel(ctx context.Context, dest, want string) (modelfetch.Result, error) {
	return modelfetch.Fetch(ctx, modelfetch.Request{
		Repo: hyRepo, Revision: hyRevision, File: hyFile, Dest: dest, SHA256: want, MaxBytes: hyBytes,
	})
}
