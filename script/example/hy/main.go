// Translate English into Chinese with the GGUF's own embedded template.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"time"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/profile"
	"github.com/tingly-dev/tingly-infer/script/example/internal/weights"
)

const url = "https://huggingface.co/tencent/HY-MT1.5-1.8B-GGUF/resolve/265b2e615a7dc9b06c435dc878829ad99a512ba2/HY-MT1.5-1.8B-Q4_K_M.gguf"
const sha = "4383ac0c3c8e476de98ff979c2a3f069f8c4fb385e7860cf2d28da896cc477c7"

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
		return weights.Download(*file, url, sha, 1133080512)
	}
	dir, err := profile.Library(*device, *lib, true)
	if err != nil {
		return err
	}
	opts := infer.CPUOptions{Backend: "llama", Library: dir}
	if *device == "metal" {
		opts.GPULayers = infer.AutoMetal
	} else if *device != "cpu" {
		devices, err := infer.LlamaGPUs(dir)
		if err != nil {
			return err
		}
		opts.GPUDevice, err = profile.Device(*device, "", devices)
		if err != nil {
			return err
		}
		opts.GPULayers = -1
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
