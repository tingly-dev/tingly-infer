// Run from infer with task example:qwen, or go run ./script/example/qwen.
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/http/httptest"
	"os"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/internal/modelfetch"
	"github.com/tingly-dev/tingly-infer/profile"
)

const (
	qwenRepo = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
	qwenFile = "qwen2.5-0.5b-instruct-q8_0.gguf"
)

func main() {
	model := flag.String("model", ".local/qwen.gguf", "Qwen2.5 0.5B Instruct Q8_0 GGUF")
	prompt := flag.String("prompt", "请用一句话介绍自己。", "user message")
	lib := flag.String("lib", "auto", "llama.cpp library directory (auto: YZMA_LIB or the managed lib/ pack)")
	fetch := flag.Bool("fetch", false, "download the example weights and exit")
	flag.Parse()
	if *fetch {
		res, err := fetchModel(context.Background(), *model, infer.QwenSHA256)
		if err != nil {
			log.Fatal(err)
		}
		fmt.Fprintln(os.Stderr, res.Describe())
		return
	}
	if err := chat(*model, *prompt, *lib); err != nil {
		log.Fatal(err)
	}
}

// fetchModel resolves the pinned Qwen checkpoint through hfcache (cache first,
// mirror-aware, offline-aware), verifies the catalog SHA-256 and publishes it.
func fetchModel(ctx context.Context, dest, want string) (modelfetch.Result, error) {
	return modelfetch.Fetch(ctx, modelfetch.Request{
		Repo: qwenRepo, File: qwenFile, Dest: dest, SHA256: want, MaxBytes: 800 << 20,
	})
}

func chat(path, prompt, lib string) error {
	// OpenPinned checks the GGUF digest against Infer's catalog.
	dir, err := profile.Library("cpu", lib, true)
	if err != nil {
		return err
	}
	r, err := infer.OpenPinned(path, infer.CPUOptions{Backend: "llama", Library: dir})
	if os.IsNotExist(err) {
		return fmt.Errorf("%w (run task example:qwen:fetch or set MODEL)", err)
	}
	if err != nil {
		return err
	}
	defer r.Close()
	server := httptest.NewServer(r.Handler())
	defer server.Close()

	body, err := json.Marshal(map[string]any{
		"model":      infer.QwenID,
		"messages":   []map[string]string{{"role": "user", "content": prompt}},
		"max_tokens": 64,
	})
	if err != nil {
		return err
	}
	resp, err := server.Client().Post(server.URL+"/v1/chat/completions", "application/json", bytes.NewReader(body))
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		data, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return fmt.Errorf("%s: %s", resp.Status, data)
	}
	var reply struct {
		Choices []struct{ Message struct{ Content string } }
	}
	if err := json.NewDecoder(resp.Body).Decode(&reply); err != nil {
		return err
	}
	if len(reply.Choices) == 0 {
		return fmt.Errorf("empty response")
	}
	fmt.Println(reply.Choices[0].Message.Content)
	return nil
}
