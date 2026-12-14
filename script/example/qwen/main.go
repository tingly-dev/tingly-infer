// Run from infer with task example:qwen, or go run ./script/example/qwen.
package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/http/httptest"
	"os"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/script/example/internal/weights"
)

const checkpointURL = "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q8_0.gguf"

func main() {
	model := flag.String("model", ".local/qwen.gguf", "Qwen2.5 0.5B Instruct Q8_0 GGUF")
	prompt := flag.String("prompt", "请用一句话介绍自己。", "user message")
	fetch := flag.Bool("fetch", false, "download the example weights and exit")
	flag.Parse()
	if *fetch {
		if err := weights.Download(*model, checkpointURL, infer.QwenSHA256, 800<<20); err != nil {
			log.Fatal(err)
		}
		return
	}
	if err := chat(*model, *prompt); err != nil {
		log.Fatal(err)
	}
}

func chat(path, prompt string) error {
	// OpenPinned checks the GGUF digest against Infer's catalog.
	r, err := infer.OpenPinned(path, infer.CPUOptions{})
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
