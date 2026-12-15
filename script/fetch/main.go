// Command fetch downloads one Hugging Face file through the shared cache and
// mirror resolver (hfcache) and publishes it at -dest.
//
// From the repo root:
//
//	go run ./script/fetch -repo Qwen/Qwen3-0.6B-GGUF \
//	    -file Qwen3-0.6B-Q8_0.gguf -dest .local/qwen3.gguf
//	HF_ENDPOINT=https://hf-mirror.com go run ./script/fetch ...
//
// The cache is the standard hub cache (HF_HUB_CACHE, HF_HOME/hub,
// ~/.cache/huggingface/hub), shared with huggingface-cli. HF_HUB_OFFLINE=1 or
// -offline forbids downloads. -sha256 pins the expected digest.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"os"

	"github.com/tingly-dev/tingly-infer/internal/modelfetch"
)

func main() {
	var req modelfetch.Request
	flag.StringVar(&req.Repo, "repo", "", "Hugging Face repository (org/name)")
	flag.StringVar(&req.Revision, "revision", "", "branch, tag or commit (default main)")
	flag.StringVar(&req.File, "file", "", "file path inside the repository")
	flag.StringVar(&req.Dest, "dest", "", "destination path")
	flag.StringVar(&req.SHA256, "sha256", "", "optional pinned SHA-256 to verify")
	flag.Int64Var(&req.MaxBytes, "max-bytes", 0, "optional size limit in bytes")
	flag.BoolVar(&req.Offline, "offline", false, "only use the cache; never download")
	flag.Parse()
	if req.Repo == "" || req.File == "" || req.Dest == "" {
		fmt.Fprintln(os.Stderr, "usage: script/fetch -repo org/name -file PATH -dest PATH [-revision REV] [-sha256 HEX] [-max-bytes N] [-offline]")
		flag.PrintDefaults()
		os.Exit(2)
	}
	res, err := modelfetch.Fetch(context.Background(), req)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Fprintln(os.Stderr, res.Describe())
}
