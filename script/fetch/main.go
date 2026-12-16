// Command fetch downloads one or more Hugging Face files through the shared
// cache and mirror resolver (hfcache) and publishes them at -dest.
//
// From the repo root:
//
//	go run ./script/fetch -repo Qwen/Qwen3-0.6B-GGUF \
//	    -file Qwen3-0.6B-Q8_0.gguf -dest .local/qwen3.gguf
//	HF_ENDPOINT=https://hf-mirror.com go run ./script/fetch ...
//
// Several files of the same repository and revision are downloaded through one
// resolver call, so hfcache's per-file concurrency applies:
//
//	go run ./script/fetch -repo Org/Model -files config.json,model-00001.gguf \
//	    -dests .local/config.json,.local/model-00001.gguf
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
	"strings"

	"github.com/tingly-dev/tingly-infer/internal/modelfetch"
)

// commaFlag collects values from a repeatable flag and splits each value on
// commas, so both "-file a -file b" and "-files a,b" work.
type commaFlag []string

func (c *commaFlag) String() string { return strings.Join(*c, ",") }

func (c *commaFlag) Set(v string) error {
	for _, part := range strings.Split(v, ",") {
		if part != "" {
			*c = append(*c, part)
		}
	}
	return nil
}

func main() {
	var (
		repo, revision string
		sha256         commaFlag
		maxBytes       commaFlag
		offline        bool
		files          commaFlag
		dests          commaFlag
	)
	flag.StringVar(&repo, "repo", "", "Hugging Face repository (org/name)")
	flag.StringVar(&revision, "revision", "", "branch, tag or commit (default main)")
	flag.Var(&files, "file", "file path inside the repository (repeatable)")
	flag.Var(&files, "files", "comma-separated file paths inside the repository")
	flag.Var(&dests, "dest", "destination path, one per -file (repeatable)")
	flag.Var(&dests, "dests", "comma-separated destination paths, one per -files entry")
	flag.Var(&sha256, "sha256", "optional pinned SHA-256 (one for all files, or one per file)")
	flag.Var(&maxBytes, "max-bytes", "optional size limit in bytes (one for all files, or one per file)")
	flag.BoolVar(&offline, "offline", false, "only use the cache; never download")
	flag.Parse()
	if repo == "" || len(files) == 0 || len(files) != len(dests) {
		fmt.Fprintln(os.Stderr, "usage: script/fetch -repo org/name -file PATH -dest PATH [-file PATH -dest PATH ...] [-revision REV] [-sha256 HEX] [-max-bytes N] [-offline]")
		flag.PrintDefaults()
		os.Exit(2)
	}
	// HF_HUB_OFFLINE is offline for hfcache too; per-file fallback below needs
	// to see it, not just the flag.
	offline = offline || envOffline()

	reqs := make([]modelfetch.Request, len(files))
	for i := range files {
		req := modelfetch.Request{
			Repo: repo, Revision: revision, File: files[i], Dest: dests[i], Offline: offline,
		}
		var ok bool
		if req.SHA256, ok = oneFor(sha256, i, len(files), "-sha256"); !ok {
			os.Exit(2)
		}
		if req.MaxBytes, ok = int64For(maxBytes, i, len(files), "-max-bytes"); !ok {
			os.Exit(2)
		}
		reqs[i] = req
	}

	ctx := context.Background()
	// Offline has nothing to overlap, and a batch would fail files the cache
	// does hold when a sibling is missing. Fetch each file so cached members
	// are still published.
	if len(reqs) == 1 || offline {
		for _, req := range reqs {
			res, err := modelfetch.Fetch(ctx, req)
			if err != nil {
				log.Fatal(err)
			}
			fmt.Fprintln(os.Stderr, res.Describe())
		}
		return
	}
	results, err := modelfetch.FetchMany(ctx, reqs, nil)
	if err != nil {
		log.Fatal(err)
	}
	for _, res := range results {
		fmt.Fprintln(os.Stderr, res.Describe())
	}
}

// oneFor picks the value for file i: none, a shared single value, or one per
// file. It reports false after explaining a mismatched count.
func oneFor(values []string, i, n int, name string) (string, bool) {
	switch {
	case len(values) == 0:
		return "", true
	case len(values) == 1:
		return values[0], true
	case len(values) == n:
		return values[i], true
	}
	fmt.Fprintf(os.Stderr, "%s needs 1 value or %d, got %d\n", name, n, len(values))
	return "", false
}

// int64For is oneFor for integer flags.
func int64For(values []string, i, n int, name string) (int64, bool) {
	raw, ok := oneFor(values, i, n, name)
	if !ok || raw == "" {
		return 0, ok
	}
	var v int64
	if _, err := fmt.Sscan(raw, &v); err != nil {
		fmt.Fprintf(os.Stderr, "%s: %q is not a number\n", name, raw)
		return 0, false
	}
	return v, true
}

// envOffline reports the same HF_HUB_OFFLINE values hfcache accepts.
func envOffline() bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv("HF_HUB_OFFLINE"))) {
	case "1", "true", "yes":
		return true
	}
	return false
}
