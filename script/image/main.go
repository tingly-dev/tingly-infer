// Command image provisions the component files of an image-generation model
// into a predictable local layout, reusing the shared hfcache resolver.
//
//	task image:fetch                                  # SD-Turbo Q8_0 -> .local/image/sd-turbo
//	task image:fetch IMAGE_MODEL=qwen-image-q4-k-m    # opt-in, needs a GPU
//	task image:check                                  # verify sizes and digests offline
//	task image:list                                   # show the pinned models
//
// Each component is pinned by repository, commit, size and SHA-256. Fetch
// checks the local layout first, then the -source paths, then hfcache: the
// standard hub cache (HF_HUB_CACHE, HF_HOME/hub, ~/.cache/huggingface/hub) and
// only then the network, with resume and LFS digest verification. HF_ENDPOINT
// (or IMAGE_ENDPOINT/-endpoint) selects a mirror; HF_TOKEN supplies a token;
// -offline (or HF_HUB_OFFLINE=1) forbids downloads.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"strings"
	"syscall"

	"github.com/tingly-dev/tingly-infer/hfcache"
)

const defaultModelName = "sd-turbo"

func main() {
	modelName := flag.String("model", envOr("IMAGE_MODEL", defaultModelName), "model name (see -list)")
	dir := flag.String("dir", envOr("IMAGE_DIR", ".local/image"), "local layout root")
	source := flag.String("source", os.Getenv("IMAGE_SOURCE"), "local files or directories to reuse, separated by "+string(os.PathListSeparator))
	endpoint := flag.String("endpoint", os.Getenv("IMAGE_ENDPOINT"), "Hugging Face endpoint or mirror (empty uses HF_ENDPOINT)")
	check := flag.Bool("check", false, "verify the local layout and digests without network")
	list := flag.Bool("list", false, "list the pinned models and exit")
	offline := flag.Bool("offline", false, "forbid network access (HF_HUB_OFFLINE=1 also works)")
	flag.Parse()

	if err := validateModels(models); err != nil {
		fatalf("manifest: %v", err)
	}
	if *list {
		listModels(os.Stdout)
		return
	}
	spec, ok := findModel(*modelName)
	if !ok {
		fatalf("unknown image model %q; run with -list to see the pinned models", *modelName)
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	if *check {
		if err := checkModel(ctx, spec, *dir, os.Stdout); err != nil {
			fatalf("%v", err)
		}
		return
	}

	opt := fetchOptions{
		Offline:  *offline || offlineEnv(),
		Sources:  splitPathList(*source),
		Endpoint: *endpoint,
	}
	if err := fetchModel(ctx, spec, *dir, opt, os.Stdout); err != nil {
		if errors.Is(err, context.Canceled) {
			fatalf("interrupted")
		}
		fatalf("%v", err)
	}
}

func listModels(out io.Writer) {
	for _, m := range models {
		tags := []string{"CPU"}
		if m.GPU {
			tags = []string{"GPU"}
		}
		if m.Default {
			tags = append(tags, "default")
		}
		fmt.Fprintf(out, "%s [%s]\n  %s\n", m.Name, strings.Join(tags, ", "), m.Title)
		for _, p := range m.Files {
			fmt.Fprintf(out, "  %-18s %-12s %9s  %s@%s\n",
				p.Name, p.Role, hfcache.HumanBytes(p.Size), p.Repo, shortSHA(p.Revision))
		}
		fmt.Fprintf(out, "  total %s\n", hfcache.HumanBytes(totalBytes(m)))
	}
}

func envOr(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}

func splitPathList(v string) []string {
	if v == "" {
		return nil
	}
	var out []string
	for _, s := range strings.Split(v, string(os.PathListSeparator)) {
		if s != "" {
			out = append(out, s)
		}
	}
	return out
}

func offlineEnv() bool {
	for _, key := range []string{"IMAGE_OFFLINE", "HF_HUB_OFFLINE"} {
		switch strings.ToLower(os.Getenv(key)) {
		case "1", "true", "yes":
			return true
		}
	}
	return false
}

func fatalf(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "image: "+format+"\n", args...)
	os.Exit(1)
}
