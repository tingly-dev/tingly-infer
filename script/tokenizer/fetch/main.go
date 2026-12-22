// Command fetch downloads the pinned tokenizer-only Hugging Face files listed
// in internal/model/testdata/tokenizer/assets.json into the shared HF hub
// cache. It never downloads model weights.
//
// The cache, endpoint, offline behavior and tokens are the ones hfcache
// already supports: HF_HUB_CACHE / HF_HOME/hub / XDG_CACHE_HOME /
// ~/.cache/huggingface/hub, HF_ENDPOINT (mirrors), HF_HUB_OFFLINE=1, HF_TOKEN.
// After resolving each target it verifies every file's SHA-256 against the
// manifest, so a stale or corrupted cache entry fails loudly.
//
// Usage:
//
//	CGO_ENABLED=0 go run ./script/tokenizer/fetch
//	CGO_ENABLED=0 go run ./script/tokenizer/fetch -model qwen3-8b
//	CGO_ENABLED=0 go run ./script/tokenizer/fetch -list
package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/tingly-dev/tingly-infer/hfcache"
)

const (
	defaultManifest = "internal/model/testdata/tokenizer/assets.json"
	// maxTokenizerFileBytes is far above the largest tokenizer.json in the
	// manifest (~33 MiB) and far below any model weight shard.
	maxTokenizerFileBytes = 64 << 20
)

type manifest struct {
	Schema      int      `json:"schema"`
	Description string   `json:"description"`
	Targets     []target `json:"targets"`
}

type target struct {
	Model    string            `json:"model"`
	Ref      string            `json:"ref"`
	Repo     string            `json:"repo"`
	Revision string            `json:"revision"`
	Files    map[string]string `json:"files"`
	Covers   []cover           `json:"covers"`
	Notes    string            `json:"notes"`
}

type cover struct {
	Repo     string `json:"repo"`
	Revision string `json:"revision"`
	Note     string `json:"note"`
}

func loadManifest(path string) (*manifest, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var m manifest
	if err := json.Unmarshal(raw, &m); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if err := validateManifest(&m); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return &m, nil
}

func isHex(s string, n int) bool {
	if len(s) != n {
		return false
	}
	for _, r := range s {
		if !(r >= '0' && r <= '9' || r >= 'a' && r <= 'f') {
			return false
		}
	}
	return true
}

func safeFile(name string) bool {
	if name == "" || name == "." || name == ".." || strings.ContainsAny(name, "/\\\x00") {
		return false
	}
	return true
}

// tokenizerFiles is the allowlist of small tokenizer-side files a manifest may
// request. Anything else (model.onnx, .pt/.pth, .h5, .msgpack, ...) is refused
// so the fetch command cannot download model weights.
var tokenizerFiles = map[string]bool{
	"tokenizer.json":          true,
	"tokenizer_config.json":   true,
	"chat_template.jinja":     true,
	"chat_template.json":      true,
	"special_tokens_map.json": true,
	"added_tokens.json":       true,
	"tokenizer.model":         true,
	"vocab.json":              true,
	"merges.txt":              true,
}

func validRepo(repo string) bool {
	parts := strings.Split(repo, "/")
	return len(parts) == 2 && parts[0] != "" && parts[1] != "" && !strings.ContainsAny(repo, " \t\r\n")
}

func validateManifest(m *manifest) error {
	if m.Schema != 1 {
		return fmt.Errorf("unsupported manifest schema %d", m.Schema)
	}
	if len(m.Targets) == 0 {
		return errors.New("manifest has no targets")
	}
	seenModel := map[string]bool{}
	seenRef := map[string]bool{}
	for _, t := range m.Targets {
		if t.Model == "" || t.Ref == "" {
			return errors.New("target is missing model or ref")
		}
		if seenModel[t.Model] {
			return fmt.Errorf("duplicate model %q", t.Model)
		}
		if seenRef[t.Ref] {
			return fmt.Errorf("duplicate reference %q", t.Ref)
		}
		seenModel[t.Model], seenRef[t.Ref] = true, true
		if !validRepo(t.Repo) {
			return fmt.Errorf("%s: invalid repo %q", t.Model, t.Repo)
		}
		if !isHex(t.Revision, 40) {
			return fmt.Errorf("%s: revision %q is not a 40-character commit SHA", t.Model, t.Revision)
		}
		if len(t.Files) == 0 {
			return fmt.Errorf("%s: no tokenizer files listed", t.Model)
		}
		if t.Files["tokenizer_config.json"] == "" {
			return fmt.Errorf("%s: manifest must pin tokenizer_config.json", t.Model)
		}
		tokenizerJSON, tokenizerModel := t.Files["tokenizer.json"], t.Files["tokenizer.model"]
		if (tokenizerJSON == "") == (tokenizerModel == "") {
			return fmt.Errorf("%s: manifest must pin exactly one of tokenizer.json or tokenizer.model", t.Model)
		}
		for name, sum := range t.Files {
			if !safeFile(name) {
				return fmt.Errorf("%s: unsafe file name %q", t.Model, name)
			}
			if !tokenizerFiles[name] {
				return fmt.Errorf("%s: file %q is not an allowed tokenizer file", t.Model, name)
			}
			if !isHex(sum, 64) {
				return fmt.Errorf("%s: file %s has invalid sha256 %q", t.Model, name, sum)
			}
		}
		for _, c := range t.Covers {
			if !validRepo(c.Repo) || !isHex(c.Revision, 40) {
				return fmt.Errorf("%s: invalid cover %q@%q", t.Model, c.Repo, c.Revision)
			}
		}
	}
	return nil
}

func selectTargets(m *manifest, model string) ([]target, error) {
	if model == "" {
		return m.Targets, nil
	}
	for _, t := range m.Targets {
		if t.Model == model {
			return []target{t}, nil
		}
	}
	names := make([]string, 0, len(m.Targets))
	for _, t := range m.Targets {
		names = append(names, t.Model)
	}
	sort.Strings(names)
	return nil, fmt.Errorf("unknown model %q (have: %s)", model, strings.Join(names, ", "))
}

func sortedFiles(files map[string]string) []string {
	names := make([]string, 0, len(files))
	for name := range files {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

func sha256File(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func verifyTarget(dir string, t target) error {
	for _, name := range sortedFiles(t.Files) {
		got, err := sha256File(filepath.Join(dir, name))
		if err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		want := t.Files[name]
		if got != want {
			return fmt.Errorf("%s: sha256 %s, manifest pins %s", name, got, want)
		}
	}
	return nil
}

// fetchTargets resolves every target through the cache (downloading only the
// listed files if absent) and verifies the pinned digests.
func fetchTargets(ctx context.Context, r *hfcache.Resolver, targets []target, out io.Writer) error {
	for _, t := range targets {
		files := sortedFiles(t.Files)
		res, err := r.Download(ctx, t.Repo, t.Revision, files)
		if err != nil {
			return fmt.Errorf("%s: %w", t.Model, err)
		}
		if err := verifyTarget(res.Dir, t); err != nil {
			return fmt.Errorf("%s (%s): %w", t.Model, res.Dir, err)
		}
		fmt.Fprintf(out, "%s: %s\n  repo=%s revision=%s source=%s files=%s downloaded=%d B\n",
			t.Model, res.Dir, t.Repo, res.Revision, res.Source, strings.Join(files, ","), res.Bytes)
	}
	return nil
}

func printTargets(w io.Writer, targets []target) {
	for _, t := range targets {
		fmt.Fprintf(w, "%s  %s@%s\n", t.Model, t.Repo, t.Revision)
		fmt.Fprintf(w, "  ref=%s files=%s\n", t.Ref, strings.Join(sortedFiles(t.Files), ","))
		for _, c := range t.Covers {
			fmt.Fprintf(w, "  covers=%s@%s (%s)\n", c.Repo, c.Revision, c.Note)
		}
	}
}

func main() {
	manifestPath := flag.String("manifest", defaultManifest, "tokenizer assets manifest JSON")
	model := flag.String("model", "", "fetch only this model target")
	list := flag.Bool("list", false, "list targets and exit")
	offline := flag.Bool("offline", false, "forbid downloads (also HF_HUB_OFFLINE=1); requires a cached snapshot")
	flag.Parse()

	m, err := loadManifest(*manifestPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, "fetch:", err)
		os.Exit(1)
	}
	targets, err := selectTargets(m, *model)
	if err != nil {
		fmt.Fprintln(os.Stderr, "fetch:", err)
		os.Exit(1)
	}
	if *list {
		printTargets(os.Stdout, targets)
		return
	}
	r, err := hfcache.New(hfcache.Options{Offline: *offline, MaxFileBytes: maxTokenizerFileBytes})
	if err != nil {
		fmt.Fprintln(os.Stderr, "fetch:", err)
		os.Exit(1)
	}
	if err := fetchTargets(context.Background(), r, targets, os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, "fetch:", err)
		os.Exit(1)
	}
}
