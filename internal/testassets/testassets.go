// Package testassets locates the real weights and native runtimes that live
// tests use, so the tests run with no environment variables on a machine that
// ran `tingly-infer setup` (or `task live:fetch`).
//
// Each asset is named by the environment variable the tests have always used
// (TINGLY_QWEN, YZMA_LIB, MLX_GO_MODELS, ...). Getenv resolves it in this
// order:
//
//  1. the environment variable, when set and non-empty;
//  2. for a model: the pinned catalog file, first under the setup install
//     directory (<TINGLY_INFER_DIR|~/.tingly-infer>/models/<name>/<dest>),
//     then in the default Hugging Face hub cache (HF_HUB_CACHE, HF_HOME/hub,
//     XDG_CACHE_HOME/huggingface/hub, ~/.cache/huggingface/hub) at the pinned
//     revision, looked up offline;
//     for a runtime: the repository's managed lib/ tree (task llama:fetch,
//     whisper:fetch, sdcpp:fetch, mlx:fetch), then the setup install
//     directory's lib/ tree, for the host's device profiles (metal before cpu
//     on Apple Silicon);
//  3. otherwise "", and Skip names the catalog model and the exact
//     `tingly-infer setup` command that fetches it.
//
// Nothing is ever downloaded. TINGLY_TEST_ASSETS=env limits resolution to
// explicit environment variables; script/check sets it so `go test ./...` in
// the fast checks stays independent of what this machine has cached.
package testassets

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	goruntime "runtime"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/tingly-dev/tingly-infer/catalog"
	"github.com/tingly-dev/tingly-infer/hfcache"
	"github.com/tingly-dev/tingly-infer/internal/llamapack"
	"github.com/tingly-dev/tingly-infer/internal/mlxpack"
	"github.com/tingly-dev/tingly-infer/internal/sdcpppack"
	"github.com/tingly-dev/tingly-infer/internal/whisperpack"
)

// ModeEnv is the environment variable that selects resolution: "env" uses
// explicit environment variables only; anything else (default) also searches
// the catalog, the HF cache and the managed runtime directories.
const ModeEnv = "TINGLY_TEST_ASSETS"

// Model ties an environment variable to one pinned catalog file.
type Model struct {
	Env     string
	Catalog string
	Role    string
}

// Models maps each live-test model variable to its catalog file. Variables
// without a catalog entry (TINGLY_QWEN_Q4, TINGLY_SMOL_Q4, TINGLY_QWEN35,
// TINGLY_LORA, TINGLY_INKLING, TINGLY_HY_MT, TINGLY_COMPLETION, ...) stay
// env-only; see .design/testing.md.
var Models = []Model{
	{"TINGLY_QWEN", "qwen2.5-0.5b", "weights"},
	{"TINGLY_MODEL", "qwen2.5-0.5b", "weights"},
	{"LLAMART_MODEL", "qwen2.5-0.5b", "weights"},
	{"TINGLY_QWEN3", "qwen3-0.6b", "weights"},
	{"TINGLY_SMOL", "smollm2-135m", "weights"},
	{"TINGLY_EMBED", "bge-small", "weights"},
	{"TINGLY_VLM", "smolvlm-256m", "weights"},
	{"TINGLY_MMPROJ", "smolvlm-256m", "projector"},
	{"TINGLY_AUDIO", "lfm2-audio", "weights"},
	{"TINGLY_AUDIO_MMPROJ", "lfm2-audio", "projector"},
	{"TINGLY_SD_MODEL", "sd-turbo", "diffusion"},
	{"WHISPER_MODEL", "whisper-small", "weights"},
	{"TINGLY_WHISPER_MODEL", "whisper-small", "weights"},
}

// Runtime variables resolved from managed library directories.
const (
	LlamaLib    = "YZMA_LIB"
	LlamaLibAlt = "LLAMA_LIB"
	WhisperLib  = "WHISPER_LIB"
	SDLib       = "TINGLY_SD_LIB"
	MLXLib      = "MLX_LIB"
	MLXModels   = "MLX_GO_MODELS"
	// GGUFFiles is a path list of checkpoints for the gguf parser tests;
	// its default is every catalog GGUF that resolves locally.
	GGUFFiles = "TINGLY_GGUF_FILES"
)

// LiveFetch lists the catalog models `task live:fetch` installs by default;
// keep it in sync with LIVE_MODELS in Taskfile.yml.
var LiveFetch = []string{"qwen2.5-0.5b", "qwen3-0.6b", "smollm2-135m", "bge-small", "smolvlm-256m"}

// MLXCatalog lists the catalog MLX models the MLX live tests read from the
// hub cache; `task live:fetch` installs them on Apple Silicon.
var MLXCatalog = []string{"mlx-qwen2.5-0.5b", "mlx-qwen3-0.6b", "mlx-smollm2-135m"}

// verified memoizes llamapack.Verify, which hashes the runtime files.
var (
	mu       sync.Mutex
	verified = map[string]bool{}
)

// Getenv returns the asset path for key: the environment value when set,
// otherwise the default local asset, otherwise "". It never downloads.
func Getenv(key string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	if envOnly() {
		return ""
	}
	return resolve(key)
}

// First returns the first of names that is set in the environment, otherwise
// the first default asset among them. An explicit variable always beats a
// default, whatever its position.
func First(names ...string) string {
	for _, n := range names {
		if v := os.Getenv(n); v != "" {
			return v
		}
	}
	for _, n := range names {
		if v := Getenv(n); v != "" {
			return v
		}
	}
	return ""
}

func envOnly() bool {
	return strings.EqualFold(strings.TrimSpace(os.Getenv(ModeEnv)), "env")
}

func resolve(key string) string {
	if m, ok := modelFor(key); ok {
		return modelPath(m)
	}
	switch key {
	case LlamaLib, LlamaLibAlt:
		// Either spelling set explicitly beats the managed directory.
		for _, k := range []string{LlamaLib, LlamaLibAlt} {
			if v := os.Getenv(k); v != "" {
				return v
			}
		}
		return llamaDir()
	case WhisperLib:
		return packDir(func(lib, t string) string { return whisperpack.DirAt(lib, t) }, whisperpack.LibraryName)
	case SDLib:
		return packDir(func(lib, t string) string { return sdcpppack.DirAt(lib, t) }, sdcpppack.LibraryName)
	case MLXLib:
		return mlxLib()
	case MLXModels:
		return mlxModels()
	case GGUFFiles:
		return ggufFiles()
	}
	return ""
}

func ggufFiles() string {
	seen := map[string]bool{}
	var out []string
	for _, m := range Models {
		p := modelPath(m)
		if p == "" || seen[p] || !strings.HasSuffix(p, ".gguf") {
			continue
		}
		seen[p] = true
		out = append(out, p)
	}
	return strings.Join(out, string(os.PathListSeparator))
}

func modelFor(key string) (Model, bool) {
	for _, m := range Models {
		if m.Env == key {
			return m, true
		}
	}
	return Model{}, false
}

func catalogFile(name, role string) (catalog.File, bool) {
	cat, err := catalog.Load()
	if err != nil {
		return catalog.File{}, false
	}
	m, ok := cat.Get(name)
	if !ok {
		return catalog.File{}, false
	}
	for _, f := range m.Files {
		if f.Role == role {
			return f, true
		}
	}
	return catalog.File{}, false
}

func modelPath(m Model) string {
	f, ok := catalogFile(m.Catalog, m.Role)
	if !ok {
		return ""
	}
	if root := installRoot(); root != "" && f.Dest != "" {
		p := filepath.Join(root, "models", m.Catalog, f.Dest)
		if sizeMatches(p, f.Size) {
			return p
		}
	}
	return hubFile(f)
}

// hubFile looks up f at its pinned revision in the default hub cache roots
// without touching the network.
func hubFile(f catalog.File) string {
	r, err := hfcache.New(hfcache.Options{Offline: true})
	if err != nil {
		return ""
	}
	res, err := r.Download(context.Background(), f.Repo, f.Revision, []string{f.Path})
	if err != nil {
		return ""
	}
	p := filepath.Join(res.Dir, filepath.FromSlash(f.Path))
	if !sizeMatches(p, f.Size) {
		return ""
	}
	return p
}

func sizeMatches(p string, size int64) bool {
	info, err := os.Stat(p)
	return err == nil && info.Mode().IsRegular() && (size <= 0 || info.Size() == size)
}

func installRoot() string {
	if dir := strings.TrimSpace(os.Getenv("TINGLY_INFER_DIR")); dir != "" {
		return dir
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return ""
	}
	return filepath.Join(home, ".tingly-infer")
}

// RepoRoot returns the tingly-infer repository root above the working
// directory, or "" outside the repository.
func RepoRoot() string {
	dir, err := os.Getwd()
	if err != nil {
		return ""
	}
	for {
		data, err := os.ReadFile(filepath.Join(dir, "go.mod"))
		if err == nil && firstLine(string(data)) == "module github.com/tingly-dev/tingly-infer" {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return ""
		}
		dir = parent
	}
}

func firstLine(s string) string {
	line, _, _ := strings.Cut(s, "\n")
	return strings.TrimSpace(line)
}

// libRoots are the lib/ trees searched for managed runtimes, in order.
func libRoots() []string {
	var out []string
	if root := RepoRoot(); root != "" {
		out = append(out, filepath.Join(root, "lib"))
	}
	if root := installRoot(); root != "" {
		out = append(out, filepath.Join(root, "lib"))
	}
	return out
}

// Profiles returns the device profiles tried on this host, best first. It
// matches the eval and setup defaults: metal then cpu on Apple Silicon, cpu
// then GPU builds elsewhere.
func Profiles() []string {
	switch {
	case goruntime.GOOS == "darwin" && goruntime.GOARCH == "arm64":
		return []string{"metal", "cpu"}
	case goruntime.GOOS == "darwin":
		return []string{"cpu"}
	default:
		return []string{"cpu", "cuda", "amd", "vulkan"}
	}
}

func target(profile string) string {
	return goruntime.GOOS + "-" + goruntime.GOARCH + "-" + profile
}

func llamaDir() string {
	for _, profile := range Profiles() {
		t := target(profile)
		for _, lib := range libRoots() {
			dir := llamapack.DirAt(lib, t)
			if _, err := os.Stat(dir); err != nil {
				continue
			}
			if verifyLlama(dir, t) {
				return dir
			}
		}
	}
	return ""
}

func verifyLlama(dir, target string) bool {
	mu.Lock()
	defer mu.Unlock()
	k := dir + "\x00" + target
	ok, seen := verified[k]
	if !seen {
		ok = llamapack.Verify(dir, target) == nil
		verified[k] = ok
	}
	return ok
}

func packDir(dirAt func(lib, target string) string, libName func(target string) string) string {
	for _, profile := range Profiles() {
		t := target(profile)
		for _, lib := range libRoots() {
			dir := dirAt(lib, t)
			if sizeMatches(filepath.Join(dir, libName(t)), 0) {
				return dir
			}
		}
	}
	return ""
}

func mlxLib() string {
	t := goruntime.GOOS + "-" + goruntime.GOARCH
	if !mlxpack.SupportsTarget(t) {
		return ""
	}
	for _, lib := range libRoots() {
		dir := mlxpack.DirAt(lib, t)
		if mlxpack.Verify(dir) == nil {
			return filepath.Join(dir, "libmlxc.dylib")
		}
	}
	return ""
}

// mlxModels returns the first default hub cache root that holds a pinned
// catalog MLX snapshot, or "" so the MLX tests skip with the fetch hint.
func mlxModels() string {
	cat, err := catalog.Load()
	if err != nil {
		return ""
	}
	for _, root := range hfcache.DefaultCacheDirs() {
		if info, err := os.Stat(root); err != nil || !info.IsDir() {
			continue
		}
		for _, name := range MLXCatalog {
			m, ok := cat.Get(name)
			if !ok || len(m.Files) == 0 {
				continue
			}
			f := m.Files[0]
			snap := filepath.Join(root, "models--"+strings.ReplaceAll(f.Repo, "/", "--"), "snapshots", f.Revision)
			if info, err := os.Stat(snap); err == nil && info.IsDir() {
				return root
			}
		}
	}
	return ""
}

// Hint says how to provide key, or "" for an unknown key.
func Hint(key string) string {
	if m, ok := modelFor(key); ok {
		also := ""
		if slices.Contains(LiveFetch, m.Catalog) {
			also = " (or `task live:fetch`)"
		}
		return fmt.Sprintf("%s: catalog model %s is not installed or in the Hugging Face cache; run `tingly-infer setup --model %s`%s, or set %s", key, m.Catalog, m.Catalog, also, key)
	}
	switch key {
	case LlamaLib, LlamaLibAlt:
		return fmt.Sprintf("%s: no llama.cpp %s runtime under lib/ or ~/.tingly-infer/lib; run `task llama:fetch` (or `tingly-infer setup`), or set %s", key, llamapack.Version, key)
	case WhisperLib:
		return fmt.Sprintf("%s: no whisper.cpp %s runtime under lib/ or ~/.tingly-infer/lib; run `task whisper:fetch`, or set %s", key, whisperpack.Version, key)
	case SDLib:
		return fmt.Sprintf("%s: no stable-diffusion.cpp runtime under lib/ or ~/.tingly-infer/lib; run `task sdcpp:fetch`, or set %s", key, key)
	case MLXLib:
		return fmt.Sprintf("%s: no MLX %s runtime under lib/mlx (Apple Silicon only); run `task mlx:fetch`, or set %s", key, mlxpack.Version, key)
	case MLXModels:
		return fmt.Sprintf("%s: no Hugging Face hub cache with the catalog MLX models; run `task live:fetch`, or set %s", key, key)
	case GGUFFiles:
		return fmt.Sprintf("%s: no catalog GGUF is installed or cached; run `task live:fetch`, or set %s", key, key)
	}
	return ""
}

// keys lists every variable Hint knows, longest first so that a message
// naming TINGLY_QWEN3 does not also match TINGLY_QWEN.
func keys() []string {
	out := []string{LlamaLib, LlamaLibAlt, WhisperLib, SDLib, MLXLib, MLXModels, GGUFFiles}
	for _, m := range Models {
		out = append(out, m.Env)
	}
	return out
}

// Hints returns a hint for every known variable named in msg that is still
// unresolved.
func Hints(msg string) []string {
	var out []string
	for _, key := range keys() {
		if !mentions(msg, key) || Getenv(key) != "" {
			continue
		}
		out = append(out, Hint(key))
	}
	return out
}

// mentions reports whether msg names key as a whole word.
func mentions(msg, key string) bool {
	for i := 0; ; {
		j := strings.Index(msg[i:], key)
		if j < 0 {
			return false
		}
		end := i + j + len(key)
		if end == len(msg) || !isWord(msg[end]) {
			if i+j == 0 || !isWord(msg[i+j-1]) {
				return true
			}
		}
		i = end
	}
}

func isWord(c byte) bool {
	return c == '_' || c >= 'A' && c <= 'Z' || c >= 'a' && c <= 'z' || c >= '0' && c <= '9'
}

// Skip skips tb with the message plus, for every asset variable it names that
// is still missing, how to install it.
func Skip(tb testing.TB, args ...any) {
	tb.Helper()
	tb.Skip(withHints(fmt.Sprint(args...)))
}

// Skipf is Skip with a format.
func Skipf(tb testing.TB, format string, args ...any) {
	tb.Helper()
	tb.Skip(withHints(fmt.Sprintf(format, args...)))
}

func withHints(msg string) string {
	hints := Hints(msg)
	if len(hints) == 0 {
		return msg
	}
	if envOnly() {
		return msg + "\n  " + ModeEnv + "=env: only explicit environment variables are used (script/check sets this); run `task live:test` to use the installed models and runtimes"
	}
	return msg + "\n  " + strings.Join(hints, "\n  ")
}
