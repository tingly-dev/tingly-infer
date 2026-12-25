package model

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	tpl "github.com/tingly-dev/tingly-infer/internal/template"
	"github.com/tingly-dev/tingly-infer/limitread"
	"github.com/tingly-dev/tingly-infer/mlx/graph"
	"github.com/tingly-dev/tingly-infer/mlx/plan"
	"github.com/tingly-dev/tingly-infer/tokenizer"
)

// MLXFiles are the non-weight files of an MLX (Hugging Face safetensors)
// model directory that shape its behaviour. Together with the model*.safetensors
// shards they form the directory identity: a change to any of them changes the
// digest, so a cold start cannot silently pick up a different tokenizer or
// template than the one registered.
var MLXFiles = []string{"config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"}

// ErrMLXPinned reports strict digest admission for an MLX directory. The
// built-in checkpoint table pins GGUF files; MLX directories are pinned per
// file by the setup catalog instead.
var ErrMLXPinned = errors.New("pinned-only admission covers GGUF checkpoints; MLX directories are verified per file by setup")

// MLX is the MLX-specific part of a resolved model directory: the normalized
// graph plan and the end-of-generation token ids declared by the checkpoint.
// Spec.MLX is nil for GGUF checkpoints. It is shared read-only between copies
// of a Spec.
type MLX struct {
	Plan *plan.Plan
	// EOG lists the token ids that end a generation besides the template's
	// own stop markers: the tokenizer EOS and every eos_token_id declared by
	// config.json or generation_config.json.
	EOG []int
}

// ResolveMLX describes an MLX model directory without loading weights or a
// native library. It derives the graph plan from config.json and the
// safetensors headers, builds the Go tokenizer from tokenizer.json, selects
// the chat template the same way as for GGUF (structured Go templates for
// known Qwen/SmolLM formats, sandboxed Jinja otherwise) and hashes every file
// that shapes the model into one composite digest.
func ResolveMLX(dir string, pinnedOnly bool, o ResolveOptions) (Spec, error) {
	if pinnedOnly {
		return Spec{}, ErrMLXPinned
	}
	timer := newDigestTimer(o.Trace)
	abs, err := filepath.Abs(dir)
	if err != nil {
		return Spec{}, err
	}
	st, err := os.Stat(abs)
	if err != nil {
		return Spec{}, err
	}
	if !st.IsDir() {
		return Spec{}, fmt.Errorf("MLX model path must be a directory with config.json and model*.safetensors: %s", dir)
	}
	p, err := plan.Load(abs)
	if err != nil {
		return Spec{}, fmt.Errorf("MLX plan: %w", err)
	}
	timer.stage("plan")
	sum, err := mlxDigest(abs, o.Cache)
	if err != nil {
		return Spec{}, err
	}
	timer.stage("digest")
	tok, err := tokenizer.LoadJSON(abs)
	if err != nil {
		return Spec{}, err
	}
	if reason := tok.PreTokenizerDecline(); reason != "" {
		return Spec{}, fmt.Errorf("MLX tokenizer is not supported by the Go tokenizer: %s", reason)
	}
	if p.Dims.Vocab > 0 && tok.Size() > p.Dims.Vocab {
		return Spec{}, fmt.Errorf("tokenizer size %d exceeds embedding vocabulary %d", tok.Size(), p.Dims.Vocab)
	}
	timer.stage("tokenizer")
	arch := string(p.Architecture.Family)
	pre := tok.PreTokenizerName()
	// tpl.Discover reads a template override first, then an embedded text.
	// tokenizer.LoadJSON already read chat_template.jinja's sibling
	// tokenizer_config.json; a chat_template.jinja file wins like in mlx-lm.
	embedded := tok.ChatTemplate()
	if b, err := limitread.File(filepath.Join(abs, "chat_template.jinja"), 4<<20); err == nil && strings.TrimSpace(string(b)) != "" {
		embedded = string(b)
	}
	if strings.TrimSpace(embedded) == "" && o.Template == (tpl.Options{}) {
		return Spec{}, errors.New("MLX model has no chat template (chat_template.jinja or tokenizer_config.json:chat_template)")
	}
	src, err := tpl.Discover("", embedded, o.Template)
	if err != nil {
		return Spec{}, err
	}
	if src.Native() || src.Kind == "llama" {
		return Spec{}, errors.New("llama.cpp built-in chat templates need the llama backend")
	}
	structured := (arch == "llama" && pre == "smollm") || isQwen(arch, pre)
	tmpl, program, err := tpl.Select(src, tok, structured)
	if err != nil {
		return Spec{}, err
	}
	timer.stage("template")

	var m Spec
	m.Tokens, m.Format, m.Program = tok, tmpl, program
	m.TemplateSource, m.TemplateSHA = src.Kind, src.Digest()
	if src.Kind == "gguf" {
		// The embedded text came from the directory, not a GGUF header.
		m.TemplateSource = "mlx"
	}
	if program != nil {
		m.Template, m.Renderer = program.Renderer, program.Renderer
	} else {
		m.Template, m.Renderer = tmpl.Name(), "goinfer"
	}
	m.Name = mlxName(abs)
	m.Architecture = arch
	m.Context = p.Dims.MaxPosition
	if m.Context <= 0 {
		m.Context = DefaultContext
	}
	m.Tokenizer = strings.ToLower(p.Tokenizer.ModelType)
	m.PreTokenizer = pre
	m.Quantization = mlxQuantization(p.Quantization)
	m.KV = KVGeometry{Blocks: uint64(p.Dims.Layers), KVHeads: uint64(p.Dims.KVHeads), KeyLength: uint64(p.Dims.HeadDim), ValueLength: uint64(p.Dims.HeadDim)}
	m.SHA256 = sum
	m.Identity = identityOf(sum, Component{})
	m.ID = mlxID(m.Name, arch, sum)
	if err := selectAdapter(&m); err != nil {
		return Spec{}, err
	}
	// The MLX backend always tokenizes and renders in Go; the GGUF rules that
	// route a checkpoint to llama.cpp do not apply to it.
	m.LlamaOnly, m.NativeTokenizer = false, false
	if m.Program != nil && m.Adapter == "generic" {
		// A Jinja-rendered checkpoint keeps text chat; tools need a template
		// the structured renderer understands.
		m.Tools = false
	}
	eog, err := mlxEOG(abs, tok)
	if err != nil {
		return Spec{}, err
	}
	m.MLX = &MLX{Plan: p, EOG: eog}
	return m, nil
}

// mlxDigest hashes every identity file and safetensors shard and combines the
// per-file digests with their names. The digest cache, when trusted for the
// directory, skips rehashing unchanged weights on a cold start.
func mlxDigest(dir string, cache *DigestCache) (string, error) {
	shards, err := graph.Shards(dir)
	if err != nil {
		return "", err
	}
	names := make([]string, 0, len(MLXFiles)+len(shards))
	for _, name := range MLXFiles {
		if _, err := os.Stat(filepath.Join(dir, name)); err == nil {
			names = append(names, name)
		} else if !errors.Is(err, os.ErrNotExist) {
			return "", err
		}
	}
	for _, s := range shards {
		names = append(names, filepath.Base(s))
	}
	slices.Sort(names)
	h := sha256.New()
	for _, name := range names {
		sum, err := fileDigest(filepath.Join(dir, name), cache)
		if err != nil {
			return "", err
		}
		fmt.Fprintf(h, "%s\x00%s\n", name, sum)
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func fileDigest(path string, cache *DigestCache) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return "", err
	}
	if !st.Mode().IsRegular() {
		return "", fmt.Errorf("expected a regular file: %s", path)
	}
	if sum, ok := cache.Lookup(path, st); ok {
		return sum, nil
	}
	sum, err := HashStream(f, nil)
	if err != nil {
		return "", err
	}
	cache.Store(path, st, sum)
	return sum, nil
}

// mlxEOG collects the checkpoint's end-of-generation ids. A Jinja-rendered
// model has no Go template stop markers, so these ids are what ends its turn.
func mlxEOG(dir string, tok *tokenizer.Tokenizer) ([]int, error) {
	var ids []int
	add := func(id int) {
		if id >= 0 && id < tok.Size() && !slices.Contains(ids, id) {
			ids = append(ids, id)
		}
	}
	add(tok.Special().EOS)
	for _, name := range []string{"config.json", "generation_config.json"} {
		b, err := limitread.File(filepath.Join(dir, name), 8<<20)
		if errors.Is(err, os.ErrNotExist) {
			continue
		}
		if err != nil {
			return nil, err
		}
		var cfg struct {
			EOS json.RawMessage `json:"eos_token_id"`
		}
		if err := json.Unmarshal(b, &cfg); err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		var one int
		var many []int
		switch {
		case len(cfg.EOS) == 0 || string(cfg.EOS) == "null":
		case json.Unmarshal(cfg.EOS, &one) == nil:
			add(one)
		case json.Unmarshal(cfg.EOS, &many) == nil:
			for _, id := range many {
				add(id)
			}
		default:
			return nil, fmt.Errorf("%s: eos_token_id must be an integer or a list of integers", name)
		}
	}
	if len(ids) == 0 {
		return nil, errors.New("MLX model declares no end-of-generation token (tokenizer eos_token or eos_token_id)")
	}
	slices.Sort(ids)
	return ids, nil
}

// mlxName is a display name for a directory. A Hugging Face snapshot directory
// is named by its commit, so use the repository name above it instead.
func mlxName(dir string) string {
	base := filepath.Base(dir)
	if len(base) == 40 && isHex(base) && filepath.Base(filepath.Dir(dir)) == "snapshots" {
		repo := filepath.Base(filepath.Dir(filepath.Dir(dir)))
		if _, name, ok := strings.Cut(strings.TrimPrefix(repo, "models--"), "--"); ok {
			return name
		}
	}
	return base
}

func isHex(s string) bool {
	for _, r := range s {
		if !(r >= '0' && r <= '9' || r >= 'a' && r <= 'f') {
			return false
		}
	}
	return true
}

func mlxID(name, arch, sum string) string {
	slug := strings.Trim(unsafeID.ReplaceAllString(strings.ToLower(name), "-"), "-")
	if slug == "" {
		slug = strings.Trim(unsafeID.ReplaceAllString(strings.ToLower(arch), "-"), "-")
	}
	return "mlx-" + slug[:min(32, len(slug))] + "-" + sum[:24]
}

func mlxQuantization(q plan.Quantization) string {
	if !q.Enabled {
		return "unquantized"
	}
	mode := q.Mode
	if mode == "" {
		mode = "affine"
	}
	return fmt.Sprintf("%s-%dbit-g%d", mode, q.Bits, q.GroupSize)
}
