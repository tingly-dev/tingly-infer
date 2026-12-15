package model

import (
	"crypto/sha256"
	"fmt"
	"io"
	"os"
	"regexp"
	"strings"

	tpl "github.com/tingly-dev/tingly-infer/internal/template"
	"github.com/townsendmerino/aikit/v2/gguf"
	"github.com/townsendmerino/goinfer/tokenizer"
)

const maxHeader = 32 << 20

var unsafeID = regexp.MustCompile("[^a-z0-9]+")

func identity(sum, name, arch string) (string, bool) {
	entry, pinned := lookup(sum)
	if pinned && entry.ID != "" {
		return entry.ID, true
	}
	slug := strings.Trim(unsafeID.ReplaceAllString(strings.ToLower(name), "-"), "-")
	if slug == "" {
		slug = strings.Trim(unsafeID.ReplaceAllString(strings.ToLower(arch), "-"), "-")
	}
	return "gguf-" + slug[:min(32, len(slug))] + "-" + sum[:24], pinned
}

// Resolve reads a bounded header and streams the remaining bytes into the
// identity digest. It never maps the full weights or executes template code.
func Resolve(path string, pinnedOnly bool) (Spec, error) {
	return ResolveCached(path, pinnedOnly, nil)
}

// ResolveCached may reuse the descriptor of a live endpoint with the exact
// same content. File names, mtimes and public IDs are insufficient for reuse.
func ResolveCached(path string, pinnedOnly bool, live map[string]*Spec) (Spec, error) {
	return ResolveWith(path, pinnedOnly, live, tpl.Options{})
}

func ResolveWith(path string, pinnedOnly bool, live map[string]*Spec, opts tpl.Options) (Spec, error) {
	f, err := os.Open(path)
	if err != nil {
		return Spec{}, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return Spec{}, err
	}
	if !st.Mode().IsRegular() {
		return Spec{}, fmt.Errorf("expected a regular GGUF file: %s", path)
	}
	header := make([]byte, min(st.Size(), maxHeader))
	if _, err = io.ReadFull(f, header); err != nil {
		return Spec{}, err
	}
	h := sha256.New()
	h.Write(header)
	if _, err = io.Copy(h, f); err != nil {
		return Spec{}, err
	}
	sum := fmt.Sprintf("%x", h.Sum(nil))
	if pinnedOnly {
		if _, ok := lookup(sum); !ok {
			return Spec{}, fmt.Errorf("unrecognized GGUF SHA-256 %s", sum)
		}
	}
	if m := live[sum]; m != nil {
		if m.EmbeddingOnly {
			// There is no chat template to rediscover for an encoder-only
			// checkpoint; the digest already proves the content is unchanged.
			return *m, nil
		}
		src, err := tpl.Discover(path, m.Tokens.ChatTemplate(), opts)
		if err != nil {
			return Spec{}, err
		}
		if src.Digest() == m.TemplateSHA {
			return *m, nil
		}
	}
	spec, err := parseWith(header, sum, path, opts)
	if err != nil {
		return Spec{}, fmt.Errorf("GGUF SHA-256 %s: %w", sum, err)
	}
	return spec, nil
}

func parse(header []byte, sum string) (Spec, error) {
	return parseWith(header, sum, "", tpl.Options{})
}

func parseWith(header []byte, sum, path string, opts tpl.Options) (Spec, error) {
	g, err := gguf.OpenGGUFBytes(header)
	if err != nil {
		return Spec{}, fmt.Errorf("invalid GGUF or header exceeds 32 MiB: %w", err)
	}
	defer g.Close()
	if kind, ok := g.Str("general.type"); ok && kind != "model" {
		return Spec{}, fmt.Errorf("expected a model, got %q", kind)
	}
	if shards, _ := g.Uint("split.count"); shards > 1 {
		return Spec{}, fmt.Errorf("split GGUF is unsupported")
	}
	arch, _ := g.Str("general.architecture")
	name, _ := g.Str("general.name")
	limit, _ := g.Uint(arch + ".context_length")
	dims, _ := g.Dims("token_embd.weight")
	poolRaw, hasPool := g.Uint(arch + ".pooling_type")
	pooling, embedding := poolingName(poolRaw, hasPool)
	// Known encoder families can carry attention-normalisation tensors, so the
	// architecture name is stronger evidence than one decoder tensor.
	decoder := !encoderArch(arch) && g.Has("blk.0.attn_norm.weight")
	if len(arch) == 0 || len(arch) > 128 || len(name) > 512 || limit < 128 || limit > 1<<31-1 || len(dims) != 2 || dims[0] < 1 || dims[1] < 1 || !decoder && !embedding {
		return Spec{}, fmt.Errorf("missing or invalid architecture, context length or decoder tensors")
	}
	embedDim, ok := g.Uint(arch + ".embedding_length")
	if !ok || embedDim == 0 || embedDim > 1<<20 {
		embedDim = uint64(dims[0])
	}
	// A pooled vector is n_embd wide. For an embedding model, refuse metadata
	// whose declared width disagrees with the token embedding table instead of
	// returning a vector of an unexpected size at request time.
	if embedding && embedDim != uint64(dims[0]) {
		return Spec{}, fmt.Errorf("embedding length %d does not match token embedding width %d", embedDim, dims[0])
	}
	// The Go tokenizer only covers llama and gpt2 families. An encoder-only
	// embedding checkpoint is tokenized by llama.cpp, so its vocabulary is not
	// loaded here and Spec.Tokens stays nil.
	var tok *tokenizer.Tokenizer
	if !embedding || decoder {
		tok, err = tokenizer.LoadGGUFBytes(header)
		if err != nil {
			return Spec{}, err
		}
		// Some exports pad the embedding rows above the tokenizer vocabulary.
		if tok.Size() > dims[1] {
			return Spec{}, fmt.Errorf("tokenizer size %d exceeds embedding vocabulary %d", tok.Size(), dims[1])
		}
	}
	var m Spec
	if embedding && !decoder {
		// Encoder-only checkpoints have no decoder graph and usually no chat
		// template. They are usable through the separate embedding path only.
		m.TemplateSource, m.TemplateSHA, m.Renderer = "embedding", tpl.Source{Kind: "embedding"}.Digest(), "embedding"
	} else {
		src, err := tpl.Discover(path, tok.ChatTemplate(), opts)
		if err != nil {
			return Spec{}, err
		}
		pre, _ := g.Str("tokenizer.ggml.pre")
		structured := arch == "inkling2_loop" || (arch == "llama" && pre == "smollm") || isQwen(arch, pre)
		tmpl, program, err := tpl.Select(src, tok, structured)
		if err != nil {
			return Spec{}, err
		}
		m.Tokens, m.Format, m.Program = tok, tmpl, program
		m.TemplateSource, m.TemplateSHA = src.Kind, src.Digest()
		if program != nil {
			m.Template, m.Renderer = program.Renderer, program.Renderer
			if program.Builtin != "" {
				m.Template = program.Builtin
			}
		} else {
			m.Template, m.Renderer = tmpl.Name(), "goinfer"
		}
	}
	m.KV = geometry(g, arch)
	m.SHA256 = sum
	m.Identity = identityOf(sum, Component{})
	m.ID, m.Pinned = identity(sum, name, arch)
	m.Name, m.Architecture, m.Context = name, arch, int(limit)
	m.Tokenizer, _ = g.Str("tokenizer.ggml.model")
	m.PreTokenizer, _ = g.Str("tokenizer.ggml.pre")
	m.FileType, _ = g.Uint("general.file_type")
	m.Quantization = quantization(g)
	m.Tokens = tok
	m.Embedding, m.EmbeddingOnly = embedding, embedding && !decoder
	if embedding {
		m.Pooling, m.EmbeddingDim = pooling, int(embedDim)
	}
	if err := selectAdapter(&m); err != nil {
		return Spec{}, err
	}
	return m, nil
}

// encoderArch reports architectures whose graph is an encoder, not a causal
// decoder. llama.cpp's own has_encoder/has_decoder probes do not reliably
// identify the BERT family.
func encoderArch(arch string) bool {
	switch arch {
	case "bert", "nomic-bert", "jina-bert-v2", "roberta", "xlm-roberta", "mpnet", "deberta", "distilbert", "modernbert":
		return true
	}
	return false
}

// poolingName maps GGUF pooling metadata to the sentence-embedding pooling
// modes Infer supports. None and rank are not sentence embeddings.
func poolingName(raw uint64, ok bool) (string, bool) {
	if !ok {
		return "", false
	}
	switch raw {
	case 1:
		return "mean", true
	case 2:
		return "cls", true
	case 3:
		return "last", true
	}
	return "", false
}

// general.file_type describes the predominant encoding, not every tensor.
func quantization(g *gguf.GGUFFile) string {
	n, ok := g.Uint("general.file_type")
	if !ok {
		return "unknown"
	}
	if q := map[uint64]string{0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 32: "BF16"}[n]; q != "" {
		return q
	}
	return fmt.Sprintf("ftype-%d", n)
}

// geometry estimates dense attention storage. For hybrid models this treats
// every block as attention. Unavailable metadata only disables auto planning.
func geometry(g *gguf.GGUFFile, arch string) KVGeometry {
	get := func(key string) uint64 { v, _ := g.Uint(arch + "." + key); return v }
	layers, heads := get("block_count"), get("attention.head_count")
	kv, ok := g.Uint(arch + ".attention.head_count_kv")
	if !ok {
		kv = heads
	}
	if layers == 0 || layers > 65534 || heads == 0 || heads > 65536 || kv == 0 || kv > heads {
		return KVGeometry{Blocks: layers}
	}
	k, v := get("attention.key_length"), get("attention.value_length")
	if k == 0 {
		k = get("embedding_length") / heads
	}
	if v == 0 {
		v = k
	}
	if k == 0 || k > 65536 || v > 65536 {
		return KVGeometry{Blocks: layers}
	}
	return KVGeometry{Blocks: layers, KVHeads: kv, KeyLength: k, ValueLength: v}
}
