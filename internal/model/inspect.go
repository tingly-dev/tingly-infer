package model

import (
	"errors"
	"fmt"
	"io"
	"os"
	"regexp"
	"strings"
	"time"

	tpl "github.com/tingly-dev/tingly-infer/internal/template"
	"github.com/tingly-dev/tingly-infer/tokenizer"
	"github.com/townsendmerino/aikit/v2/gguf"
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
	return ResolveConfigured(path, pinnedOnly, nil, ResolveOptions{})
}

// ResolveCached may reuse the descriptor of a live endpoint with the exact
// same content. File names, mtimes and public IDs are insufficient for reuse.
func ResolveCached(path string, pinnedOnly bool, live map[string]*Spec) (Spec, error) {
	return ResolveWith(path, pinnedOnly, live, tpl.Options{})
}

func ResolveWith(path string, pinnedOnly bool, live map[string]*Spec, opts tpl.Options) (Spec, error) {
	return ResolveConfigured(path, pinnedOnly, live, ResolveOptions{Template: opts})
}

// ResolveOptions configures one resolution. Zero values keep strict
// verification and build every component on the critical path.
type ResolveOptions struct {
	// Template selects the chat template source, as before.
	Template tpl.Options
	// Cache, when set, reuses whole-file digests of trusted files. Nil hashes
	// every file on every open. Pinned-only resolution ignores it: accepting
	// only cataloged content requires reading every byte.
	Cache *DigestCache
	// Trace, when set, receives the duration of every resolve stage.
	Trace Trace
}

// ResolveConfigured resolves a checkpoint, hashing its full content while the
// header, tokenizer and template are parsed from the already-read prefix. The
// digest still covers every byte, so strict verification is unchanged; only
// the order of the work changes. A live descriptor cannot short-circuit until
// the digest is known, so that path keeps the sequential shape.
func ResolveConfigured(path string, pinnedOnly bool, live map[string]*Spec, o ResolveOptions) (Spec, error) {
	f, err := os.Open(path)
	if err != nil {
		return Spec{}, err
	}
	defer f.Close()
	timer := newDigestTimer(o.Trace)
	st, err := f.Stat()
	if err != nil {
		return Spec{}, err
	}
	if !st.Mode().IsRegular() {
		return Spec{}, fmt.Errorf("expected a regular GGUF file: %s", path)
	}
	timer.stage("stat")
	header := make([]byte, min(st.Size(), maxHeader))
	if _, err = io.ReadFull(f, header); err != nil {
		return Spec{}, err
	}
	timer.stage("header")

	type digests struct {
		sum    string
		cached bool
		dur    time.Duration
		err    error
	}
	stop := make(chan struct{})
	digested := make(chan digests, 1)
	// Pinned admission promises that only cataloged content loads, and a
	// cached digest is not proof of the bytes. Hash every byte in that mode.
	cache := o.Cache
	if pinnedOnly {
		cache = nil
	}
	go func() {
		if sum, ok := cache.Lookup(path, st); ok {
			digested <- digests{sum: sum, cached: true}
			return
		}
		started := time.Now()
		sum, err := hashStream(f, header, stop)
		if err == nil {
			cache.Store(path, st, sum)
		}
		digested <- digests{sum: sum, dur: time.Since(started), err: err}
	}()

	var core Spec
	var coreErr error
	parallel := len(live) == 0
	if parallel {
		core, coreErr = parseHeader(header, path, o.Template, timer)
		if coreErr != nil {
			// The digest cannot change the outcome; stop reading the rest of
			// the file instead of waiting for a multi-gigabyte hash.
			close(stop)
		}
	}
	d := <-digested
	if parallel && coreErr != nil && d.err != nil && !errors.Is(d.err, errDigestStop) {
		return Spec{}, d.err
	}
	timer.emit(Stage{Name: "digest", Duration: d.dur, Cached: d.cached})
	if d.err != nil {
		if errors.Is(d.err, errDigestStop) {
			return Spec{}, withSum(coreErr, d.sum)
		}
		return Spec{}, d.err
	}
	sum := d.sum
	if parallel && coreErr != nil {
		return Spec{}, withSum(coreErr, sum)
	}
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
		embedded := ""
		if m.Tokens != nil {
			embedded = m.Tokens.ChatTemplate()
		} else {
			embedded = templateMetadata(header)
		}
		src, err := tpl.Discover(path, embedded, o.Template)
		if err != nil {
			return Spec{}, err
		}
		if src.Digest() == m.TemplateSHA {
			return *m, nil
		}
	}
	if !parallel {
		core, coreErr = parseHeader(header, path, o.Template, timer)
		if coreErr != nil {
			return Spec{}, fmt.Errorf("GGUF SHA-256 %s: %w", sum, coreErr)
		}
	}
	if err := finishSpec(&core, sum); err != nil {
		return Spec{}, fmt.Errorf("GGUF SHA-256 %s: %w", sum, err)
	}
	return core, nil
}

// withSum adds the content digest to a parse error when it is already known,
// matching the historic error prefix. A digest cancelled because parsing
// already failed leaves the error unprefixed and is reported as-is.
func withSum(err error, sum string) error {
	if err == nil || sum == "" {
		return err
	}
	return fmt.Errorf("GGUF SHA-256 %s: %w", sum, err)
}

// templateMetadata reads the embedded chat template without building the
// tokenizer. It is used only when a live descriptor carries no tokenizer.
func templateMetadata(header []byte) string {
	g, err := gguf.OpenGGUFBytes(header)
	if err != nil {
		return ""
	}
	defer g.Close()
	s, _ := g.Str("tokenizer.chat_template")
	return s
}

func parse(header []byte, sum string) (Spec, error) {
	return parseWith(header, sum, "", tpl.Options{})
}

func parseWith(header []byte, sum, path string, opts tpl.Options) (Spec, error) {
	return parseWithTrace(header, sum, path, opts, nil)
}

func parseWithTrace(header []byte, sum, path string, opts tpl.Options, timer *digestTimer) (Spec, error) {
	m, err := parseHeader(header, path, opts, timer)
	if err != nil {
		return Spec{}, err
	}
	if err := finishSpec(&m, sum); err != nil {
		return Spec{}, err
	}
	return m, nil
}

// finishSpec fills the content-derived identity and selects the adapter. It
// runs after the digest is known because the adapter evidence includes the
// pinned catalog entry.
func finishSpec(m *Spec, sum string) error {
	m.SHA256 = sum
	m.Identity = identityOf(sum, Component{})
	m.ID, m.Pinned = identity(sum, m.Name, m.Architecture)
	return selectAdapter(m)
}

// parseHeader validates the metadata and selects the tokenizer and template
// without touching the digest. It runs concurrently with the streaming
// digest, so its stages are what overlaps the hash on a cold start.
func parseHeader(header []byte, path string, opts tpl.Options, timer *digestTimer) (Spec, error) {
	stage := func(string) {}
	if timer != nil {
		stage = timer.stage
	}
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
	stage("gguf")
	embeddingOnly := embedding && !decoder
	// Discover the template before building the tokenizer: a llama.cpp
	// built-in renderer is executed natively and Select never reads the Go
	// vocabulary for it, so the tokenizer is skipped here and attached at
	// load time instead. This keeps -inspect and catalog registration from
	// building a vocabulary they do not use.
	embedded, _ := g.Str("tokenizer.chat_template")
	var tok *tokenizer.Tokenizer
	var m Spec
	if embeddingOnly {
		// Encoder-only checkpoints have no decoder graph and usually no chat
		// template. They are usable through the separate embedding path only.
		m.TemplateSource, m.TemplateSHA, m.Renderer = "embedding", tpl.Source{Kind: "embedding"}.Digest(), "embedding"
	} else {
		src, err := tpl.Discover(path, embedded, opts)
		if err != nil {
			return Spec{}, err
		}
		pre, _ := g.Str("tokenizer.ggml.pre")
		structured := arch == "inkling2_loop" || (arch == "llama" && pre == "smollm") || isQwen(arch, pre)
		if !src.Native() {
			tok, err = tokenizer.LoadGGUFBytes(header)
			if err != nil {
				return Spec{}, err
			}
			// Some exports pad the embedding rows above the tokenizer vocabulary.
			if tok.Size() > dims[1] {
				return Spec{}, fmt.Errorf("tokenizer size %d exceeds embedding vocabulary %d", tok.Size(), dims[1])
			}
		}
		stage("tokenizer")
		tmpl, program, err := tpl.Select(src, tok, structured)
		if err != nil {
			return Spec{}, err
		}
		stage("template")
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
	var fileSize uint64
	if st, err := os.Stat(path); err == nil && path != "" {
		fileSize = uint64(st.Size())
	}
	m.Weights, _ = ReadWeights(header, fileSize, arch)
	m.Name, m.Architecture, m.Context = name, arch, int(limit)
	m.Tokenizer, _ = g.Str("tokenizer.ggml.model")
	m.PreTokenizer, _ = g.Str("tokenizer.ggml.pre")
	m.FileType, _ = g.Uint("general.file_type")
	m.Quantization = quantization(g)
	m.Hadamard, _ = g.Uint("prism.hadamard.version")
	m.Experts, _ = g.Uint(arch + ".expert_count")
	m.ExpertsUsed, _ = g.Uint(arch + ".expert_used_count")
	m.Tokens = tok
	m.Embedding, m.EmbeddingOnly = embedding, embeddingOnly
	if embedding {
		m.Pooling, m.EmbeddingDim = pooling, int(embedDim)
	}
	return m, nil
}

// AttachTokens builds the Go tokenizer of a decoder checkpoint when the
// template did not require it at resolve time. Generation still decodes output
// through this tokenizer, so every backend calls it before loading weights.
// It is a no-op when the descriptor already holds a tokenizer or is
// encoder-only.
func AttachTokens(path string, m *Spec) error {
	if m == nil || m.Tokens != nil || m.EmbeddingOnly {
		return nil
	}
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return err
	}
	header := make([]byte, min(st.Size(), maxHeader))
	if _, err := io.ReadFull(f, header); err != nil {
		return err
	}
	tok, err := tokenizer.LoadGGUFBytes(header)
	if err != nil {
		return err
	}
	// Resolve skipped this validation together with the tokenizer build; the
	// vocabulary must still fit the embedding table before generation uses it.
	g, err := gguf.OpenGGUFBytes(header)
	if err != nil {
		return err
	}
	defer g.Close()
	if dims, _ := g.Dims("token_embd.weight"); len(dims) == 2 && tok.Size() > dims[1] {
		return fmt.Errorf("tokenizer size %d exceeds embedding vocabulary %d", tok.Size(), dims[1])
	}
	m.Tokens = tok
	return nil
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
