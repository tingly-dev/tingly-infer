package mlxplan

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/tingly-dev/tingly-infer/internal/backend/mlxgraph"
	"github.com/tingly-dev/tingly-infer/internal/limitread"
)

// Bounds for untrusted input. Real config files are a few KB and real
// tokenizer_config.json files are a few hundred KB; 8/16 MiB are ceilings,
// not expected sizes. The layer and vocabulary counts size slices and
// downstream buffers before a plan can be rejected: the deepest shipping
// models have <1k layers and the largest tokenizers <300k tokens, so these
// limits are generous while still rejecting an absurd allocation request.
const (
	maxConfigBytes          = 8 << 20
	maxTokenizerConfigBytes = 16 << 20
	maxLayers               = 10_000
	maxVocab                = 10_000_000
)

// Tensor is one safetensors header entry. The plan only needs its dtype and
// shape; reading it is shared with the graph manifest package.
type Tensor = mlxgraph.Tensor

// ReadHeaders reads the model directory's safetensors headers, without tensor
// data.
func ReadHeaders(modelDir string) (map[string]Tensor, error) {
	return mlxgraph.ReadTensors(modelDir)
}

// Load derives the plan for a model directory: config.json, the safetensors
// headers, and the tokenizer files' presence.
func Load(modelDir string) (*Plan, error) {
	b, err := limitread.File(filepath.Join(modelDir, "config.json"), maxConfigBytes)
	if err != nil {
		return nil, err
	}
	headers, err := ReadHeaders(modelDir)
	if err != nil {
		return nil, fmt.Errorf("safetensors: %w", err)
	}
	p, err := Parse(b, headers)
	if err != nil {
		return nil, err
	}
	p.Tokenizer.Template = findTemplate(modelDir)
	if p.Tokenizer.Template == "" {
		p.Audit.Warnings = sortedStrings(append(p.Audit.Warnings,
			"no chat template found (chat_template.jinja or tokenizer_config.json:chat_template)"))
	}
	return p, nil
}

// findTemplate returns the first chat-template source that exists.
func findTemplate(dir string) string {
	if b, err := limitread.File(filepath.Join(dir, "chat_template.jinja"), maxTokenizerConfigBytes); err == nil {
		if strings.TrimSpace(string(b)) != "" {
			return "chat_template.jinja"
		}
	}
	b, err := limitread.File(filepath.Join(dir, "tokenizer_config.json"), maxTokenizerConfigBytes)
	if err != nil {
		return ""
	}
	var cfg struct {
		ChatTemplate json.RawMessage `json:"chat_template"`
	}
	if json.Unmarshal(b, &cfg) != nil || !hasTemplate(cfg.ChatTemplate) {
		return ""
	}
	return "tokenizer_config.json"
}

// hasTemplate reports whether a chat_template value contains a non-empty
// template, including named templates under an object or array.
func hasTemplate(raw json.RawMessage) bool {
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 || string(raw) == "null" {
		return false
	}
	switch raw[0] {
	case '"':
		var s string
		return json.Unmarshal(raw, &s) == nil && strings.TrimSpace(s) != ""
	case '[':
		var list []json.RawMessage
		if json.Unmarshal(raw, &list) != nil {
			return false
		}
		for _, item := range list {
			if hasTemplate(item) {
				return true
			}
		}
		return false
	case '{':
		var obj map[string]json.RawMessage
		if json.Unmarshal(raw, &obj) != nil {
			return false
		}
		for _, item := range obj {
			if hasTemplate(item) {
				return true
			}
		}
		return false
	}
	return false
}

// Parse derives a plan from config.json and safetensors headers. Headers may
// be nil, in which case quantization is read from config.json alone and
// gemma3's tied-embedding bit (which is only visible in the weights) cannot be
// resolved. Load always passes real headers.
//
// Every structural config key must be understood for the detected family. An
// unknown or out-of-family key, an unsupported feature, or a weight that
// disagrees with the config returns an *UnsupportedError listing every
// problem, never a best-effort plan.
func Parse(configJSON []byte, headers map[string]Tensor) (*Plan, error) {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(configJSON, &raw); err != nil {
		return nil, fmt.Errorf("config.json: %w", err)
	}
	fam, info, err := detectFamily(raw)
	if err != nil {
		return nil, err
	}
	r := &reader{family: fam, info: info, raw: raw, consumed: map[string]bool{}}
	r.checkSchema()

	p := &Plan{
		Format: Format,
		Architecture: Architecture{
			Family:    fam,
			ModelType: info.modelType,
			Module:    info.module,
			Class:     info.class,
		},
		Attention: Attention{PartialRotaryFactor: 1},
	}
	r.parseArchitecture(p)
	r.parseDims(p)
	r.parseNorm(p)
	r.parseAttention(p)
	r.parseMLP(p)
	r.parseLayers(p)
	r.parseTokenizer(p)
	p.quant = r.parseQuantization()

	if len(r.problems) > 0 {
		return nil, &UnsupportedError{Family: fam, Problems: r.problems}
	}
	p.Audit = Audit{
		Consumed: sortedKeys(r.consumed),
		Ignored:  sortedStrings(r.ignored),
		Warnings: sortedStrings(dedupe(r.warnings)),
	}
	if err := p.applyWeights(headers); err != nil {
		return nil, err
	}
	p.Audit.Warnings = sortedStrings(p.Audit.Warnings)
	return p, nil
}

// familyInfo is the normalized identity of a supported family.
type familyInfo struct {
	modelType string
	module    string
	class     string
}

var familyInfoByFamily = map[Family]familyInfo{
	Qwen2:    {modelType: "qwen2", module: "qwen2", class: "Qwen2ForCausalLM"},
	Qwen3:    {modelType: "qwen3", module: "qwen3", class: "Qwen3ForCausalLM"},
	Qwen3MoE: {modelType: "qwen3_moe", module: "qwen3_moe", class: "Qwen3MoeForCausalLM"},
	Llama:    {modelType: "llama", module: "llama", class: "LlamaForCausalLM"},
	// mlx-lm remaps mistral to the llama module.
	Mistral: {modelType: "mistral", module: "llama", class: "MistralForCausalLM"},
	// gemma3_text is the text-only Gemma 3 config; the multimodal gemma3
	// wrapper is rejected below.
	Gemma3: {modelType: "gemma3_text", module: "gemma3_text", class: "Gemma3ForCausalLM"},
}

func detectFamily(raw map[string]json.RawMessage) (Family, familyInfo, error) {
	rawType, ok := raw["model_type"]
	if !ok {
		return "", familyInfo{}, &UnsupportedError{Problems: []Problem{{
			Key: "model_type", Reason: "required to pick an architecture",
		}}}
	}
	var modelType string
	if err := json.Unmarshal(rawType, &modelType); err != nil {
		return "", familyInfo{}, &UnsupportedError{Problems: []Problem{{
			Key: "model_type", Value: compactValue(rawType), Reason: "expected a string",
		}}}
	}
	switch modelType {
	case "qwen2":
		return Qwen2, familyInfoByFamily[Qwen2], nil
	case "qwen3":
		return Qwen3, familyInfoByFamily[Qwen3], nil
	case "qwen3_moe":
		return Qwen3MoE, familyInfoByFamily[Qwen3MoE], nil
	case "llama":
		return Llama, familyInfoByFamily[Llama], nil
	case "mistral":
		return Mistral, familyInfoByFamily[Mistral], nil
	case "gemma3_text":
		return Gemma3, familyInfoByFamily[Gemma3], nil
	case "gemma3":
		return "", familyInfo{}, &UnsupportedError{Problems: []Problem{{
			Key: "model_type", Value: compactValue(rawType),
			Reason: "multimodal gemma3 wrapper is unsupported; use a gemma3_text config",
		}}}
	}
	return "", familyInfo{}, &UnsupportedError{Problems: []Problem{{
		Key: "model_type", Value: compactValue(rawType),
		Reason: "unsupported architecture (supported: qwen2, qwen3, qwen3_moe, llama, mistral, gemma3_text)",
	}}}
}

// Config keys the reader consumes for every family.
var commonKeys = set(
	"model_type", "architectures",
	"hidden_size", "num_hidden_layers", "intermediate_size", "num_attention_heads",
	"num_key_value_heads", "head_dim", "rms_norm_eps", "vocab_size",
	"max_position_embeddings", "rope_theta", "rope_scaling", "tie_word_embeddings",
	"attention_dropout", "quantization", "quantization_config",
)

// Family-specific keys, all structural.
var familyKeys = map[Family]map[string]bool{
	Qwen2: set(
		"hidden_act", "attention_bias", "max_window_layers", "sliding_window",
		"use_sliding_window", "rope_traditional",
	),
	Qwen3: set(
		"hidden_act", "attention_bias", "max_window_layers", "sliding_window",
		"use_sliding_window", "rope_parameters",
	),
	Qwen3MoE: set(
		"hidden_act", "attention_bias", "max_window_layers", "sliding_window",
		"use_sliding_window",
		"decoder_sparse_step", "mlp_only_layers", "moe_intermediate_size",
		"norm_topk_prob", "num_experts", "num_experts_per_tok",
		"output_router_logits", "router_aux_loss_coef", "shared_expert_intermediate_size",
	),
	Llama: set(
		"hidden_act", "attention_bias", "mlp_bias", "rope_traditional",
		"layer_types", "sliding_window", "pretraining_tp",
	),
	Mistral: set(
		"hidden_act", "attention_bias", "mlp_bias", "rope_traditional",
		"layer_types", "sliding_window", "pretraining_tp",
	),
	Gemma3: set(
		"hidden_activation", "hidden_act", "attention_bias",
		"attn_logit_softcapping", "final_logit_softcapping", "layer_types",
		"query_pre_attn_scalar", "rope_local_base_freq", "sliding_window",
		"sliding_window_pattern", "_sliding_window_pattern", "use_bidirectional_attention",
	),
}

// Keys that cannot change the graph: run metadata, token ids and sampling
// defaults. They are reported under Audit.Ignored instead of failing.
var ignoredKeys = set(
	"_name_or_path", "_commit_hash", "_attn_implementation", "_experts_implementation",
	"transformers_version", "torch_dtype", "dtype", "initializer_range", "use_cache",
	"bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id", "sep_token_id",
	"cls_token_id", "mask_token_id",
	"output_attentions", "output_hidden_states", "is_encoder_decoder",
	"tie_encoder_decoder", "model_max_length", "tokenizer_class", "auto_map",
	"custom_pipelines", "transformers.js_config", "min_length", "max_length",
	"do_sample", "temperature", "top_p", "top_k", "repetition_penalty",
	"trust_remote_code", "use_return_dict", "output_loading_info",
	"attn_implementation", "torch_compile", "compile",
	// SmolLM2 ships these two transformers.js-era keys. mlx-lm's llama
	// ModelArgs ignores unknown config fields, and rope_traditional defaults to
	// false (interleaved), which is what rope_interleaved=false means.
	"is_llama_config", "rope_interleaved",
)

var knownKeys = func() map[string]bool {
	m := set()
	for k := range commonKeys {
		m[k] = true
	}
	for k := range ignoredKeys {
		m[k] = true
	}
	for _, ks := range familyKeys {
		for k := range ks {
			m[k] = true
		}
	}
	return m
}()

func set(ss ...string) map[string]bool {
	m := make(map[string]bool, len(ss))
	for _, s := range ss {
		m[s] = true
	}
	return m
}

type reader struct {
	family   Family
	info     familyInfo
	raw      map[string]json.RawMessage
	consumed map[string]bool
	ignored  []string
	warnings []string
	problems []Problem
	// layerAttention is resolved by parseSliding (during parseAttention) and
	// consumed by parseLayers once MLP variants are known.
	layerAttention []string
}

func (r *reader) consume(key string) { r.consumed[key] = true }

func (r *reader) problem(key string, raw []byte, format string, args ...any) {
	r.problems = append(r.problems, Problem{Key: key, Value: compactValue(raw), Reason: fmt.Sprintf(format, args...)})
}

func (r *reader) warn(format string, args ...any) {
	r.warnings = append(r.warnings, fmt.Sprintf(format, args...))
}

// checkSchema rejects every key the family does not read.
func (r *reader) checkSchema() {
	for key, raw := range r.raw {
		switch {
		case ignoredKeys[key]:
			r.ignored = append(r.ignored, key)
		case commonKeys[key], familyKeys[r.family][key]:
			// parsed below
		case knownKeys[key]:
			r.problem(key, raw, "config key is not read by family %s", r.family)
		default:
			r.problem(key, raw, "unknown config key")
		}
	}
}

func (r *reader) parseArchitecture(p *Plan) {
	raw, ok := r.raw["architectures"]
	if !ok {
		return
	}
	r.consume("architectures")
	list, err := parseStringList(raw)
	if err != nil {
		r.problem("architectures", raw, "expected an array of strings")
		return
	}
	if len(list) > 0 && !slices.Contains(list, r.info.class) {
		r.problem("architectures", raw, "expected %s for %s", r.info.class, p.Architecture.ModelType)
	}
}

func (r *reader) parseDims(p *Plan) {
	d := &p.Dims
	d.Hidden = r.reqIntValue("hidden_size")
	d.Layers = r.reqIntValue("num_hidden_layers")
	d.Heads = r.reqIntValue("num_attention_heads")
	d.Intermediate = r.reqIntValue("intermediate_size")
	d.Vocab = r.reqIntValue("vocab_size")

	if kv, ok := r.int("num_key_value_heads"); ok {
		d.KVHeads = kv
	} else if _, present := r.raw["num_key_value_heads"]; !present {
		switch r.family {
		case Llama, Mistral:
			d.KVHeads = d.Heads // llama's post_init default
		case Gemma3:
			d.KVHeads = 1 // gemma3_text's dataclass default
		default:
			r.problem("num_key_value_heads", nil, "required by %s", r.family)
		}
	}

	if r.family == Qwen2 {
		// mlx-lm's qwen2 Attention always derives head_dim as
		// hidden_size/num_attention_heads and never reads config.head_dim.
		derived := 0
		if d.Heads > 0 && d.Hidden > 0 {
			if d.Hidden%d.Heads == 0 {
				derived = d.Hidden / d.Heads
			} else {
				r.problem("hidden_size", r.raw["hidden_size"],
					"qwen2 derives head_dim from hidden_size/num_attention_heads, which is not an integer")
			}
		}
		if hd, ok := r.int("head_dim"); ok && hd != derived {
			r.problem("head_dim", r.raw["head_dim"],
				"qwen2 derives head_dim as hidden_size/num_attention_heads (%d)", derived)
		}
		d.HeadDim = derived
	} else if hd, ok := r.int("head_dim"); ok {
		d.HeadDim = hd
	} else if _, present := r.raw["head_dim"]; !present {
		switch r.family {
		case Llama, Mistral:
			if d.Heads > 0 && d.Hidden > 0 && d.Hidden%d.Heads == 0 {
				d.HeadDim = d.Hidden / d.Heads
			} else {
				r.problem("head_dim", nil, "absent and hidden_size/num_attention_heads is not an integer")
			}
		case Qwen3, Qwen3MoE:
			r.problem("head_dim", nil, "required by %s", r.family)
		case Gemma3:
			// gemma3_text's dataclass default; the weight shapes validate it.
			d.HeadDim = 256
		}
	}

	if mp, ok := r.int("max_position_embeddings"); ok {
		d.MaxPosition = mp
	} else if _, present := r.raw["max_position_embeddings"]; !present {
		switch r.family {
		case Qwen2, Gemma3:
			d.MaxPosition = 32768 // both dataclasses default to 32768
		case Qwen3, Qwen3MoE:
			r.problem("max_position_embeddings", nil, "required by %s", r.family)
		}
	}

	tie, tiePresent := r.boolean("tie_word_embeddings")
	switch r.family {
	case Qwen2, Llama, Mistral:
		d.TieEmbeddings = true // dataclass default
		if tiePresent {
			d.TieEmbeddings = tie
		}
	case Qwen3, Qwen3MoE:
		if tiePresent {
			d.TieEmbeddings = tie
		} else {
			r.problem("tie_word_embeddings", nil, "required by %s", r.family)
		}
	case Gemma3:
		// gemma3_text has no config field: ties iff lm_head.weight is absent.
		if tiePresent {
			p.cfgTie = &tie
		}
	}

	r.positive("hidden_size", d.Hidden)
	r.positive("num_hidden_layers", d.Layers)
	if d.Layers < 0 || d.Layers > maxLayers {
		// Bound before any slice is sized by it. A negative or absurd layer
		// count is untrusted metadata, not an allocation request.
		r.problem("num_hidden_layers", r.raw["num_hidden_layers"], "must be in [1, %d]", maxLayers)
		d.Layers = 0
	}
	r.positive("num_attention_heads", d.Heads)
	r.positive("num_key_value_heads", d.KVHeads)
	r.positive("intermediate_size", d.Intermediate)
	r.positive("vocab_size", d.Vocab)
	if d.Vocab > maxVocab {
		// Bound before a tokenizer or embedding table is sized by it.
		r.problem("vocab_size", r.raw["vocab_size"], "must be in [1, %d]", maxVocab)
		d.Vocab = 0
	}
	if d.HeadDim <= 0 {
		if r.present("head_dim") {
			r.problem("head_dim", r.raw["head_dim"], "must be positive")
		}
	}
	if d.HeadDim > 0 {
		if d.HeadDim%2 != 0 {
			r.problem("head_dim", r.raw["head_dim"], "must be even for rotary embeddings")
		}
	}
	if d.KVHeads > 0 && d.Heads > 0 {
		if d.KVHeads > d.Heads {
			r.problem("num_key_value_heads", r.raw["num_key_value_heads"], "exceeds num_attention_heads (%d)", d.Heads)
		} else if d.Heads%d.KVHeads != 0 {
			r.problem("num_key_value_heads", r.raw["num_key_value_heads"], "num_attention_heads %d is not a multiple of it", d.Heads)
		}
	}
	if d.MaxPosition < 0 {
		r.problem("max_position_embeddings", r.raw["max_position_embeddings"], "must not be negative")
	}
}

func (r *reader) positive(key string, v int) {
	if v <= 0 {
		if _, present := r.raw[key]; !present {
			return // already reported by reqInt
		}
		r.problem(key, r.raw[key], "must be positive")
	}
}

func (r *reader) parseNorm(p *Plan) {
	eps, ok := r.float("rms_norm_eps")
	if !ok && !r.present("rms_norm_eps") {
		if r.family == Gemma3 {
			eps = 1e-6 // gemma3_text's dataclass default
		} else {
			r.problem("rms_norm_eps", nil, "required by %s", r.family)
		}
	}
	if eps <= 0 && r.present("rms_norm_eps") {
		r.problem("rms_norm_eps", r.raw["rms_norm_eps"], "must be positive")
	}
	p.Norm = Norm{Type: "rmsnorm", Epsilon: eps}
	if r.family == Gemma3 {
		// gemma3_text uses RMSNorm(1 + weight) and two extra layer norms.
		p.Norm.Type = "rmsnorm_offset"
		p.Norm.PreFeedforward = true
		p.Norm.PostFeedforward = true
	}
}

func (r *reader) parseAttention(p *Plan) {
	a := &p.Attention

	var nested *ropeParameters
	if r.family == Qwen3 {
		// mlx-lm's qwen3 ModelArgs reads the transformers >= 5 nested form;
		// the other initial families do not.
		nested = r.parseRopeParameters()
	}

	theta, thetaOK := r.float("rope_theta")
	if !thetaOK {
		switch {
		case nested != nil && nested.thetaSet:
			theta, thetaOK = nested.theta, true
		case r.present("rope_theta"):
			// invalid value already reported
		default:
			switch r.family {
			case Qwen2, Gemma3:
				theta, thetaOK = 1_000_000, true
			case Llama, Mistral:
				theta, thetaOK = 10_000, true
			case Qwen3, Qwen3MoE:
				r.problem("rope_theta", nil, "required by %s", r.family)
			}
		}
	}
	if thetaOK && theta <= 0 {
		r.problem("rope_theta", r.raw["rope_theta"], "must be positive")
	}
	a.Rope.Theta = theta

	if trad, ok := r.boolean("rope_traditional"); ok {
		a.Rope.Traditional = trad
	}

	scaling := r.parseRopeScaling("rope_scaling", r.raw["rope_scaling"])
	if nested != nil && nested.scaling != nil {
		if scaling != nil && !ropeScalingsEqual(scaling, nested.scaling) {
			r.problem("rope_parameters", r.raw["rope_parameters"],
				"conflicts with rope_scaling %s", formatRopeScaling(scaling))
		} else if scaling == nil {
			scaling = nested.scaling
		}
	}
	if nested != nil && nested.thetaSet && r.present("rope_theta") && thetaOK {
		if topTheta := thetaFromRaw(r.raw["rope_theta"]); topTheta != nested.theta {
			r.problem("rope_parameters.rope_theta", nested.thetaRaw,
				"conflicts with rope_theta %v", topTheta)
		}
	}
	a.Rope.Scaling = scaling
	if r.family == Qwen3MoE && scaling != nil {
		r.problem("rope_scaling", r.raw["rope_scaling"],
			"mlx-lm's qwen3_moe builds plain RoPE and ignores rope_scaling")
	}
	if scaling != nil && scaling.Type == "proportional" {
		a.PartialRotaryFactor = scaling.PartialRotaryFactor
	}

	if r.family == Gemma3 {
		a.Rope.LocalTheta = 10_000 // rope_local_base_freq default
		if v, ok := r.float("rope_local_base_freq"); ok {
			if v <= 0 {
				r.problem("rope_local_base_freq", r.raw["rope_local_base_freq"], "must be positive")
			}
			a.Rope.LocalTheta = v
		}
		a.QueryPreAttnScalar = 256 // dataclass default
		if v, ok := r.float("query_pre_attn_scalar"); ok {
			if v <= 0 {
				r.problem("query_pre_attn_scalar", r.raw["query_pre_attn_scalar"], "must be positive")
			}
			a.QueryPreAttnScalar = v
		}
		a.Scale = math.Pow(a.QueryPreAttnScalar, -0.5)
	} else if p.Dims.HeadDim > 0 {
		a.Scale = math.Pow(float64(p.Dims.HeadDim), -0.5)
	}

	if v, ok := r.float("attention_dropout"); ok && v != 0 {
		r.problem("attention_dropout", r.raw["attention_dropout"], "must be 0 at inference; dropout is unsupported")
	}

	bias, biasPresent := r.boolean("attention_bias")
	switch r.family {
	case Qwen2:
		// mlx-lm's qwen2 Attention hardcodes bias=True for q/k/v and False for o.
		a.QKVBias, a.OBias = true, false
		if biasPresent && !bias {
			r.problem("attention_bias", r.raw["attention_bias"],
				"qwen2 always uses q/k/v bias in the mlx-lm reference")
		}
	case Qwen3, Qwen3MoE:
		a.QKVBias, a.OBias, a.QKNorm = false, false, true
		if biasPresent && bias {
			r.problem("attention_bias", r.raw["attention_bias"], "q/k/v bias is unsupported by %s", r.family)
		}
	case Llama, Mistral:
		a.QKVBias, a.OBias = bias, bias
	case Gemma3:
		a.QKVBias, a.OBias, a.QKNorm = false, false, true
		if biasPresent && bias {
			r.problem("attention_bias", r.raw["attention_bias"], "gemma3 has no attention bias")
		}
	}

	if r.family == Gemma3 {
		if v, ok := r.optionalFloat("attn_logit_softcapping"); ok && v != 0 {
			r.problem("attn_logit_softcapping", r.raw["attn_logit_softcapping"],
				"attention-logit softcapping is not implemented by the mlx-lm gemma3 reference")
		}
		if v, ok := r.optionalFloat("final_logit_softcapping"); ok && v != 0 {
			r.problem("final_logit_softcapping", r.raw["final_logit_softcapping"],
				"final-logit softcapping is not implemented by the mlx-lm gemma3 reference")
		}
		if v, ok := r.boolean("use_bidirectional_attention"); ok && v {
			r.problem("use_bidirectional_attention", r.raw["use_bidirectional_attention"],
				"bidirectional attention is unsupported")
		}
	}

	r.parseSliding(p)
}

// parseSliding resolves every layer's attention variant and the effective
// window. A config's window with no sliding layer is inactive; the audit says
// so instead of silently dropping it.
func (r *reader) parseSliding(p *Plan) {
	n := p.Dims.Layers
	types := make([]string, 0, n)
	switch r.family {
	case Gemma3:
		window := 512 // dataclass default
		if v, present, ok := r.optionalInt("sliding_window"); present && ok {
			window = v
		}
		pattern := 6 // dataclass default
		pat, patOK := r.int("sliding_window_pattern")
		underscore, underscoreOK := r.int("_sliding_window_pattern")
		switch {
		case patOK && underscoreOK && pat != underscore:
			r.problem("_sliding_window_pattern", r.raw["_sliding_window_pattern"],
				"conflicts with sliding_window_pattern %d", pat)
		case patOK:
			pattern = pat
		case underscoreOK:
			pattern = underscore
		}
		if pattern < 1 {
			r.problem("sliding_window_pattern", nil, "must be positive")
			pattern = 6
		}
		p.Attention.SlidingWindowPattern = pattern
		for i := 0; i < n; i++ {
			if (i+1)%pattern != 0 {
				types = append(types, "sliding_attention")
			} else {
				types = append(types, "full_attention")
			}
		}
		if cfgTypes, ok := r.strList("layer_types"); ok {
			if err := checkLayerTypes(cfgTypes, types); err != nil {
				r.problem("layer_types", r.raw["layer_types"], "%v", err)
			}
		}
		if slices.Contains(types, "sliding_attention") {
			if window <= 0 {
				r.problem("sliding_window", r.raw["sliding_window"], "must be positive for sliding layers")
			} else {
				p.Attention.SlidingWindow = window
			}
		}
	case Llama, Mistral:
		cfgTypes, ok := r.strList("layer_types")
		if !ok {
			if r.present("layer_types") {
				cfgTypes = nil // invalid, already reported
			} else {
				cfgTypes = make([]string, n)
				for i := range cfgTypes {
					cfgTypes[i] = "full_attention" // llama's post_init default
				}
			}
		}
		window, windowPresent, windowOK := r.optionalInt("sliding_window")
		if len(cfgTypes) == n {
			if err := checkLayerTypes(cfgTypes, nil); err != nil {
				r.problem("layer_types", r.raw["layer_types"], "%v", err)
			}
		} else if cfgTypes != nil {
			r.problem("layer_types", r.raw["layer_types"], "has %d entries, want %d", len(cfgTypes), n)
			cfgTypes = nil
		}
		types = cfgTypes
		sliding := slices.Contains(types, "sliding_attention")
		if sliding {
			if !windowPresent || !windowOK || window <= 0 {
				r.problem("sliding_window", r.raw["sliding_window"], "required by sliding_attention layers")
			} else {
				p.Attention.SlidingWindow = window
			}
			if !slices.Contains(types, "full_attention") {
				r.problem("layer_types", r.raw["layer_types"],
					"mlx-lm's llama module requires at least one full_attention layer")
			}
		} else if windowPresent && windowOK && window > 0 {
			r.warn("%s config sets sliding_window=%d but layer_types are all full_attention, so it is inactive (mlx-lm llama defaults to full attention)",
				r.family, window)
		}
	default:
		// qwen2/qwen3/qwen3_moe: the mlx-lm modules have no sliding attention.
		if use, ok := r.boolean("use_sliding_window"); ok && use {
			r.problem("use_sliding_window", r.raw["use_sliding_window"],
				"sliding-window attention is not implemented by the mlx-lm %s reference", r.family)
		}
		if v, present, ok := r.optionalInt("sliding_window"); present && ok && v > 0 {
			r.warn("%s config sets sliding_window=%d but use_sliding_window is false, so it is inactive", r.family, v)
		}
		r.optionalInt("max_window_layers")
		types = make([]string, n)
		for i := range types {
			types[i] = "full_attention"
		}
	}
	if len(types) != n {
		types = make([]string, n)
		for i := range types {
			types[i] = "full_attention"
		}
	}
	r.layerAttention = types
}

func checkLayerTypes(got, want []string) error {
	for i, t := range got {
		if t != "full_attention" && t != "sliding_attention" {
			return fmt.Errorf("layer %d is %q, want full_attention or sliding_attention", i, t)
		}
		if want != nil && i < len(want) && t != want[i] {
			return fmt.Errorf("layer %d is %q, but sliding_window_pattern makes it %q", i, t, want[i])
		}
	}
	if want != nil && len(got) != len(want) {
		return fmt.Errorf("has %d entries, want %d", len(got), len(want))
	}
	return nil
}

func (r *reader) parseMLP(p *Plan) {
	m := &p.MLP
	m.Gated = true

	var act string
	var actKey string
	if r.family == Gemma3 {
		if v, ok := r.str("hidden_activation"); ok {
			act, actKey = v, "hidden_activation"
		}
	}
	if v, ok := r.str("hidden_act"); ok {
		if act != "" && v != act {
			r.problem("hidden_act", r.raw["hidden_act"], "conflicts with hidden_activation %q", act)
		}
		if act == "" {
			act, actKey = v, "hidden_act"
		}
	}
	switch r.family {
	case Gemma3:
		m.Act = "gelu_approx"
		if act != "" && act != "gelu_pytorch_tanh" && act != "gelu_approx" {
			r.problem(actKey, r.raw[actKey], "unsupported activation for gemma3 (want gelu_pytorch_tanh)")
		}
	default:
		m.Act = "silu"
		if act != "" && act != "silu" {
			r.problem(actKey, r.raw[actKey], "unsupported activation for %s (want silu)", r.family)
		}
	}

	if r.family == Llama || r.family == Mistral {
		if v, ok := r.boolean("mlp_bias"); ok {
			m.Bias = v
		}
		if v, ok := r.int("pretraining_tp"); ok && v < 1 {
			r.problem("pretraining_tp", r.raw["pretraining_tp"], "must be positive")
		}
	}

	if r.family != Qwen3MoE {
		return
	}
	e := &MoE{}
	e.Experts = r.reqIntValue("num_experts")
	e.TopK = r.reqIntValue("num_experts_per_tok")
	e.Intermediate = r.reqIntValue("moe_intermediate_size")
	e.DecoderSparseStep = r.reqIntValue("decoder_sparse_step")
	if v, ok := r.boolean("norm_topk_prob"); ok {
		e.NormTopKProb = v
	} else if _, present := r.raw["norm_topk_prob"]; !present {
		r.problem("norm_topk_prob", nil, "required by qwen3_moe")
	}
	if list, ok := r.intList("mlp_only_layers"); ok {
		e.MLPOnlyLayers = normalizeInts(list)
		for _, i := range e.MLPOnlyLayers {
			if i < 0 || i >= p.Dims.Layers {
				r.problem("mlp_only_layers", r.raw["mlp_only_layers"], "layer %d is out of range", i)
			}
		}
	} else if !r.present("mlp_only_layers") {
		r.problem("mlp_only_layers", nil, "required by qwen3_moe")
	}
	if v, ok := r.boolean("output_router_logits"); ok && v {
		r.problem("output_router_logits", r.raw["output_router_logits"],
			"router logits output is unsupported")
	}
	r.float("router_aux_loss_coef") // training-only; read and ignored
	if v, present, ok := r.optionalInt("shared_expert_intermediate_size"); present && ok && v != 0 {
		e.SharedExpertIntermediate = v
		r.problem("shared_expert_intermediate_size", r.raw["shared_expert_intermediate_size"],
			"shared experts are not implemented by the mlx-lm qwen3_moe reference")
	}
	if e.Experts <= 0 {
		r.problem("num_experts", r.raw["num_experts"], "must be positive")
	}
	if e.TopK <= 0 || (e.Experts > 0 && e.TopK > e.Experts) {
		r.problem("num_experts_per_tok", r.raw["num_experts_per_tok"], "must be in [1, num_experts]")
	}
	if e.Intermediate <= 0 {
		r.problem("moe_intermediate_size", r.raw["moe_intermediate_size"], "must be positive")
	}
	if e.DecoderSparseStep <= 0 {
		r.problem("decoder_sparse_step", r.raw["decoder_sparse_step"], "must be positive")
	}
	m.MoE = e
}

// parseLayers combines the attention variants resolved by parseSliding with
// the MLP variants from parseMLP. It runs after both.
func (r *reader) parseLayers(p *Plan) {
	n := p.Dims.Layers
	if n <= 0 {
		return
	}
	types := r.layerAttention
	if len(types) != n {
		types = make([]string, n)
		for i := range types {
			types[i] = "full_attention"
		}
	}
	p.Layers = make([]Layer, n)
	for i := 0; i < n; i++ {
		attn := "full"
		if types[i] == "sliding_attention" {
			attn = "sliding"
		}
		mlp := "dense"
		if moeLayer(p.MLP.MoE, i) {
			mlp = "moe"
		}
		p.Layers[i] = Layer{Index: i, Attention: attn, MLP: mlp}
	}
}

func moeLayer(e *MoE, i int) bool {
	if e == nil || e.Experts <= 0 || e.DecoderSparseStep <= 0 {
		return false
	}
	if slices.Contains(e.MLPOnlyLayers, i) {
		return false
	}
	return (i+1)%e.DecoderSparseStep == 0
}

func (r *reader) parseTokenizer(p *Plan) {
	t := &p.Tokenizer
	t.TemplateCandidates = []string{"chat_template.jinja", "tokenizer_config.json"}
	t.ModelType = "BPE"
	switch r.family {
	case Qwen2, Qwen3, Qwen3MoE:
		t.PreTokenizer = "qwen2"
	case Llama, Mistral, Gemma3:
		// The llama family spans Llama 2 (SentencePiece) and Llama 3
		// (byte-level BPE), and Mistral/gemma3 are SentencePiece-style.
		// tokenizer.json decides the pipeline; no fixed id is safe here.
	}
}

func (r *reader) present(key string) bool {
	_, ok := r.raw[key]
	return ok
}

func (r *reader) str(key string) (string, bool) {
	raw, ok := r.raw[key]
	if !ok {
		return "", false
	}
	r.consume(key)
	s, err := parseString(raw)
	if err != nil {
		r.problem(key, raw, "expected a string")
		return "", false
	}
	return s, true
}

func (r *reader) int(key string) (int, bool) {
	raw, ok := r.raw[key]
	if !ok {
		return 0, false
	}
	r.consume(key)
	v, err := parseInt(raw)
	if err != nil {
		r.problem(key, raw, "expected an integer")
		return 0, false
	}
	return v, true
}

func (r *reader) reqInt(key string) (int, bool) {
	if !r.present(key) {
		r.problem(key, nil, "required by %s", r.family)
		return 0, false
	}
	return r.int(key)
}

// reqIntValue is reqInt without the presence bit, for struct fields.
func (r *reader) reqIntValue(key string) int {
	v, _ := r.reqInt(key)
	return v
}

func (r *reader) float(key string) (float64, bool) {
	raw, ok := r.raw[key]
	if !ok {
		return 0, false
	}
	r.consume(key)
	v, err := parseFloat(raw)
	if err != nil {
		r.problem(key, raw, "expected a number")
		return 0, false
	}
	return v, true
}

func (r *reader) reqFloat(key string) (float64, bool) {
	if !r.present(key) {
		r.problem(key, nil, "required by %s", r.family)
		return 0, false
	}
	return r.float(key)
}

// optionalFloat treats null as absent.
func (r *reader) optionalFloat(key string) (float64, bool) {
	raw, ok := r.raw[key]
	if !ok {
		return 0, false
	}
	r.consume(key)
	if isNull(raw) {
		return 0, false
	}
	v, err := parseFloat(raw)
	if err != nil {
		r.problem(key, raw, "expected a number or null")
		return 0, false
	}
	return v, true
}

func (r *reader) boolean(key string) (bool, bool) {
	raw, ok := r.raw[key]
	if !ok {
		return false, false
	}
	r.consume(key)
	v, err := parseBool(raw)
	if err != nil {
		r.problem(key, raw, "expected a boolean")
		return false, false
	}
	return v, true
}

func (r *reader) intList(key string) ([]int, bool) {
	raw, ok := r.raw[key]
	if !ok {
		return nil, false
	}
	r.consume(key)
	v, err := parseIntList(raw)
	if err != nil {
		r.problem(key, raw, "expected an array of integers")
		return nil, false
	}
	return v, true
}

func (r *reader) strList(key string) ([]string, bool) {
	raw, ok := r.raw[key]
	if !ok {
		return nil, false
	}
	r.consume(key)
	v, err := parseStringList(raw)
	if err != nil {
		r.problem(key, raw, "expected an array of strings")
		return nil, false
	}
	return v, true
}

// optionalInt distinguishes absent/null (present=false) from an integer.
func (r *reader) optionalInt(key string) (v int, present, valid bool) {
	raw, ok := r.raw[key]
	if !ok {
		return 0, false, true
	}
	r.consume(key)
	if isNull(raw) {
		return 0, true, true
	}
	v, err := parseInt(raw)
	if err != nil {
		r.problem(key, raw, "expected an integer or null")
		return 0, true, false
	}
	return v, true, true
}

func isNull(raw json.RawMessage) bool {
	return len(raw) == 0 || string(raw) == "null"
}

func parseString(raw json.RawMessage) (string, error) {
	var s string
	err := json.Unmarshal(raw, &s)
	return s, err
}

func parseInt(raw json.RawMessage) (int, error) {
	var n json.Number
	if err := json.Unmarshal(raw, &n); err != nil {
		return 0, err
	}
	if v, err := strconv.ParseInt(n.String(), 10, 64); err == nil {
		return int(v), nil
	}
	f, err := strconv.ParseFloat(n.String(), 64)
	if err != nil || math.IsNaN(f) || math.IsInf(f, 0) || f != math.Trunc(f) {
		return 0, fmt.Errorf("not an integer")
	}
	if f < math.MinInt32 || f > math.MaxInt32 {
		return 0, fmt.Errorf("out of range")
	}
	return int(f), nil
}

func parseFloat(raw json.RawMessage) (float64, error) {
	var n json.Number
	if err := json.Unmarshal(raw, &n); err != nil {
		return 0, err
	}
	return strconv.ParseFloat(n.String(), 64)
}

func parseBool(raw json.RawMessage) (bool, error) {
	var b bool
	err := json.Unmarshal(raw, &b)
	return b, err
}

func parseIntList(raw json.RawMessage) ([]int, error) {
	var list []json.RawMessage
	if err := json.Unmarshal(raw, &list); err != nil {
		return nil, err
	}
	out := make([]int, len(list))
	for i, item := range list {
		v, err := parseInt(item)
		if err != nil {
			return nil, err
		}
		out[i] = v
	}
	return out, nil
}

func parseStringList(raw json.RawMessage) ([]string, error) {
	var list []string
	err := json.Unmarshal(raw, &list)
	return list, err
}

func normalizeInts(in []int) []int {
	out := append([]int(nil), in...)
	sort.Ints(out)
	return slices.Compact(out)
}

func sortedKeys(m map[string]bool) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func sortedStrings(in []string) []string {
	out := append([]string(nil), in...)
	sort.Strings(out)
	return dedupe(out)
}

func dedupe(in []string) []string {
	out := in[:0]
	for i, s := range in {
		if i == 0 || s != in[i-1] {
			out = append(out, s)
		}
	}
	return out
}
