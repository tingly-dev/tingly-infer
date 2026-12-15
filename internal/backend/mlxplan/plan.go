package mlxplan

import "encoding/json"

// Format is the plan schema version. It changes whenever a field changes
// meaning or is removed, so a graph builder can refuse an unknown plan.
const Format = 1

// Family identifies one supported architecture family. It is the dispatch key
// for the graph builder; Module is the mlx-lm module that implements it.
type Family string

const (
	Qwen2    Family = "qwen2"
	Qwen3    Family = "qwen3"
	Qwen3MoE Family = "qwen3_moe"
	Llama    Family = "llama"
	Mistral  Family = "mistral"
	Gemma3   Family = "gemma3"
)

// Plan is the normalized model description consumed by a graph builder. It
// contains no tensors and no paths: Load resolves everything from config.json
// and the safetensors headers, and the graph builder turns it into MLX ops.
type Plan struct {
	Format       int          `json:"format"`
	Architecture Architecture `json:"architecture"`
	Dims         Dims         `json:"dims"`
	Attention    Attention    `json:"attention"`
	Norm         Norm         `json:"norm"`
	MLP          MLP          `json:"mlp"`
	Quantization Quantization `json:"quantization"`
	Tokenizer    Tokenizer    `json:"tokenizer"`
	// Layers is the per-layer variant, so the graph builder does not rerun
	// the family's layer rules.
	Layers []Layer `json:"layers"`
	Audit  Audit   `json:"audit"`

	quant  *quantConfig // parsed config.quantization, consumed by weight checks
	cfgTie *bool        // gemma3's config tie_word_embeddings, if present
}

// Architecture records the raw and normalized architecture identity.
type Architecture struct {
	// Family is the normalized plan family (mistral stays mistral even though
	// mlx-lm runs it through the llama module).
	Family Family `json:"family"`
	// ModelType is config.json's model_type verbatim.
	ModelType string `json:"model_type"`
	// Module is the mlx-lm model module that implements this family
	// (mistral -> llama, gemma3_text -> gemma3_text).
	Module string `json:"module"`
	// Class is the expected architectures[0] value.
	Class string `json:"class"`
}

// Dims are the transformer dimensions. HeadDim may differ from
// Hidden/Heads (gemma3), and KVHeads may be smaller than Heads (GQA).
type Dims struct {
	Hidden        int  `json:"hidden"`
	Layers        int  `json:"layers"`
	Heads         int  `json:"heads"`
	KVHeads       int  `json:"kv_heads"`
	HeadDim       int  `json:"head_dim"`
	Intermediate  int  `json:"intermediate"`
	Vocab         int  `json:"vocab"`
	MaxPosition   int  `json:"max_position,omitempty"`
	TieEmbeddings bool `json:"tie_embeddings"`
}

// Attention is the normalized attention geometry and its options.
type Attention struct {
	// Scale is applied before the softmax: 1/sqrt(HeadDim), or
	// 1/sqrt(QueryPreAttnScalar) for gemma3.
	Scale float64 `json:"scale"`
	Rope  Rope    `json:"rope"`
	// PartialRotaryFactor is the rotated fraction of HeadDim (1.0 unless the
	// rope scaling type is proportional).
	PartialRotaryFactor float64 `json:"partial_rotary_factor"`
	// QKVBias and OBias are separate because qwen2 biases q/k/v but not o.
	QKVBias bool `json:"qkv_bias"`
	OBias   bool `json:"o_bias"`
	QKNorm  bool `json:"qk_norm"`
	// SlidingWindow is the window size when at least one layer uses sliding
	// attention, else 0. Plain mistral configs set a window but their
	// layer_types (default full) never use it; the audit warns about that.
	SlidingWindow        int `json:"sliding_window,omitempty"`
	SlidingWindowPattern int `json:"sliding_window_pattern,omitempty"`
	// QueryPreAttnScalar is gemma3's attention scale input, else 0.
	QueryPreAttnScalar float64 `json:"query_pre_attn_scalar,omitempty"`
	// Softcaps are reserved for families that use them. The mlx-lm reference
	// implements neither, so a non-null config value is rejected.
	AttnLogitSoftcap  float64 `json:"attn_logit_softcap,omitempty"`
	FinalLogitSoftcap float64 `json:"final_logit_softcap,omitempty"`
}

// Rope is the rotary embedding configuration.
type Rope struct {
	Theta       float64 `json:"theta"`
	Traditional bool    `json:"traditional"`
	// LocalTheta is gemma3's rope_local_base_freq, used by sliding layers.
	LocalTheta float64      `json:"local_theta,omitempty"`
	Scaling    *RopeScaling `json:"scaling,omitempty"`
}

// RopeScaling is one supported rope scaling mode with its parameters.
type RopeScaling struct {
	// Type is default, linear, dynamic, yarn, llama3 or proportional.
	Type                string  `json:"type"`
	Factor              float64 `json:"factor,omitempty"`
	OriginalMaxPosition int     `json:"original_max_position,omitempty"`
	BetaFast            float64 `json:"beta_fast,omitempty"`
	BetaSlow            float64 `json:"beta_slow,omitempty"`
	Mscale              float64 `json:"mscale,omitempty"`
	MscaleAllDim        float64 `json:"mscale_all_dim,omitempty"`
	LowFreqFactor       float64 `json:"low_freq_factor,omitempty"`
	HighFreqFactor      float64 `json:"high_freq_factor,omitempty"`
	PartialRotaryFactor float64 `json:"partial_rotary_factor,omitempty"`
}

// Norm is the normalization layer: one type and one epsilon for the model.
type Norm struct {
	// Type is rmsnorm, or rmsnorm_offset for gemma3 (weight is 1+w).
	Type    string  `json:"type"`
	Epsilon float64 `json:"epsilon"`
	// PreFeedforward and PostFeedforward mark gemma3's extra sandwich norms.
	PreFeedforward  bool `json:"pre_feedforward,omitempty"`
	PostFeedforward bool `json:"post_feedforward,omitempty"`
}

// MLP is the feed-forward block. All initial families are gated; MoE is nil
// for dense families.
type MLP struct {
	// Act is silu or gelu_approx (gemma3).
	Act   string `json:"act"`
	Gated bool   `json:"gated"`
	Bias  bool   `json:"bias"`
	MoE   *MoE   `json:"moe,omitempty"`
}

// MoE is the sparse mixture-of-experts configuration.
type MoE struct {
	Experts      int `json:"experts"`
	TopK         int `json:"top_k"`
	Intermediate int `json:"intermediate"`
	// SharedExpertIntermediate is 0: the mlx-lm qwen3_moe reference has no
	// shared expert, and a nonzero config value is rejected.
	SharedExpertIntermediate int   `json:"shared_expert_intermediate,omitempty"`
	NormTopKProb             bool  `json:"norm_topk_prob"`
	DecoderSparseStep        int   `json:"decoder_sparse_step"`
	MLPOnlyLayers            []int `json:"mlp_only_layers,omitempty"`
}

// QuantSpec is the quantization of one module or of the model default.
type QuantSpec struct {
	Quantized bool   `json:"quantized"`
	Bits      int    `json:"bits,omitempty"`
	GroupSize int    `json:"group_size,omitempty"`
	Mode      string `json:"mode,omitempty"`
}

// Quantization is the checkpoint's quantization, derived from the weight
// headers and checked against config.quantization / config.quantization_config.
// Enabled with Bits/GroupSize/Mode is the default for every linear and
// embedding module; embedding, lm_head and Overrides are set only where a
// module differs from that default.
type Quantization struct {
	Enabled   bool                 `json:"enabled"`
	Bits      int                  `json:"bits,omitempty"`
	GroupSize int                  `json:"group_size,omitempty"`
	Mode      string               `json:"mode,omitempty"`
	Embedding *QuantSpec           `json:"embedding,omitempty"`
	LMHead    *QuantSpec           `json:"lm_head,omitempty"`
	Overrides map[string]QuantSpec `json:"overrides,omitempty"`
}

// Tokenizer is what the existing Go tokenizer loader should expect.
type Tokenizer struct {
	// ModelType is the tokenizer.json model type the family ships (BPE).
	ModelType string `json:"model_type"`
	// PreTokenizer is the byte-level pre-tokenizer id (qwen2, llama3), or
	// empty when the family is not byte-level and tokenizer.json decides.
	PreTokenizer string `json:"pre_tokenizer,omitempty"`
	// TemplateCandidates is the chat-template search order. Template is the
	// first file that exists (Load only); empty when Parse has no directory.
	TemplateCandidates []string `json:"template_candidates"`
	Template           string   `json:"template,omitempty"`
}

// Layer is one decoder layer's variant.
type Layer struct {
	Index int `json:"index"`
	// Attention is full or sliding.
	Attention string `json:"attention"`
	// MLP is dense or moe.
	MLP string `json:"mlp"`
}

// Audit lists what the reader consumed, what it recognized as metadata, and
// normalized warnings. Unknown structural keys do not reach a Plan: Parse
// returns an UnsupportedError instead.
type Audit struct {
	Consumed []string `json:"consumed"`
	Ignored  []string `json:"ignored,omitempty"`
	Warnings []string `json:"warnings,omitempty"`
}

// JSON returns the stable indented encoding used for golden tests and
// diagnostics. Map keys are sorted by encoding/json.
func (p *Plan) JSON() ([]byte, error) {
	b, err := json.MarshalIndent(p, "", "  ")
	if err != nil {
		return nil, err
	}
	return append(b, '\n'), nil
}
