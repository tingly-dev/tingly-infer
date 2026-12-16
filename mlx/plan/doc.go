// Package plan turns an mlx-community style config.json plus the
// safetensors header index into a normalized, versioned model plan. A graph
// builder consumes the plan; this package builds no graph, loads no tensor
// data, and does not link MLX. It is pure Go and works with CGO_ENABLED=0.
//
// # Basic use
//
//	p, err := plan.Load("/models/Qwen2.5-0.5B-Instruct-4bit")
//	if err != nil {
//		return err
//	}
//	fmt.Println(p.Architecture.Family, p.Dims.Layers)
//
// Parse takes the config bytes and safetensors headers directly, for callers
// that already have them.
//
// The plan resolves everything a per-family graph needs that config.json alone
// sometimes leaves implicit:
//
//   - family and mlx-lm module, dimensions and head geometry;
//   - RoPE theta, scaling mode and every scaling parameter, partial rotary
//     factor, sliding-window layers, attention bias, QK norm and softcaps;
//   - norm type (gemma3 uses RMSNorm(1+w)) and epsilon;
//   - gated MLP activation and MoE routing, per-layer attention/MLP variants;
//   - quantization bits, group size, mode and per-module overrides, derived
//     from the packed weights/scales/biases and checked against
//     config.quantization / config.quantization_config;
//   - tokenizer expectations (model type, byte-level pre-tokenizer id for
//     qwen, chat template source) for the existing Go tokenizer; the llama
//     family leaves the pre-tokenizer empty because it spans Llama 2 and 3;
//   - the config keys that were consumed, the harmless metadata that was
//     ignored, and normalized warnings.
//
// # Failing loudly
//
// Parse never returns a best-effort plan. A structural config key the family
// does not read, an unknown key, an unsupported architecture or feature, a
// weight whose dtype/shape/quantization disagrees with the config, a missing or
// unexpected bias tensor, or a tied embedding that contradicts the checkpoint
// all fail with an error that lists
// every problem, including the exact key and JSON value. UnsupportedError
// carries that list for structured callers. This is the guard against a graph
// that looks plausible but computes the wrong model.
//
// # What consumes it
//
// The graph-builder thread consumes Plan: Architecture selects the family
// implementation, Dims/Layers give geometry, Attention/Norm/MLP give the ops,
// Quantization tells it how to load each module, and Tokenizer tells the
// generation layer which tokenizer to load. No graph-builder code lives here.
//
// # Family and feature coverage
//
// "yes" means the feature is represented in the plan and checked against the
// config; "rejected" means the family's config key or enabled value fails
// loudly. RoPE scaling covers default, linear, dynamic, yarn, llama3 and
// proportional for every family except qwen3_moe, whose mlx-lm reference
// builds plain RoPE and ignores rope_scaling (a non-null value is rejected).
// longrope, mrope, deepseek_yarn and telechat3-yarn are rejected everywhere.
//
//	Family     Module        RoPE scaling  QK norm  MoE                            Sliding window
//	qwen2      qwen2         yes           no       rejected                       rejected (use_sliding_window true fails)
//	qwen3      qwen3         yes           yes      rejected                       rejected (use_sliding_window true fails)
//	qwen3_moe  qwen3_moe     none only*    yes      yes, no shared expert          rejected (use_sliding_window true fails)
//	llama      llama         yes           no       rejected                       yes via layer_types
//	mistral    llama         yes           no       rejected                       only via layer_types; a plain Mistral config is inactive (warning)
//	gemma3     gemma3_text   yes           yes      rejected                       yes via sliding_window_pattern
//
//	* qwen3_moe rejects a non-null rope_scaling because the reference ignores it;
//	  omitting it (or null) plans plain RoPE.
//
// For the supported families the initial set also fixes these reference
// behaviours:
//
//   - qwen2 always biases q/k/v (never o) and always derives head_dim as
//     hidden_size/num_attention_heads; a config that disagrees is rejected.
//   - mistral is the llama module in mlx-lm, so a plain Mistral config's
//     sliding_window has no effect unless layer_types marks sliding layers.
//   - gemma3's tied embedding is only visible as a missing lm_head.weight, so
//     Load needs the headers; omitted head_dim and rms_norm_eps fall back to
//     the gemma3_text dataclass defaults (256 and 1e-6), and the weight shapes
//     validate them. Non-null attention/final logit softcaps are rejected
//     because the mlx-lm reference does not implement them.
//   - Only affine quantization is supported (packed uint32 weights with F16,
//     BF16 or F32 scales and biases); mxfp4 and nvfp4 are rejected.
//   - Per-expert MoE checkpoints are rejected; mlx-community stores fused
//     switch_mlp tensors, which is what the plan expects. The checkpoint must
//     match the plan's tensors exactly: missing weights, scales, biases or
//     bias vectors, and extra ones, are errors.
//   - llama/mistral layer_types may not be all sliding_attention: mlx-lm's
//     llama module requires at least one full_attention layer to build.
//
// # Test data
//
// testdata/configs and testdata/headers come from the mlx-community repos named
// in the header fixtures (each records its source revision). They are real
// config.json files and header indexes derived from the real safetensors
// headers; no tensor data is stored. testdata/golden is the stable plan dump.
package plan
