// Package mlxgo builds a transformer graph in Go from an mlxplan.Plan and the
// model directory's safetensors weights, and runs it through mlxrt. Python is
// not involved: the plan normalizes config.json and the weight headers, and
// the weights are read from the checkpoint by this package.
//
// The graph implements the mlx-lm reference for the dense causal families the
// plan normalizes to one code path: qwen2, llama and qwen3. They share
// embedding, GQA attention, RoPE, RMSNorm, gated MLP, the final norm and the
// tied-or-separate LM head; the differences are flags in the plan (q/k/v bias
// for qwen2, q/k normalization for qwen3, head_dim and rope theta). Families
// that need a different block (qwen3_moe's sparse MLP, gemma3's sandwich norms
// and gelu) are rejected by Open rather than approximated.
//
// # Threading
//
// MLX stores an execution stream per OS thread, so every op must run on the
// thread that created the stream. A Model owns one such thread: Open starts a
// goroutine, locks it to an OS thread, creates the stream and loads the weights
// there, and Prefill/Step send their work to that goroutine and wait. Callers
// do not need runtime.LockOSThread; they only must not use one Model from two
// sequences at once, because the KV cache is model state. The Manager should
// therefore hold one Model per concurrently decoding sequence (and free it on
// idle unload), not share one Model across workers. Prefill resets the KV
// cache; Step appends one token.
//
// # Weight loading
//
// Weights come straight from the safetensors shards listed by the headers:
// float16, bfloat16 and float32 tensors, plus affine-quantized modules (packed
// uint32 weight, scales and biases; 2/4/6/8-bit, with the packed last
// dimension a whole number of uint32s). Names, shapes and dtypes are checked
// against the plan's module geometry before any array is built, so a
// checkpoint that changed under the plan fails instead of producing plausible
// but wrong logits.
package mlxgo
