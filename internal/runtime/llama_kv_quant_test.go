package runtime

import (
	"slices"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
)

// TestLlamaKVQuant compares greedy decoding with an f16 and a q8_0 KV cache.
// Quantizing the cache trades numerical precision for memory: this live check
// reports how far the outputs drift and what the admission estimate saves.
func TestLlamaKVQuant(t *testing.T) {
	lib, path := testassets.Getenv("YZMA_LIB"), testassets.Getenv("TINGLY_QWEN")
	if lib == "" || path == "" {
		testassets.Skip(t, "set YZMA_LIB and TINGLY_QWEN")
	}
	// A fixed instruction prompt, about 128 tokens after the chat template.
	prompt := "Explain in simple English why the sky appears blue during the day and red at sunset. " +
		"Describe how air molecules scatter different colors of sunlight, why shorter wavelengths scatter more strongly, " +
		"and what happens to the light path when the sun sits low on the horizon. " +
		"Then give three short everyday examples of the same scattering effect. " +
		"Finish by noting that the same scattering also explains the pale blue of distant hills and the white color of clouds and haze. " +
		"Use plain words and avoid equations. Please answer very briefly."
	run := func(kind model.KVType) (contracts.Result, Status) {
		t.Helper()
		r, err := Open(path, CPUOptions{Backend: "llama", Library: lib, Context: 512, KVType: kind})
		if err != nil {
			t.Fatalf("%s: %v", kind, err)
		}
		defer r.Close()
		res, err := r.Chat(t.Context(), []contracts.Message{{Role: "user", Content: prompt}},
			contracts.ChatOptions{MaxTokens: 32, Temperature: 0, Logprobs: true}, nil)
		if err != nil {
			t.Fatalf("%s: %v", kind, err)
		}
		return res, r.Status()
	}
	plain, plainStatus := run(model.KVTypeF16)
	quant, quantStatus := run(model.KVTypeQ8_0)
	q4, q4Status := run(model.KVTypeQ4_0)
	if plain.PromptTokens != quant.PromptTokens || plain.PromptTokens != q4.PromptTokens {
		t.Fatalf("prompt tokenized differently: %d, %d, %d", plain.PromptTokens, quant.PromptTokens, q4.PromptTokens)
	}
	if plainStatus.KV == nil || plainStatus.KV.Type != "f16" || plainStatus.KV.Slots != 1 {
		t.Fatalf("f16 status %+v", plainStatus.KV)
	}
	if quantStatus.KV == nil || quantStatus.KV.Type != "q8_0" || quantStatus.KV.Slots != 1 {
		t.Fatalf("q8_0 status %+v", quantStatus.KV)
	}
	if q4Status.KV == nil || q4Status.KV.Type != "q4_0" || q4Status.KV.Slots != 1 {
		t.Fatalf("q4_0 status %+v", q4Status.KV)
	}
	if plainStatus.KV.BytesPerToken != 12288 || quantStatus.KV.BytesPerToken != 6528 || q4Status.KV.BytesPerToken != 3456 {
		t.Fatalf("unexpected per-token estimates: %+v %+v %+v", plainStatus.KV, quantStatus.KV, q4Status.KV)
	}
	// Greedy tokens are compared byte-wise: the logprob entries carry the
	// decoded bytes, which is the closest token identity the public result has.
	agreement := func(reference, other contracts.Result) (same, n, common int) {
		n = min(len(reference.Logprobs), len(other.Logprobs))
		for i := range n {
			if slices.Equal(reference.Logprobs[i].Bytes, other.Logprobs[i].Bytes) {
				same++
			}
		}
		for i := range min(len(reference.Text), len(other.Text)) {
			if reference.Text[i] != other.Text[i] {
				break
			}
			common = i + 1
		}
		return same, n, common
	}
	same, n, common := agreement(plain, quant)
	same4, n4, common4 := agreement(plain, q4)
	t.Logf("prompt_tokens=%d f16_tokens=%d q8_tokens=%d q4_tokens=%d",
		plain.PromptTokens, plain.CompletionTokens, quant.CompletionTokens, q4.CompletionTokens)
	t.Logf("q8_0 agreement=%d/%d text_equal=%v common_prefix=%d bytes q4_0 agreement=%d/%d text_equal=%v common_prefix=%d bytes",
		same, n, plain.Text == quant.Text, common, same4, n4, plain.Text == q4.Text, common4)
	t.Logf("kv_bytes f16=%d q8_0=%d q4_0=%d (per token %d/%d/%d)",
		plainStatus.KV.Bytes, quantStatus.KV.Bytes, q4Status.KV.Bytes,
		plainStatus.KV.BytesPerToken, quantStatus.KV.BytesPerToken, q4Status.KV.BytesPerToken)
	t.Logf("f16 text: %q", plain.Text)
	t.Logf("q8  text: %q", quant.Text)
	t.Logf("q4  text: %q", q4.Text)
	// Greedy decoding amplifies small logit differences, so the outputs may
	// diverge; this test reports the agreement rather than requiring equality.
	// It does require that f16 and q8_0 decoded the full budget with the same
	// prompt and did not diverge at the first token. q4_0 is far lossier and
	// may stop early, which is reported above and documented as a trade-off.
	if plain.CompletionTokens != 32 || quant.CompletionTokens != 32 || q4.CompletionTokens < 1 {
		t.Fatalf("unexpected greedy lengths: %d, %d and %d", plain.CompletionTokens, quant.CompletionTokens, q4.CompletionTokens)
	}
	if n < 8 || common == 0 {
		t.Fatalf("q8_0 decode diverged immediately: %d/%d bytes", common, n)
	}

	// The shared multi-sequence context takes the same cache type, and the
	// status counts one slot per configured sequence.
	batch, err := Open(path, CPUOptions{Backend: "llama", Library: lib, Context: 512, Parallel: 2, Batch: true, KVType: model.KVTypeQ8_0})
	if err != nil {
		t.Fatal(err)
	}
	defer batch.Close()
	if st := batch.Status(); st.KV == nil || st.KV.Slots != 2 || st.KV.Bytes != 2*3342336 {
		t.Fatalf("batch status %+v", st.KV)
	}
	res, err := batch.Chat(t.Context(), []contracts.Message{{Role: "user", Content: prompt}},
		contracts.ChatOptions{MaxTokens: 8, Temperature: 0}, nil)
	if err != nil || res.CompletionTokens != 8 {
		t.Fatalf("batched q8_0 decode: %+v, %v", res, err)
	}
}
