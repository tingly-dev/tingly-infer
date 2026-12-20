// Package tokenizer implements the tokenizer pipelines local decoder LLMs
// ship, in pure Go and without any dependency on internal packages.
//
// It loads a vocabulary from either a GGUF checkpoint's embedded tokenizer
// metadata (LoadGGUF, LoadGGUFBytes) or a Hugging Face tokenizer.json
// (LoadJSON, LoadJSONBytes, or Load which accepts both). Two pipelines are
// implemented:
//
//   - Byte-level BPE: the GPT-2, Qwen, Qwen3.5, SmolLM2 and Llama-3 families.
//     The input is split on added/special token surface forms, normalized (NFC
//     where the model declares it), pre-tokenized by the family's registered
//     pre-tokenizer (Qwen3.5's variant keeps combining marks in letter runs),
//     mapped through GPT-2's bytes-to-unicode table and merged by BPE rank.
//   - SentencePiece-style byte-fallback BPE: llama/SPM vocabularies (Gemma,
//     Llama-2, Mistral), with ▁ space normalization and <0xNN> byte tokens.
//     Gemma's literal-space Split (MergedWithPrevious) pre-tokenizer is
//     accepted; other SPM pre-tokenizer shapes are declined.
//
// A model whose pre-tokenizer is not in the registry, or whose tokenizer.json
// Split regex is not a shape the walkers reproduce, is still loaded so it can
// decode and answer vocabulary queries, but PreTokenizerDecline reports why and
// Encode/EncodeSegments return ErrUnsupportedPreTokenizer instead of silently
// producing a different id stream. Callers that can run native tokenization
// (llama.cpp) should route such a model there.
//
// # Segments and trusted text
//
// A rendered chat prompt mixes trusted template markup with untrusted message
// content. EncodeSegments takes []Segment where Special marks trusted markup:
// Special segments match every added token, while content segments match only
// non-special added tokens that are not part of the template's markup (see
// SetContentMarkers). This keeps user text from forging a control token such
// as <|im_end|> while still encoding ordinary added tokens the way Hugging
// Face tokenizers do.
//
// # Decoding
//
// Decode maps a whole id sequence back to text, DecodePiece renders one id
// (without sequence-level leading-space handling), and NewStream decodes a
// generation incrementally while holding back an incomplete trailing UTF-8
// sequence. TokenText returns the raw bytes one token contributes, for
// grammar masks and logprob byte accounting.
package tokenizer
