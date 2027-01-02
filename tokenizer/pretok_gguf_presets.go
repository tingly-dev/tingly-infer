package tokenizer

import "regexp"

// llama.cpp names some multi-stage BPE pre-tokenizers only through
// tokenizer.ggml.pre. compileSequencePreset returns the compiled stage patterns
// and whether the pipeline splits each digit individually. The patterns are
// copied from llama.cpp's llama-vocab.cpp (b13865) for the corresponding
// LLAMA_VOCAB_PRE_TYPE so a GGUF checkpoint is tokenized the same way.
// b13865 changed DEEPSEEK_LLM's final stage from \p{N}+ digit runs to
// individual digits, matching its Hugging Face pipeline.

// deepseekLLMLetters is llama.cpp's DEEPSEEK_LLM letter class. It is an older
// explicit-range approximation of Unicode letters, not \p{L}, so it is kept
// verbatim.
const deepseekLLMLetters = `\s?[A-Za-zµÀ-ÖØ-öø-ƺƼ-ƿǄ-ʓʕ-ʯͰ-ͳͶͷͻ-ͽͿΆΈ-ΊΌΎ-ΡΣ-ϵϷ-ҁҊ-ԯԱ-ՖႠ-ჅᎠ-Ᏽᏸ-ᏽᲐ-ᲺᲽ-Ჿᴀ-ᴫᵫ-ᵷᵹ-ᶚḀ-ἕἘ-Ἕἠ-ὅὈ-Ὅὐ-ὗὙὛὝὟ-ώᾀ-ᾴᾶ-ᾼιῂ-ῄῆ-ῌῐ-ΐῖ-Ίῠ-Ῥῲ-ῴῶ-ῼℂℇℊ-ℓℕℙ-ℝℤΩℨK-ℭℯ-ℴℹℼ-ℿⅅ-ⅉⅎↃↄⰀ-ⱻⱾ-ⳤⳫ-ⳮⳲⳳꙀ-ꙭꚀ-ꚛꜢ-ꝯꝱ-ꞇꞋ-ꞎꭰ-ꮿﬀ-ﬆﬓ-ﬗＡ-Ｚａ-ｚ𐐀-𐑏𐒰-𐓓𐓘-𐓻𐲀-𐲲𐳀-𐳲𑢠-𑣟𞤀-𞥃]+`

func compileSequencePreset(name string) (splits []*regexp.Regexp, individualDigits, ok bool) {
	var patterns []string
	switch name {
	case "deepseek-coder":
		patterns = []string{
			"[\r\n]",
			`\s?\p{L}+`,
			`\s?\p{P}+`,
			`[一-龥ࠀ-一가-퟿]+`,
		}
		individualDigits = true
	case "deepseek-llm":
		patterns = []string{
			"[\r\n]",
			deepseekLLMLetters,
			`\s?[!-/:-~！-／：-～‘-‟　-。]+`,
			`\s+$`,
			`[一-龥ࠀ-一가-퟿]+`,
		}
		individualDigits = true
	case "falcon":
		patterns = []string{`[0-9][0-9][0-9]`}
	case "deepseek-v3":
		patterns = []string{
			`\p{N}{1,3}`,
			`[一-龥぀-ゟ゠-ヿ]+`,
		}
	default:
		return nil, false, false
	}
	out := make([]*regexp.Regexp, 0, len(patterns))
	for _, pattern := range patterns {
		re, err := compileHFRegex(pattern)
		if err != nil {
			return nil, false, false
		}
		out = append(out, re)
	}
	return out, individualDigits, true
}
