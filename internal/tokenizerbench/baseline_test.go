package tokenizerbench

import (
	"path/filepath"
	"testing"
)

// TestCommittedTokenizerBaselines keeps the committed eval/perf baselines
// parseable, pinned to the committed corpus and internally consistent. It also
// checks that the corpus long cases land in the intended ~1k-8k token range for
// the recorded models and that the strict parity backends (self-owned and HF)
// matched every case.
func TestCommittedTokenizerBaselines(t *testing.T) {
	corpus, sha := committedCorpus(t)
	paths, err := filepath.Glob(filepath.Join("..", "..", "eval", "perf", "*-tokenizer-v1-*.json"))
	if err != nil {
		t.Fatal(err)
	}
	if len(paths) < 2 {
		t.Fatalf("found %d committed tokenizer baselines, want Qwen2.5 and SmolLM2: %v", len(paths), paths)
	}
	for _, path := range paths {
		r, err := ReadReport(path)
		if err != nil {
			t.Fatalf("%s: %v", path, err)
		}
		if r.Corpus.SHA256 != sha {
			t.Errorf("%s: corpus sha %s != committed %s", path, r.Corpus.SHA256, sha)
		}
		if r.Corpus.Cases != len(corpus.Cases) {
			t.Errorf("%s: corpus cases %d != %d", path, r.Corpus.Cases, len(corpus.Cases))
		}
		if r.Fingerprint.Config["tokenizer_version"] != "v1" || r.Fingerprint.Config["llama_version"] == "" || r.Fingerprint.Config["hf_tokenizers_version"] == "" {
			t.Errorf("%s: fingerprint config lacks versions: %v", path, r.Fingerprint.Config)
		}
		if r.Fingerprint.Hardware.LoadAvgStart == nil && r.Fingerprint.Hardware.CPUModel == "" {
			t.Errorf("%s: missing hardware provenance", path)
		}
		var tok *BackendResult
		for i := range r.Backends {
			b := &r.Backends[i]
			switch b.Name {
			case BackendTokenizer:
				tok = b
			case BackendHF:
				if b.Status == StatusOK && (b.Summary.Parity.Mismatched != 0 || b.Summary.Parity.DecodeMismatched != 0) {
					t.Errorf("%s: hf-tokenizers parity mismatches = %d encode / %d decode", path, b.Summary.Parity.Mismatched, b.Summary.Parity.DecodeMismatched)
				}
			case BackendGoInfer:
				if b.Status == StatusOK && (b.Summary.Parity.Mismatched != 0 || b.Summary.Parity.DecodeMismatched != 0) {
					t.Errorf("%s: goinfer parity mismatches = %d encode / %d decode", path, b.Summary.Parity.Mismatched, b.Summary.Parity.DecodeMismatched)
				}
				if b.Status == StatusDeclined && b.Reason == "" {
					t.Errorf("%s: declined goinfer backend has no reason", path)
				}
			}
		}
		if tok == nil || tok.Status != StatusOK {
			t.Fatalf("%s: self-owned tokenizer backend missing or not ok", path)
		}
		if tok.Summary.Parity.Mismatched != 0 || tok.Summary.Parity.DecodeMismatched != 0 || tok.Summary.Parity.Matched != len(corpus.Cases) {
			t.Errorf("%s: tokenizer parity = %+v", path, tok.Summary.Parity)
		}
		ranges := map[string][2]int{
			"long/1k": {800, 1600},
			"long/4k": {3000, 5000},
			"long/8k": {6000, 8600},
		}
		for _, c := range tok.Cases {
			if rr, ok := ranges[c.ID]; ok {
				if c.Tokens < rr[0] || c.Tokens > rr[1] {
					t.Errorf("%s: %s tokens = %d, want within [%d,%d]", path, c.ID, c.Tokens, rr[0], rr[1])
				}
			}
		}
	}
}
