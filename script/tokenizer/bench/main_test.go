package main

import (
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/tokenizerbench"
)

func TestParseBackends(t *testing.T) {
	got, err := parseBackends(" tokenizer,goinfer ,llama,hf-tokenizers ")
	if err != nil || len(got) != 4 || got[0] != tokenizerbench.BackendTokenizer || got[3] != tokenizerbench.BackendHF {
		t.Fatalf("parseBackends = %v, %v", got, err)
	}
	for _, bad := range []string{"", "tokenizer,tokenizer", "bogus"} {
		if _, err := parseBackends(bad); err == nil {
			t.Errorf("parseBackends(%q) accepted", bad)
		}
	}
}

func TestApplyParityMatchesAndMismatches(t *testing.T) {
	corpus := &tokenizerbench.Corpus{
		Schema: tokenizerbench.CorpusSchema,
		Cases:  []tokenizerbench.Case{{ID: "cjk/plain", Bucket: "cjk", Text: "中文"}},
	}
	ids := []int{10, 20, 30}
	ec := expectedCase{
		flat: ids, segments: ids,
		flatDec: "中文", segDec: "中文",
	}
	expected := map[string]expectedCase{"cjk/plain": ec}
	newResult := func(name, encodeHash, decodeHash string) tokenizerbench.BackendResult {
		return tokenizerbench.BackendResult{
			Name: name, Status: tokenizerbench.StatusOK,
			Cases: []tokenizerbench.CaseResult{{
				ID: "cjk/plain", Bucket: "cjk", Kind: "text", Tokens: len(ids),
				EncodeSHA256: encodeHash, DecodeSHA256: decodeHash,
			}},
		}
	}

	// Matching comparison backend.
	b := newResult(tokenizerbench.BackendGoInfer, tokenizerbench.HashIDs(ids), tokenizerbench.HashText("中文"))
	applyParity(&b, corpus, expected, tokenizerbench.BackendGoInfer)
	tokenizerbench.SummarizeBackend(&b, corpus)
	if b.Cases[0].Parity != tokenizerbench.ParityMatch || b.Cases[0].DecodeParity != tokenizerbench.ParityMatch ||
		b.Summary.Parity.Matched != 1 || b.Summary.Parity.DecodeMatched != 1 || b.Summary.Parity.DecodeMismatched != 0 {
		t.Fatalf("matching parity = %+v / %+v", b.Cases[0], b.Summary.Parity)
	}

	// Decode-only mismatch must be recorded even when encode ids match.
	b = newResult(tokenizerbench.BackendGoInfer, tokenizerbench.HashIDs(ids), tokenizerbench.HashText("different"))
	applyParity(&b, corpus, expected, tokenizerbench.BackendGoInfer)
	tokenizerbench.SummarizeBackend(&b, corpus)
	if b.Cases[0].Parity != tokenizerbench.ParityMatch || b.Cases[0].DecodeParity != tokenizerbench.ParityMismatch ||
		b.Summary.Parity.Mismatched != 0 || b.Summary.Parity.DecodeMismatched != 1 {
		t.Fatalf("decode mismatch parity = %+v / %+v", b.Cases[0], b.Summary.Parity)
	}

	// Self-owned tokenizer is the reference, but a decode mismatch is still
	// flagged so the strict gate can fail the run.
	b = newResult(tokenizerbench.BackendTokenizer, tokenizerbench.HashIDs(ids), tokenizerbench.HashText("different"))
	applyParity(&b, corpus, expected, tokenizerbench.BackendTokenizer)
	tokenizerbench.SummarizeBackend(&b, corpus)
	if b.Cases[0].Parity != tokenizerbench.ParityReference || b.Cases[0].DecodeParity != tokenizerbench.ParityMismatch ||
		b.Summary.Parity.DecodeMismatched != 1 {
		t.Fatalf("self decode mismatch = %+v / %+v", b.Cases[0], b.Summary.Parity)
	}

	// Missing reference (for example the self-owned tokenizer declined the
	// model): parity is unverified/skipped rather than a failure.
	b = newResult(tokenizerbench.BackendLlama, "whatever", "whatever")
	applyParity(&b, corpus, nil, tokenizerbench.BackendLlama)
	tokenizerbench.SummarizeBackend(&b, corpus)
	if b.Cases[0].Parity != tokenizerbench.ParityUnverified || b.Cases[0].DecodeParity != tokenizerbench.ParityUnverified ||
		b.Summary.Parity.Skipped != 1 || b.Summary.Parity.Matched != 0 || b.Summary.Parity.Mismatched != 0 {
		t.Fatalf("unverified parity = %+v / %+v", b.Cases[0], b.Summary.Parity)
	}
}

func TestRunHFBackendUnavailableCases(t *testing.T) {
	tmp := t.TempDir()
	cfg := tokenizerbench.DefaultMeasureConfig()

	// No -hf-model given.
	if res := runHFBackend(tokenizerbench.BackendHF, "", "python3", "missing.py", "corpus.json", cfg, 1, time.Second, false, tmp, io.Discard); res.Status != tokenizerbench.StatusUnavailable || res.Name != tokenizerbench.BackendHF {
		t.Fatalf("no tokenizer.json: %+v", res)
	}

	// Python present but tokenizers module missing: script exits 3 and the
	// backend is unavailable, not failed.
	tokenizerPath := filepath.Join(tmp, "tokenizer.json")
	scriptPath := filepath.Join(tmp, "bench_hf.py")
	pythonPath := filepath.Join(tmp, "python")
	for _, p := range []string{tokenizerPath, scriptPath} {
		if err := os.WriteFile(p, []byte("{}\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(pythonPath, []byte("#!/bin/sh\necho 'missing dependency: tokenizers' >&2\nexit 3\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	res := runHFBackend(tokenizerbench.BackendHF, tokenizerPath, pythonPath, scriptPath, "corpus.json", cfg, 1, time.Second, false, tmp, io.Discard)
	if res.Status != tokenizerbench.StatusUnavailable || !strings.Contains(res.Reason, "missing dependency") {
		t.Fatalf("missing tokenizers module result = %+v", res)
	}
}
