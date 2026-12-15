package llamacpp

import (
	"testing"

	"github.com/hybridgroup/yzma/pkg/llama"
)

// TestEmbedGroup checks the native-call split: BatchTokens bounds tokens per
// call, llama.cpp's 256-sequence limit and the 8192-position context bound
// both cap the sequence count.
func TestEmbedGroup(t *testing.T) {
	many := func(n, tokens int) [][]llama.Token {
		out := make([][]llama.Token, n)
		for i := range out {
			out[i] = make([]llama.Token, tokens)
		}
		return out
	}
	groups := func(seqs [][]llama.Token, limit int) [][3]int {
		var out [][3]int
		for start := 0; start < len(seqs); {
			end, total, maxLen := embedGroup(seqs, start, limit)
			if end <= start {
				t.Fatalf("no progress at %d", start)
			}
			out = append(out, [3]int{end - start, total, maxLen})
			start = end
		}
		return out
	}

	// One-token texts: 8192 positions / 256 per sequence = 32 per call.
	got := groups(many(300, 1), 8192)
	if len(got) != 10 || got[0] != [3]int{32, 32, 1} || got[9] != [3]int{12, 12, 1} {
		t.Fatalf("one-token groups %v", got)
	}
	// Token budget dominates: 40-token texts under 1024 tokens = 25 per call.
	got = groups(many(60, 40), 1024)
	if len(got) != 3 || got[0] != [3]int{25, 1000, 40} || got[2] != [3]int{10, 400, 40} {
		t.Fatalf("40-token groups %v", got)
	}
	// A single text longer than the budget still forms its own group; Embed
	// rejects it before the group is used.
	end, total, _ := embedGroup(many(2, 9), 0, 8)
	if end != 1 || total != 9 {
		t.Fatalf("single text group %d %d", end, total)
	}
}

// TestEmbedGroupContextBound verifies the position bound for long sequences:
// 256-per-sequence floor times count must stay at or below maxEmbedCtx.
func TestEmbedGroupContextBound(t *testing.T) {
	seqs := make([][]llama.Token, 64)
	for i := range seqs {
		seqs[i] = make([]llama.Token, 300)
	}
	end, _, maxLen := embedGroup(seqs, 0, 1<<20)
	if end != maxEmbedCtx/300 || maxLen != 300 {
		t.Fatalf("end %d maxLen %d", end, maxLen)
	}
}
