package tokenizerbench

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func committedCorpus(t *testing.T) (*Corpus, string) {
	t.Helper()
	path := filepath.Join("..", "..", "benchmark", "tokenizer", "corpus.json")
	c, sha, err := LoadCorpus(path)
	if err != nil {
		t.Fatalf("LoadCorpus(%s): %v", path, err)
	}
	return c, sha
}

func TestCommittedCorpusShape(t *testing.T) {
	c, sha := committedCorpus(t)
	if c.Schema != CorpusSchema {
		t.Fatalf("schema = %d, want %d", c.Schema, CorpusSchema)
	}
	if len(sha) != 64 {
		t.Fatalf("corpus sha = %q", sha)
	}
	gotBuckets := c.Buckets()
	if strings.Join(gotBuckets, ",") != strings.Join(BucketOrder, ",") {
		t.Fatalf("buckets = %v, want all of %v", gotBuckets, BucketOrder)
	}
	ids := map[string]bool{}
	segments := 0
	for _, tc := range c.Cases {
		if ids[tc.ID] {
			t.Fatalf("duplicate id %q", tc.ID)
		}
		ids[tc.ID] = true
		if tc.IsSegments() {
			segments++
			if tc.Text != "" {
				t.Errorf("%s: segment case also has text", tc.ID)
			}
			if tc.FlatText() == "" || tc.InputBytes() == 0 {
				t.Errorf("%s: empty flattened text", tc.ID)
			}
		} else if tc.Text == "" {
			t.Errorf("%s: text case is empty", tc.ID)
		}
	}
	if segments < 2 {
		t.Fatalf("segment cases = %d, want chat/segment cases", segments)
	}
	// The long cases must grow monotonically across the ~1k-8k token range.
	sizes := []int{}
	for _, id := range []string{"long/1k", "long/4k", "long/8k"} {
		found := false
		for _, tc := range c.Cases {
			if tc.ID == id {
				sizes = append(sizes, len(tc.FlatText()))
				found = true
				break
			}
		}
		if !found {
			t.Fatalf("missing long case %q", id)
		}
	}
	if !(sizes[0] < sizes[1] && sizes[1] < sizes[2]) {
		t.Fatalf("long case sizes not increasing: %v", sizes)
	}
	if sizes[0] < 2000 || sizes[2] < 20000 {
		t.Fatalf("long case sizes look too small: %v", sizes)
	}

	// Reloading must produce the same digest (fixed deterministic corpus).
	c2, sha2, err := LoadCorpus(filepath.Join("..", "..", "benchmark", "tokenizer", "corpus.json"))
	if err != nil {
		t.Fatal(err)
	}
	if sha != sha2 {
		t.Fatalf("corpus digest changed between reads: %s != %s", sha, sha2)
	}
	if len(c2.Cases) != len(c.Cases) {
		t.Fatalf("case count changed between reads")
	}
}

func TestParseCorpusValidation(t *testing.T) {
	cases := []struct {
		name string
		doc  string
		want string
	}{
		{"bad schema", `{"schema":2,"cases":[{"id":"a","bucket":"cjk","text":"x"}]}`, "unsupported corpus schema"},
		{"no cases", `{"schema":1,"cases":[]}`, "no cases"},
		{"empty id", `{"schema":1,"cases":[{"id":" ","bucket":"cjk","text":"x"}]}`, "id is empty"},
		{"duplicate id", `{"schema":1,"cases":[{"id":"a","bucket":"cjk","text":"x"},{"id":"a","bucket":"english","text":"y"}]}`, "duplicate id"},
		{"unknown bucket", `{"schema":1,"cases":[{"id":"a","bucket":"sports","text":"x"}]}`, "unknown bucket"},
		{"both fields", `{"schema":1,"cases":[{"id":"a","bucket":"chat","text":"x","segments":[{"text":"y"}]}]}`, "exactly one of text or segments"},
		{"neither field", `{"schema":1,"cases":[{"id":"a","bucket":"cjk"}]}`, "exactly one of text or segments"},
		{"empty segment", `{"schema":1,"cases":[{"id":"a","bucket":"chat","segments":[{"text":""}]}]}`, "segment 0 is empty"},
		{"unknown field", `{"schema":1,"cases":[{"id":"a","bucket":"cjk","text":"x","extra":1}]}`, "unknown field"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ParseCorpus([]byte(tc.doc))
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err = %v, want substring %q", err, tc.want)
			}
		})
	}
	ok := `{"schema":1,"cases":[{"id":"a","bucket":"cjk","text":"中文"},{"id":"b","bucket":"chat","segments":[{"text":"<|im_start|>","special":true},{"text":"hi"}]}]}`
	c, err := ParseCorpus([]byte(ok))
	if err != nil {
		t.Fatal(err)
	}
	if got := c.Buckets(); strings.Join(got, ",") != "cjk,chat" {
		t.Fatalf("buckets = %v", got)
	}
	if got := c.Cases[1].FlatText(); got != "<|im_start|>hi" {
		t.Fatalf("FlatText = %q", got)
	}
	if got := c.CasesInBucket("chat"); len(got) != 1 || got[0].ID != "b" {
		t.Fatalf("CasesInBucket(chat) = %+v", got)
	}
	if got := c.CaseIDs(); strings.Join(got, ",") != "a,b" {
		t.Fatalf("CaseIDs = %v", got)
	}
}

func TestHashIDsCanonical(t *testing.T) {
	if got, want := HashIDs([]int{1, 2}), "34fb5c825de7ca4aea6e712f19d439c1da0c92c37b423936c5f618545ca4fa1f"; got != want {
		t.Fatalf("HashIDs([1 2]) = %s, want %s", got, want)
	}
	if HashIDs([]int{1, 2}) == HashIDs([]int{2, 1}) {
		t.Fatal("HashIDs is order sensitive")
	}
	if got := HashText("abc"); len(got) != 64 {
		t.Fatalf("HashText digest length = %d", len(got))
	}
}

func TestCorpusDigestMatchesJSON(t *testing.T) {
	path := filepath.Join("..", "..", "benchmark", "tokenizer", "corpus.json")
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var doc map[string]any
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatal(err)
	}
	if doc["schema"] != float64(1) {
		t.Fatalf("schema = %v", doc["schema"])
	}
	_, sha, err := LoadCorpus(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(sha) != 64 {
		t.Fatalf("sha = %q", sha)
	}
}
