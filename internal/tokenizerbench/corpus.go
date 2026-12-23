// Package tokenizerbench holds the fixed corpus, measurement model and
// self-describing report written by the tokenizer benchmark harness
// (script/tokenizer/bench). The runtime and correctness tests do not depend on
// this package; only the benchmark tool and eval-report read it.
package tokenizerbench

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"github.com/tingly-dev/tingly-infer/limitread"
	"strings"
)

// CorpusSchema is the schema version of benchmark/tokenizer/corpus.json.
const CorpusSchema = 1

// BucketOrder is the canonical order of corpus buckets used in reports. A
// corpus may omit a bucket but may not invent one outside this list, so
// summaries and JSON output stay comparable across versions.
var BucketOrder = []string{"cjk", "english", "code", "emoji", "whitespace", "chat", "long"}

// Segment is one span of a rendered prompt. Special marks trusted template
// markup (see package tokenizer.Segment).
type Segment struct {
	Text    string `json:"text"`
	Special bool   `json:"special,omitempty"`
}

// Case is one fixed input. Text cases carry Text; segment cases carry
// Segments. A segment case is flattened (segment texts concatenated) for
// backends without a segment API.
type Case struct {
	ID       string    `json:"id"`
	Bucket   string    `json:"bucket"`
	Text     string    `json:"text,omitempty"`
	Segments []Segment `json:"segments,omitempty"`
}

// IsSegments reports whether the case is measured through the segment API by
// backends that support it.
func (c Case) IsSegments() bool { return len(c.Segments) > 0 }

// FlatText returns the text with segments concatenated. It is the exact input
// every non-segment backend encodes.
func (c Case) FlatText() string {
	if !c.IsSegments() {
		return c.Text
	}
	var b strings.Builder
	for _, s := range c.Segments {
		b.WriteString(s.Text)
	}
	return b.String()
}

// InputBytes is the UTF-8 byte length of the input (flat text for segment
// cases).
func (c Case) InputBytes() int { return len(c.FlatText()) }

// Corpus is the committed, deterministic benchmark corpus.
type Corpus struct {
	Schema      int    `json:"schema"`
	Description string `json:"description,omitempty"`
	Cases       []Case `json:"cases"`
}

// ParseCorpus decodes and validates a corpus document.
func ParseCorpus(data []byte) (*Corpus, error) {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	var c Corpus
	if err := dec.Decode(&c); err != nil {
		return nil, fmt.Errorf("corpus: %w", err)
	}
	if err := c.Validate(); err != nil {
		return nil, err
	}
	return &c, nil
}

// LoadCorpus reads and validates a corpus file and returns its bytes SHA-256
// alongside the parsed corpus. The digest covers the exact file bytes and is
// recorded in reports.
func LoadCorpus(path string) (*Corpus, string, error) {
	data, err := limitread.File(path, 64<<20)
	if err != nil {
		return nil, "", err
	}
	c, err := ParseCorpus(data)
	if err != nil {
		return nil, "", fmt.Errorf("%s: %w", path, err)
	}
	sum := sha256.Sum256(data)
	return c, hex.EncodeToString(sum[:]), nil
}

func knownBucket(b string) bool {
	for _, x := range BucketOrder {
		if x == b {
			return true
		}
	}
	return false
}

// Validate checks schema, id uniqueness, bucket membership and that every
// case carries exactly one of text or segments.
func (c *Corpus) Validate() error {
	if c.Schema != CorpusSchema {
		return fmt.Errorf("unsupported corpus schema %d (want %d)", c.Schema, CorpusSchema)
	}
	if len(c.Cases) == 0 {
		return errors.New("corpus has no cases")
	}
	seen := make(map[string]bool, len(c.Cases))
	for i, tc := range c.Cases {
		if strings.TrimSpace(tc.ID) == "" {
			return fmt.Errorf("case %d: id is empty", i)
		}
		if seen[tc.ID] {
			return fmt.Errorf("case %q: duplicate id", tc.ID)
		}
		seen[tc.ID] = true
		if !knownBucket(tc.Bucket) {
			return fmt.Errorf("case %q: unknown bucket %q (want one of %s)", tc.ID, tc.Bucket, strings.Join(BucketOrder, ", "))
		}
		hasText := tc.Text != ""
		hasSegments := len(tc.Segments) > 0
		if hasText == hasSegments {
			return fmt.Errorf("case %q: must carry exactly one of text or segments", tc.ID)
		}
		for j, seg := range tc.Segments {
			if seg.Text == "" {
				return fmt.Errorf("case %q: segment %d is empty", tc.ID, j)
			}
		}
	}
	return nil
}

// Buckets returns the buckets present in the corpus in canonical order.
func (c *Corpus) Buckets() []string {
	present := map[string]bool{}
	for _, tc := range c.Cases {
		present[tc.Bucket] = true
	}
	var out []string
	for _, b := range BucketOrder {
		if present[b] {
			out = append(out, b)
		}
	}
	return out
}

// CasesInBucket returns the cases of one bucket in corpus order.
func (c *Corpus) CasesInBucket(bucket string) []Case {
	var out []Case
	for _, tc := range c.Cases {
		if tc.Bucket == bucket {
			out = append(out, tc)
		}
	}
	return out
}

// CaseIDs returns the corpus case ids in corpus order.
func (c *Corpus) CaseIDs() []string {
	out := make([]string, len(c.Cases))
	for i, tc := range c.Cases {
		out[i] = tc.ID
	}
	return out
}

// HashIDs returns the canonical SHA-256 digest of a token id sequence: the ids
// as little-endian uint32 values. The Go benchmark and the Python HF script use
// the same definition so parity can be checked from digests alone.
func HashIDs(ids []int) string {
	buf := make([]byte, 4*len(ids))
	for i, id := range ids {
		binary.LittleEndian.PutUint32(buf[4*i:], uint32(int32(id)))
	}
	sum := sha256.Sum256(buf)
	return hex.EncodeToString(sum[:])
}

// HashText returns the SHA-256 digest of decoded UTF-8 text.
func HashText(text string) string {
	sum := sha256.Sum256([]byte(text))
	return hex.EncodeToString(sum[:])
}
