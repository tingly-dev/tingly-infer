package bench

import (
	"bytes"
	"encoding/json"
	"io"
	"os"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer"
)

func example() record {
	return record{
		Schema: "tingly-infer/suite-v1", Label: "q4", Case: "chat", Phase: "uncached", Iteration: 1, Rounds: 1, Workloads: 1,
		OS: "linux", Arch: "amd64", Go: "go1.27", Threads: 4, MaxTokens: 16, Finish: "length",
		Model: infer.ModelInfo{ID: "chat", SHA256: strings.Repeat("a", 64)}, CaseSHA: strings.Repeat("b", 64), TextSHA: strings.Repeat("c", 64),
		Status: infer.Status{Backend: "llama", Context: 512},
		Sample: infer.Sample{Model: "chat", Backend: "llama", Outcome: "ok", Prompt: 32, Output: 16, TTFT: 100, Total: 1600, DecodeRate: 10, Prefill: 60},
	}
}

func rows(t *testing.T, rr ...record) (dataset, error) {
	t.Helper()
	var b bytes.Buffer
	for _, r := range rr {
		if err := json.NewEncoder(&b).Encode(r); err != nil {
			t.Fatal(err)
		}
	}
	return readRows(&b)
}

func TestIntegrity(t *testing.T) {
	cold := example()
	cold.Phase = "cold"
	cold.Sample.Written = 32
	warm := cold
	warm.Phase = "warm"
	warm.Sample.Cached, warm.Sample.Written = 31, 1
	if _, err := rows(t, warm, cold); err != nil {
		t.Fatal(err)
	}
	missing := example()
	missing.Workloads = 2
	partial := example()
	partial.Rounds = 2
	wrong := warm
	wrong.TextSHA = strings.Repeat("d", 64)
	miss := warm
	miss.Sample.Cached = 0
	for _, rr := range [][]record{nil, {missing}, {partial}, {cold}, {cold, cold, warm}, {cold, wrong}, {cold, miss}, {cold, warm, example()}} {
		if _, err := rows(t, rr...); err == nil {
			t.Fatalf("accepted incomplete or inconsistent group of %d", len(rr))
		}
	}
	if _, err := readRows(strings.NewReader("{")); err == nil {
		t.Fatal("accepted malformed input")
	}
}

func TestRegression(t *testing.T) {
	base, err := rows(t, example())
	if err != nil {
		t.Fatal(err)
	}
	check := func(r record, want string) {
		t.Helper()
		got, err := rows(t, r)
		if err != nil {
			t.Fatal(err)
		}
		var buf bytes.Buffer
		err = compare(&buf, got, base, 10)
		if want == "" {
			if err != nil {
				t.Fatal(err, buf.String())
			}
			return
		}
		if err == nil || !strings.Contains(buf.String()+err.Error(), want) {
			t.Fatalf("expected %s, got %v %s", want, err, buf.String())
		}
	}
	r := example()
	r.Revision = "future"
	r.Sample.TTFT = 110
	r.Sample.DecodeRate = 9
	check(r, "")
	r.Sample.TTFT = 111
	check(r, "ttft_p95_ms")
	r = example()
	r.Sample.DecodeRate = 8
	check(r, "decode_p50_tps")
	r = example()
	r.TextSHA = strings.Repeat("a", 64)
	check(r, "output_changed")
	r = example()
	r.Status.Context = 1024
	check(r, "incompatible")
	// A baseline written before KV types were reported is implicitly f16 on
	// llama, so an explicit f16 run still compares and a quantized one does not.
	r = example()
	r.Status.KV = &infer.KVStats{Type: "f16"}
	check(r, "")
	r.Status.KV = &infer.KVStats{Type: "q8_0"}
	check(r, "incompatible")
	r = example()
	r.Host = "other"
	check(r, "incompatible")
	r = example()
	r.Case = "changed"
	check(r, "groups differ")
	if compare(io.Discard, base, nil, -1) == nil {
		t.Fatal("accepted negative tolerance")
	}
	if percentile([]float64{9, 5, 6, 3}, 50) != 5 || percentile([]float64{9, 5, 6, 3}, 95) != 9 {
		t.Fatal("nearest rank")
	}
}

func TestManifest(t *testing.T) {
	data, err := os.ReadFile("../../benchmark/smoke.json")
	if err != nil {
		t.Fatal(err)
	}
	s, err := parse(data)
	if err != nil || len(s.Cases) != 2 {
		t.Fatal(s, err)
	}
	s.Models = append(s.Models, s.Models[0])
	duplicate, _ := json.Marshal(s)
	for _, b := range [][]byte{duplicate, []byte("{}"), append(data, '{'), bytes.Replace(data, []byte("max_tokens"), []byte("max_toknes"), 1)} {
		if _, err := parse(b); err == nil {
			t.Fatal("accepted invalid manifest")
		}
	}
}
