package observe

import (
	"context"
	"errors"
	"io"
	"math"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestExpositionFormat(t *testing.T) {
	var x Exposition
	tricky := "a\"b\\c\nd"
	x.Counter("t_requests_total", "Requests.\nSecond line \\ slash.", 3, Label{"model", tricky}, Label{"replica", "0"})
	x.Gauge("t_up", "Up.", 1, Label{"model", "m"})
	x.Counter("t_requests_total", "ignored", 4, Label{"model", "n"}, Label{"replica", "1"})
	h := newHistogram(1, 2, 4)
	for _, v := range []float64{0.5, 1, 1.5, 3, 9, math.NaN()} {
		h.observe(v)
	}
	x.Histogram("t_wait_seconds", "Wait.", h, Label{"model", "m"})
	x.Gauge("t_empty", "never sampled", 0)
	x.families[len(x.families)-1].series = nil // families without samples are skipped

	var b strings.Builder
	n, err := x.WriteTo(&b)
	if err != nil || n != int64(b.Len()) {
		t.Fatal(n, err)
	}
	out := b.String()
	samples, types, err := ParseText(strings.NewReader(out))
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	if types["t_requests_total"] != "counter" || types["t_up"] != "gauge" || types["t_wait_seconds"] != "histogram" || len(types) != 3 {
		t.Fatal(types)
	}
	if !strings.Contains(out, `# HELP t_requests_total Requests.\nSecond line \\ slash.`) {
		t.Fatal(out)
	}
	get := func(name string, match map[string]string) float64 {
		t.Helper()
	next:
		for _, s := range samples {
			if s.Name != name {
				continue
			}
			for k, v := range match {
				if s.Labels[k] != v {
					continue next
				}
			}
			return s.Value
		}
		t.Fatalf("missing %s %v", name, match)
		return 0
	}
	if get("t_requests_total", map[string]string{"model": tricky}) != 3 || get("t_requests_total", map[string]string{"model": "n"}) != 4 {
		t.Fatal("counter values or label escaping")
	}
	want := map[string]float64{"1": 2, "2": 3, "4": 4, "+Inf": 5}
	for le, n := range want {
		if got := get("t_wait_seconds_bucket", map[string]string{"le": le}); got != n {
			t.Fatalf("bucket %s = %v, want %v", le, got, n)
		}
	}
	if get("t_wait_seconds_count", nil) != 5 || get("t_wait_seconds_sum", nil) != 15 {
		t.Fatal("histogram sum or count")
	}
}

func TestParseTextRejectsMalformed(t *testing.T) {
	for _, in := range []string{
		"# TYPE a gauge\nb 1\n",                      // sample outside family
		"# TYPE a gauge\na{x=\"1} 1\n",               // unterminated
		"# TYPE a gauge\na 1\n# TYPE a gauge\na 2\n", // repeated family
		"# TYPE a summary\na 1\n",
		"# TYPE a gauge\na{x=\"\\t\"} 1\n",
		"# TYPE a gauge\na one\n",
	} {
		if _, _, err := ParseText(strings.NewReader(in)); err == nil {
			t.Errorf("accepted %q", in)
		}
	}
}

func TestRecorderDistributions(t *testing.T) {
	var r Recorder
	r.Record(context.Background(), Sample{Outcome: "ok", Queue: 20, Total: 300, TTFT: 150, DecodeRate: 40, Prompt: 100, Output: 9})
	r.Record(context.Background(), Sample{Outcome: "busy", Queue: 2000, Total: 2000})
	d := r.Distributions()
	if d.QueueWait.Count != 2 || d.Duration.Count != 2 || d.TTFT.Count != 1 || d.DecodeRate.Count != 1 || d.PromptTokens.Count != 1 || d.CompletionTokens.Count != 1 {
		t.Fatal(d)
	}
	if d.TTFT.Sum != 0.15 || d.PromptTokens.Sum != 100 || d.CompletionTokens.Sum != 9 {
		t.Fatal(d.TTFT.Sum, d.PromptTokens.Sum)
	}
	d.QueueWait.Counts[0] = 99 // the snapshot is a copy
	if r.Distributions().QueueWait.Counts[0] == 99 {
		t.Fatal("snapshot aliases recorder")
	}
	var nilRec *Recorder
	called := false
	nilRec.Record(WithObserver(context.Background(), func(Sample) { called = true }), Sample{})
	if !called || nilRec.Snapshot().Requests != 0 || nilRec.Distributions().QueueWait.Count != 0 {
		t.Fatal("nil recorder")
	}
}

func TestServeAndKindConflict(t *testing.T) {
	w := httptest.NewRecorder()
	Serve(w, func(w io.Writer) error { io.WriteString(w, "partial"); return errors.New("boom") })
	if w.Code != 500 || strings.Contains(w.Body.String(), "partial") {
		t.Fatal(w.Code, w.Body.String())
	}
	w = httptest.NewRecorder()
	Serve(w, func(w io.Writer) error { _, err := io.WriteString(w, "a 1\n"); return err })
	if w.Code != 200 || w.Header().Get("Content-Type") != ContentType || w.Body.String() != "a 1\n" {
		t.Fatal(w.Code, w.Header(), w.Body.String())
	}
	defer func() {
		if recover() == nil {
			t.Fatal("kind conflict accepted")
		}
	}()
	var x Exposition
	x.Gauge("a", "", 1)
	x.Counter("a", "", 1)
}
