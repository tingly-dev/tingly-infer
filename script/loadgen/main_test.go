package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"
)

func testConfig(args ...string) config {
	c, err := parse(append([]string{"-model", "m", "-quiet"}, args...))
	if err != nil {
		panic(err)
	}
	return c
}

func TestPlanDeterministic(t *testing.T) {
	c := testConfig("-n", "50", "-c", "3", "-session-rate", "0.5", "-cancel-rate", "0.3", "-long-rate", "0.5", "-users", "2")
	a, b := plan(c), plan(c)
	if !reflect.DeepEqual(a, b) {
		t.Fatal("same seed gave different plans")
	}
	n, long, cancel, session := 0, 0, 0, 0
	for i, reqs := range a {
		if want := 16 + min(1, max(0, 2-i)); len(reqs) != want {
			t.Fatal("uneven split", i, len(reqs))
		}
		for j, q := range reqs {
			n++
			if q.Long {
				long++
			}
			if q.CancelAfter > 0 {
				cancel++
			}
			if q.Session {
				session++
			}
			// Turns of one conversation are consecutive and start at zero.
			if j > 0 && q.Conv == reqs[j-1].Conv && q.Turn != reqs[j-1].Turn+1 || q.Turn > 0 && (j == 0 || reqs[j-1].Conv != q.Conv) {
				t.Fatal("broken conversation order", q)
			}
		}
	}
	if n != 50 || long == 0 || long == n || cancel == 0 || session == 0 {
		t.Fatal(n, long, cancel, session)
	}
	c.Seed = 2
	if reflect.DeepEqual(a, plan(c)) {
		t.Fatal("seed ignored")
	}
}

func TestParseRejects(t *testing.T) {
	for _, args := range [][]string{
		{}, {"-model", "m", "-n", "0"}, {"-model", "m", "-cancel-rate", "2"}, {"-model", "m", "-cancel-min", "2s", "-cancel-max", "1s"},
		{"-model", "m", "-users", "-1"}, {"-model", "m", "-cancel-rate", "0.5", "-cancel-max", "0"},
	} {
		if _, err := parse(args); err == nil {
			t.Fatal("accepted", args)
		}
	}
}

func TestDryRunPrintsPlan(t *testing.T) {
	c := testConfig("-n", "8", "-c", "2", "-session-rate", "1", "-dry-run")
	var out bytes.Buffer
	describe(&out, c, plan(c))
	for _, want := range []string{"plan: 8 requests", "session turns", "client=0 conv=0 turn=0 session=true"} {
		if !strings.Contains(out.String(), want) {
			t.Fatalf("missing %q in\n%s", want, out.String())
		}
	}
}

func TestPercentile(t *testing.T) {
	var d []time.Duration
	for i := 1; i <= 100; i++ {
		d = append(d, time.Duration(i)*time.Millisecond)
	}
	if percentile(d, .5) != 50 || percentile(d, .95) != 95 || percentile(nil, .5) != 0 || percentile(d[:1], .95) != 1 {
		t.Fatal(percentile(d, .5), percentile(d, .95))
	}
}

// fakeWorker speaks the worker's chat schema: it checks credentials,
// identities and session handles, streams two chunks, and fails every
// request whose prompt asks for it.
type fakeWorker struct {
	mu       sync.Mutex
	sessions map[string]int // handle to turns seen
	next     int
	errors   []string
}

func (f *fakeWorker) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	fail := func(code int) { w.WriteHeader(code); io.WriteString(w, `{"error":{}}`) }
	if r.Header.Get("Authorization") != "Bearer k" || r.Header.Get("X-Tingly-Infer-User") == "" {
		f.mu.Lock()
		f.errors = append(f.errors, "missing credential or identity")
		f.mu.Unlock()
		fail(401)
		return
	}
	var req struct {
		Messages []struct{ Role, Content string }
		Stream   bool
	}
	json.NewDecoder(r.Body).Decode(&req)
	f.mu.Lock()
	key := r.Header.Get("X-Tingly-Infer-Session")
	switch {
	case key == "new":
		f.next++
		key = fmt.Sprint("h", f.next)
		f.sessions[key] = 0
	case key != "":
		if _, ok := f.sessions[key]; !ok {
			f.mu.Unlock()
			fail(409)
			return
		}
		// History must grow by the previous reply and a new prompt.
		if want := 2*f.sessions[key] + 1; len(req.Messages) != want {
			f.errors = append(f.errors, fmt.Sprintf("session %s sent %d messages, want %d", key, len(req.Messages), want))
		}
	}
	if key != "" {
		f.sessions[key]++
		w.Header().Set("X-Tingly-Infer-Session", key)
	}
	f.mu.Unlock()
	if strings.Contains(req.Messages[len(req.Messages)-1].Content, "copper") {
		fail(429)
		return
	}
	time.Sleep(2 * time.Millisecond)
	if !req.Stream {
		json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{"message": map[string]string{"content": "ok"}}}, "usage": map[string]any{"completion_tokens": 2}})
		return
	}
	for _, ev := range []string{`{"choices":[{"delta":{"role":"assistant","content":""}}]}`, `{"choices":[{"delta":{"content":"o"}}]}`, `{"choices":[{"delta":{"content":"k"}}]}`,
		`{"choices":[],"usage":{"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":3}}}`, `[DONE]`} {
		fmt.Fprintf(w, "data: %s\n\n", ev)
		w.(http.Flusher).Flush()
	}
}

func TestExecuteAgainstFakeWorker(t *testing.T) {
	f := &fakeWorker{sessions: map[string]int{}}
	srv := httptest.NewServer(f)
	defer srv.Close()
	for _, stream := range []string{"true", "false"} {
		c := testConfig("-url", srv.URL, "-n", "40", "-c", "4", "-session-rate", "1", "-turns", "4", "-users", "2", "-short-words", "3", "-stream="+stream)
		c.Key = "k"
		p := plan(c)
		rep := execute(context.Background(), c, p, io.Discard)
		f.mu.Lock()
		if len(f.errors) > 0 {
			t.Fatal(f.errors)
		}
		f.mu.Unlock()
		rejected := 0
		for _, reqs := range p {
			for _, q := range reqs {
				if strings.Contains(q.Prompt, "copper") {
					rejected++
				}
			}
		}
		if rep.Requests != 40 || rep.OK+rep.Status["429"] != 40 || rep.Status["429"] != rejected || rep.OK == 0 {
			t.Fatal(stream, rep)
		}
		if rep.Latencyp50 <= 0 || rep.Latencyp95 < rep.Latencyp50 || rep.RequestsPerSec <= 0 || rep.TokensPerSec <= 0 {
			t.Fatal(stream, rep)
		}
		// TTFT exists only for streams; JSON responses report latency alone.
		if stream == "true" && (rep.TTFTp50 <= 0 || rep.TTFTp95 < rep.TTFTp50 || rep.Latencyp95 < rep.TTFTp50) || stream == "false" && rep.TTFTp50 != 0 {
			t.Fatal(stream, rep)
		}
		if stream == "true" && rep.CacheHits != rep.OK {
			t.Fatal("usage chunk not read", rep)
		}
	}
}

func TestCancellation(t *testing.T) {
	block := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-r.Context().Done():
		case <-block:
		}
	}))
	defer srv.Close()
	defer close(block)
	c := testConfig("-url", srv.URL, "-n", "4", "-c", "2", "-cancel-rate", "1", "-cancel-min", "1ms", "-cancel-max", "5ms")
	rep := execute(context.Background(), c, plan(c), io.Discard)
	if rep.Status["canceled"] != 4 || rep.OK != 0 {
		t.Fatal(rep)
	}
	// A request that outlives -timeout before its planned cancel is a timeout.
	c = testConfig("-url", srv.URL, "-n", "2", "-c", "1", "-cancel-rate", "1", "-cancel-min", "1s", "-cancel-max", "1s", "-timeout", "5ms")
	if rep := execute(context.Background(), c, plan(c), io.Discard); rep.Status["timeout"] != 2 {
		t.Fatal(rep)
	}
}

func TestProgressLine(t *testing.T) {
	var b bytes.Buffer
	progress(&b, 5, 10, 4, time.Now().Add(-time.Second))
	if s := b.String(); !strings.HasPrefix(s, "\r 50%|") || !strings.Contains(s, "5/10") || !strings.Contains(s, "ok=4 err=1") {
		t.Fatal(s)
	}
}
