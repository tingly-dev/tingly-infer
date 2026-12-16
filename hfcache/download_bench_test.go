package hfcache

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sort"
	"strings"
	"sync"
	"testing"
	"time"
)

// slowHub serves a synthetic multi-shard model. Metadata is instant; every
// resolve/ response waits latency and then streams payload in chunks with a
// per-chunk delay, so wall time is dominated by time spent inside each file
// request. That makes overlap between files measurable and repeatable without
// depending on the network.
type slowHub struct {
	sha       string
	payload   map[string][]byte
	latency   time.Duration
	chunk     int
	chunkWait time.Duration

	mu       sync.Mutex
	start    time.Time
	inFlight int
	maxInFl  int
	spans    []fileSpan
}

type fileSpan struct {
	name       string
	start, end time.Duration
}

func (h *slowHub) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	switch {
	case strings.HasPrefix(r.URL.Path, "/api/models/org/name/revision/"):
		json.NewEncoder(w).Encode(map[string]string{"sha": h.sha})
	case strings.HasPrefix(r.URL.Path, "/api/models/org/name/tree/"):
		h.writeTree(w)
	case strings.HasPrefix(r.URL.Path, "/org/name/resolve/"+h.sha+"/"):
		name := strings.TrimPrefix(r.URL.Path, "/org/name/resolve/"+h.sha+"/")
		body, ok := h.payload[name]
		if !ok {
			http.NotFound(w, r)
			return
		}
		start := time.Now()
		h.enter()
		defer h.leave(name, start)
		time.Sleep(h.latency)
		w.Header().Set("Content-Length", fmt.Sprint(len(body)))
		w.WriteHeader(http.StatusOK)
		flusher, _ := w.(http.Flusher)
		for off := 0; off < len(body); off += h.chunk {
			end := off + h.chunk
			if end > len(body) {
				end = len(body)
			}
			if _, err := w.Write(body[off:end]); err != nil {
				return
			}
			if flusher != nil {
				flusher.Flush()
			}
			if end < len(body) {
				time.Sleep(h.chunkWait)
			}
		}
	default:
		http.NotFound(w, r)
	}
}

func (h *slowHub) enter() {
	h.mu.Lock()
	h.inFlight++
	if h.inFlight > h.maxInFl {
		h.maxInFl = h.inFlight
	}
	h.mu.Unlock()
}

func (h *slowHub) leave(name string, start time.Time) {
	now := time.Now()
	h.mu.Lock()
	h.inFlight--
	h.spans = append(h.spans, fileSpan{name: name, start: start.Sub(h.start), end: now.Sub(h.start)})
	h.mu.Unlock()
}

func (h *slowHub) writeTree(w http.ResponseWriter) {
	names := make([]string, 0, len(h.payload))
	for name := range h.payload {
		names = append(names, name)
	}
	sort.Strings(names)
	var entries []map[string]any
	for _, name := range names {
		body := h.payload[name]
		e := map[string]any{"type": "file", "path": name, "size": len(body)}
		if strings.HasSuffix(name, ".safetensors") {
			sum := sha256.Sum256(body)
			e["lfs"] = map[string]any{"oid": hex.EncodeToString(sum[:]), "size": len(body)}
		}
		entries = append(entries, e)
	}
	json.NewEncoder(w).Encode(entries)
}

func newSlowHub(shards, payloadBytes int) *slowHub {
	h := &slowHub{
		sha: testSHA, payload: map[string][]byte{},
		latency: 20 * time.Millisecond, chunk: 128 << 10, chunkWait: 15 * time.Millisecond,
	}
	h.payload["config.json"] = []byte(`{"model_type":"qwen2"}`)
	h.payload["tokenizer.json"] = []byte(`{"model":{"type":"BPE"}}`)
	h.payload["tokenizer_config.json"] = []byte(`{"tokenizer_class":"Qwen2Tokenizer"}`)
	index := struct {
		WeightMap map[string]string `json:"weight_map"`
	}{WeightMap: map[string]string{}}
	for i := 1; i <= shards; i++ {
		name := fmt.Sprintf("model-%08d-of-%08d.safetensors", i, shards)
		body := make([]byte, payloadBytes)
		for j := range body {
			body[j] = byte(i*31 + j*7)
		}
		h.payload[name] = body
		index.WeightMap[fmt.Sprintf("layer.%d.weight", i)] = name
	}
	b, _ := json.Marshal(index)
	h.payload["model.safetensors.index.json"] = b
	return h
}

// waitIdle waits until no handler is mid-response, so counters and spans are
// read after every request has been accounted for.
func (h *slowHub) waitIdle(timeout time.Duration) {
	deadline := time.Now().Add(timeout)
	for {
		h.mu.Lock()
		n := h.inFlight
		h.mu.Unlock()
		if n == 0 || time.Now().After(deadline) {
			return
		}
		time.Sleep(time.Millisecond)
	}
}

func (h *slowHub) reset() {
	h.waitIdle(200 * time.Millisecond)
	h.mu.Lock()
	h.inFlight, h.maxInFl = 0, 0
	h.spans = nil
	h.start = time.Now()
	h.mu.Unlock()
}

func BenchmarkDownloadShards(b *testing.B) {
	for _, tc := range []struct {
		name string
		conc int
	}{
		{"sequential", 1},
		{"default", 0},
		{"wide", MaxConcurrency},
	} {
		b.Run(tc.name, func(b *testing.B) {
			benchDownloadShards(b, tc.conc)
		})
	}
}

func benchDownloadShards(b *testing.B, conc int) {
	const shards, payload = 8, 1 << 20
	h := newSlowHub(shards, payload)
	srv := httptest.NewServer(h)
	b.Cleanup(srv.Close)
	total := 0
	for _, body := range h.payload {
		total += len(body)
	}
	b.SetBytes(int64(total))
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		b.StopTimer()
		root := b.TempDir()
		h.reset()
		b.StartTimer()
		res, err := Resolve(b.Context(), "org/name", Options{CacheDir: root, Endpoint: srv.URL, Concurrency: conc})
		if err != nil {
			b.Fatal(err)
		}
		if res.Source != FromDownload {
			b.Fatalf("source = %s", res.Source)
		}
		b.StopTimer()
		h.waitIdle(200 * time.Millisecond)
		h.mu.Lock()
		spans := append([]fileSpan(nil), h.spans...)
		peak := h.maxInFl
		h.mu.Unlock()
		sort.Slice(spans, func(i, j int) bool { return spans[i].start < spans[j].start })
		base := spans[0].start
		for _, s := range spans {
			b.Logf("%-44s start=%5dms end=%5dms", s.name, (s.start - base).Milliseconds(), (s.end - base).Milliseconds())
		}
		b.Logf("peak concurrent file requests: %d", peak)
		b.StartTimer()
	}
}
