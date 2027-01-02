package runtime

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
)

// cosine returns the cosine similarity of two equal-length vectors.
func cosine(a, b []float32) float64 {
	var ab, aa, bb float64
	for i := range a {
		ab += float64(a[i]) * float64(b[i])
		aa += float64(a[i]) * float64(a[i])
		bb += float64(b[i]) * float64(b[i])
	}
	return ab / math.Sqrt(aa*bb)
}

// batchShapeTolerance bounds 1-cosine between the vectors one text gets in
// differently shaped native calls. Sequences in a batch are independent
// (non-causal attention is masked per sequence and pooling is per sequence),
// but ggml picks kernels by batch shape: one 4-token text and a 32-sequence
// call can take different matmul and attention paths (on Apple silicon, for
// example, int8 matrix-multiply dot products or Metal's mat-mat vs mat-vec
// kernels), and float reductions in another order round differently. On
// linux-amd64 CPU b13368 and b13865 the vectors are bit-identical; on darwin-arm64 they
// differed by more than 1e-6 (task validate on M2 Max, 2026-12-29). Kernel
// selection is the likely cause, not yet confirmed by a measurement there;
// the test logs the measured 1-cosine so the next Mac run reports its size. 1e-3 is far above that rounding
// and far below any semantic difference: the nearest neighbours in these
// tests ("sentence 0" vs "sentence 1", the two guitar sentences) sit at
// 1-cosine ≈ 0.12–0.2, so a real batching bug (a vector from the wrong
// sequence, a sequence split across ubatches, wrong pooling) still fails.
const batchShapeTolerance = 1e-3

// sameVector checks that got (a text embedded alone) matches want (the same
// text inside a batch) within batchShapeTolerance and is closer to want than
// to every neighbour vector of that batch.
func sameVector(t *testing.T, label string, got, want []float32, neighbours [][]float32) {
	t.Helper()
	diff := 1 - cosine(got, want)
	t.Logf("%s: 1-cosine %.3g", label, diff)
	if !(diff <= batchShapeTolerance) { // NaN from a zero or broken vector fails too
		t.Fatalf("%s: vector changed by 1-cosine %.3g (tolerance %g)", label, diff, batchShapeTolerance)
	}
	for i, n := range neighbours {
		if other := 1 - cosine(got, n); other <= diff {
			t.Fatalf("%s: vector is as close to neighbour %d (1-cosine %.3g) as to itself (%.3g)", label, i+1, other, diff)
		}
	}
}

// TestRealEmbed loads a small encoder-only embedding model through the llama
// backend. It checks semantic ordering, normalisation, determinism, batch
// independence and the HTTP shape. Set TINGLY_EMBED to a bge or MiniLM GGUF and
// YZMA_LIB to the llama.cpp directory.
func TestRealEmbed(t *testing.T) {
	lib, path := testassets.Getenv("YZMA_LIB"), testassets.Getenv("TINGLY_EMBED")
	if lib == "" || path == "" {
		testassets.Skip(t, "set TINGLY_EMBED and YZMA_LIB")
	}
	r, err := Open(path, CPUOptions{Backend: "llama", Library: lib, Context: 512})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	caps := r.Capabilities()
	if !caps.Embedding || !caps.EmbeddingOnly {
		t.Fatalf("capabilities %+v", caps)
	}
	info := r.ModelInfo()
	if info.Architecture == "" || info.Pooling == "" || info.EmbeddingDim <= 0 {
		t.Fatalf("info %+v", info)
	}
	texts := []string{
		"A man is playing a guitar.",
		"A person performs music on a guitar.",
		"The stock market fell sharply on Tuesday.",
	}
	ctx := context.Background()
	first, usage, err := r.Embed(ctx, texts)
	if err != nil {
		t.Fatal(err)
	}
	if len(first) != len(texts) || usage.InputTokens < len(texts) {
		t.Fatalf("vectors %d usage %+v", len(first), usage)
	}
	for i, vec := range first {
		if len(vec) != info.EmbeddingDim {
			t.Fatalf("vector %d width %d, want %d", i, len(vec), info.EmbeddingDim)
		}
		var norm float64
		for _, v := range vec {
			norm += float64(v) * float64(v)
		}
		if math.Abs(math.Sqrt(norm)-1) > 1e-4 {
			t.Fatalf("vector %d norm %f", i, math.Sqrt(norm))
		}
	}
	close, far := cosine(first[0], first[1]), cosine(first[0], first[2])
	if close <= far {
		t.Fatalf("related %.4f is not closer than unrelated %.4f", close, far)
	}
	t.Logf("cos(related)=%.4f cos(unrelated)=%.4f tokens=%d", close, far, usage.InputTokens)

	// A repeated call is deterministic on the same model.
	again, _, err := r.Embed(ctx, texts)
	if err != nil {
		t.Fatal(err)
	}
	for i := range first {
		for j := range first[i] {
			if first[i][j] != again[i][j] {
				t.Fatalf("run %d vector %d differs at %d", 2, i, j)
			}
		}
	}
	// Batch neighbours do not change a sequence's vector beyond kernel
	// rounding (see sameVector).
	single, _, err := r.Embed(ctx, texts[:1])
	if err != nil {
		t.Fatal(err)
	}
	sameVector(t, "3-text batch vs alone", single[0], first[0], first[1:])
	// Infer adds no instruction prefix: the caller's text reaches the model
	// byte for byte, so prefixing changes the vector.
	prefixed, _, err := r.Embed(ctx, []string{"Represent this sentence for searching relevant passages: " + texts[0]})
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(cosine(prefixed[0], first[0])-1) < 1e-6 {
		t.Fatal("instruction prefix had no effect; input may have been rewritten")
	}
	// Chat is unavailable on an encoder-only checkpoint.
	if _, err := r.Chat(ctx, []contracts.Message{{Role: "user", Content: "hi"}}, contracts.ChatOptions{MaxTokens: 2}, nil); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("chat on embedding model: %v", err)
	}
	if m := r.Metrics(); m.EmbeddingRequests < 4 || m.EmbeddingTokens == 0 {
		t.Fatalf("metrics %+v", m)
	}
	start := time.Now()
	for range 20 {
		if _, _, err := r.Embed(ctx, texts); err != nil {
			t.Fatal(err)
		}
	}
	per := time.Since(start) / 20
	t.Logf("3-text/29-token batch: avg %v (%.1f texts/s)", per, 3/per.Seconds())
	// A request beyond llama.cpp's 256-sequence limit is split into several
	// native calls without changing order or vector width.
	many := make([]string, 300)
	for i := range many {
		many[i] = "sentence " + strconv.Itoa(i)
	}
	manyV, manyUsage, err := r.Embed(ctx, many)
	if err != nil || len(manyV) != len(many) || manyUsage.InputTokens == 0 {
		t.Fatalf("large batch: %v %+v", err, manyUsage)
	}
	for i, vec := range manyV {
		if len(vec) != info.EmbeddingDim {
			t.Fatalf("large batch vector %d width %d", i, len(vec))
		}
	}
	first, _, err = r.Embed(ctx, many[:1])
	if err != nil {
		t.Fatal(err)
	}
	sameVector(t, "split batch vs alone", first[0], manyV[0], manyV[1:3])
	t.Logf("300-text batch tokens=%d", manyUsage.InputTokens)

	// Long inputs fit the model window and a multi-sequence batch.
	long := strings.Repeat("information retrieval ", 60)
	longV, longUsage, err := r.Embed(ctx, []string{long, long + "search"})
	if err != nil || len(longV) != 2 || longUsage.InputTokens > 512 {
		t.Fatalf("long batch: %v %+v", err, longUsage)
	}
	t.Logf("long batch tokens=%d", longUsage.InputTokens)

	// HTTP shape: a string input and a batch.
	h := r.Handler()
	post := func(body string) *httptest.ResponseRecorder {
		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/embeddings", strings.NewReader(body)))
		return w
	}
	w := post(`{"model":"` + r.ID() + `","input":["` + texts[0] + `","` + texts[1] + `"],"encoding_format":"float"}`)
	if w.Code != 200 {
		t.Fatalf("http %d: %s", w.Code, w.Body.String())
	}
	var out struct {
		Object string `json:"object"`
		Model  string `json:"model"`
		Data   []struct {
			Object    string    `json:"object"`
			Index     int       `json:"index"`
			Embedding []float32 `json:"embedding"`
		} `json:"data"`
		Usage struct {
			Prompt int `json:"prompt_tokens"`
			Total  int `json:"total_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	if out.Object != "list" || out.Model != r.ID() || len(out.Data) != 2 || out.Data[0].Object != "embedding" || out.Data[1].Index != 1 || out.Usage.Prompt == 0 || out.Usage.Total != out.Usage.Prompt {
		t.Fatalf("response %s", w.Body.String())
	}
	// /v1/models advertises the capability and not chat.
	w = httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("GET", "/v1/models", nil))
	var list struct {
		Data []struct {
			ID   string `json:"id"`
			Caps struct {
				Chat       bool `json:"chat"`
				Embeddings bool `json:"embeddings"`
			} `json:"capabilities"`
		} `json:"data"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &list); err != nil || len(list.Data) != 1 || list.Data[0].Caps.Chat || !list.Data[0].Caps.Embeddings {
		t.Fatalf("models %s: %v", w.Body.String(), err)
	}
	w = httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"`+r.ID()+`","messages":[{"role":"user","content":"hi"}]}`)))
	if w.Code != 404 {
		t.Fatalf("chat route on embedding model: %d %s", w.Code, w.Body.String())
	}
}

// TestRealEmbedIsolated loads the same encoder-only checkpoint in-process and
// in a supervised worker, compares the vectors within float tolerance, then
// kills the worker and checks that the next batch waits for the restart. Set
// TINGLY_EMBED to a bge or MiniLM GGUF and YZMA_LIB to the llama.cpp directory.
func TestRealEmbedIsolated(t *testing.T) {
	lib, path := testassets.Getenv("YZMA_LIB"), testassets.Getenv("TINGLY_EMBED")
	if lib == "" || path == "" {
		testassets.Skip(t, "set TINGLY_EMBED and YZMA_LIB")
	}
	texts := []string{
		"A man is playing a guitar.",
		"A person performs music on a guitar.",
		"The stock market fell sharply on Tuesday.",
	}
	ctx := context.Background()
	inProc, err := Open(path, CPUOptions{Backend: "llama", Library: lib, Context: 512})
	if err != nil {
		t.Fatal(err)
	}
	want, wantUsage, err := inProc.Embed(ctx, texts)
	if err != nil {
		t.Fatal(err)
	}
	inProc.Close()

	iso, err := Open(path, CPUOptions{Backend: "llama", Library: lib, Context: 512,
		Isolation: &Isolation{HangTimeout: time.Minute, LoadTimeout: 2 * time.Minute}})
	if err != nil {
		t.Fatal(err)
	}
	defer iso.Close()
	if !iso.Capabilities().EmbeddingOnly {
		t.Fatalf("capabilities %+v", iso.Capabilities())
	}
	got, gotUsage, err := iso.Embed(ctx, texts)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != len(want) || gotUsage.InputTokens != wantUsage.InputTokens {
		t.Fatalf("isolated %d vectors %+v, in-process %d %+v", len(got), gotUsage, len(want), wantUsage)
	}
	for i := range want {
		if len(got[i]) != len(want[i]) {
			t.Fatalf("vector %d width %d, want %d", i, len(got[i]), len(want[i]))
		}
		var maxDiff float64
		for j := range want[i] {
			maxDiff = max(maxDiff, math.Abs(float64(got[i][j]-want[i][j])))
		}
		if maxDiff > 1e-5 || math.Abs(cosine(got[i], want[i])-1) > 1e-6 {
			t.Fatalf("vector %d differs by %g (cosine %.9f)", i, maxDiff, cosine(got[i], want[i]))
		}
		if i == 0 {
			t.Logf("isolated vector 0 vs in-process: max|delta|=%g cosine=%.9f", maxDiff, cosine(got[i], want[i]))
		}
	}
	t.Logf("isolated vectors match in-process (tokens=%d)", gotUsage.InputTokens)

	// Chat is rejected on the isolated encoder-only checkpoint.
	if _, err := iso.Chat(ctx, []contracts.Message{{Role: "user", Content: "hi"}}, contracts.ChatOptions{MaxTokens: 2}, nil); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("chat on embedding model: %v", err)
	}

	// Kill the worker between batches: the crash path is the same one a
	// native fault mid-embedding takes. The next call waits for the restart.
	pid := iso.Status().Worker.PID
	iso.ep.remote.worker.Kill()
	for deadline := time.Now().Add(30 * time.Second); iso.Status().Worker.Crashes == 0; time.Sleep(10 * time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatal("worker did not report the crash")
		}
	}
	if _, _, err := iso.Embed(ctx, texts); !errors.Is(err, ErrWorker) && err != nil {
		// The kill can land between calls, in which case the request simply
		// waits for the restart instead of failing. Both are valid.
		t.Fatalf("first call after kill: %v", err)
	}
	restarted, restartedUsage, err := iso.Embed(ctx, texts)
	if err != nil {
		t.Fatal(err)
	}
	if restartedUsage.InputTokens != wantUsage.InputTokens {
		t.Fatalf("usage after restart %+v", restartedUsage)
	}
	for i := range want {
		if math.Abs(cosine(restarted[i], want[i])-1) > 1e-6 {
			t.Fatalf("vector %d changed after restart", i)
		}
	}
	st := iso.Status()
	if st.Worker == nil || st.Worker.Crashes != 1 || st.Worker.Restarts != 1 || st.Worker.State != "ready" || st.Worker.PID == pid {
		t.Fatalf("%+v", st.Worker)
	}
}

// TestRealEmbedBatchLimit checks that an input over the configured native
// batch limit is rejected before decoding. Set TINGLY_EMBED and YZMA_LIB.
func TestRealEmbedBatchLimit(t *testing.T) {
	lib, path := testassets.Getenv("YZMA_LIB"), testassets.Getenv("TINGLY_EMBED")
	if lib == "" || path == "" {
		testassets.Skip(t, "set TINGLY_EMBED and YZMA_LIB")
	}
	r, err := Open(path, CPUOptions{Backend: "llama", Library: lib, Context: 512, BatchTokens: 8})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	_, _, err = r.Embed(context.Background(), []string{"one two three four five six seven eight nine ten"})
	if err == nil || !strings.Contains(err.Error(), "limit 8") {
		t.Fatal(err)
	}
	if m := r.Metrics(); m.EmbeddingFailed != 1 || m.EmbeddingRequests != 1 {
		t.Fatalf("metrics %+v", m)
	}
}

// BenchmarkRealEmbed measures a 3-text batch after the model is loaded. The
// context is created per request, so this includes llama context allocation.
func BenchmarkRealEmbed(b *testing.B) {
	lib, path := testassets.Getenv("YZMA_LIB"), testassets.Getenv("TINGLY_EMBED")
	if lib == "" || path == "" {
		testassets.Skip(b, "set TINGLY_EMBED and YZMA_LIB")
	}
	r, err := Open(path, CPUOptions{Backend: "llama", Library: lib, Context: 512})
	if err != nil {
		b.Fatal(err)
	}
	defer r.Close()
	texts := []string{
		"A man is playing a guitar.",
		"A person performs music on a guitar.",
		"The stock market fell sharply on Tuesday.",
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, _, err := r.Embed(context.Background(), texts); err != nil {
			b.Fatal(err)
		}
	}
}
