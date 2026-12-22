package server

import (
	"context"
	"errors"
	"fmt"
	"math"
	"net/http"
	"sort"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	applog "github.com/tingly-dev/tingly-infer/internal/log"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	"github.com/tingly-dev/tingly-infer/protocol"
)

// maxEmbedInputs mirrors the engine's per-request text limit.
const maxEmbedInputs = protocol.MaxEmbedInputs

// handleRerank serves POST /v1/rerank. It embeds the query together with the
// documents through the model's embedding route and ranks by cosine
// similarity. This is embedding-based reranking, not a cross-encoder: it is
// cheap and reuses admission, metrics and tracing, but its quality differs
// from a dedicated reranker.
func handleRerank(w http.ResponseWriter, r *http.Request, embeddings map[string]EmbedRun) {
	started := time.Now()
	sw := &statusWriter{ResponseWriter: w}
	w = sw
	r, trace := beginRequest(w, r)
	model := ""
	defer func() { logEnvelope(r.Context(), "rerank", model, started, sw.status) }()
	fail := func(status int, msg string) { respond(w, status, errorBodyID(status, msg, "", "", trace.ID())) }
	failWith := func(err error) { respondProtocolError(w, trace, err) }
	r.Body = limitBody(w, r.Body, protocol.MaxRerankBodyBytes)
	wire, err := protocol.ParseRerankRequest(r.Body)
	if err != nil {
		failWith(err)
		return
	}
	model = wire.Model
	target, ok := embeddings[wire.Model]
	if !ok {
		respond(w, 404, errorBodyID(404, "model unavailable or not embedding-capable, see /v1/models", "model", "model_not_found", trace.ID()))
		return
	}
	params, err := wire.Resolve()
	if err != nil {
		failWith(err)
		return
	}
	trace.Decoded()
	// Embed the query and every document in one ordered list. Chunks keep
	// each native call within the embedding count limit, and the engine
	// further splits them by its token budget.
	texts := make([]string, 0, len(params.Documents)+1)
	texts = append(texts, params.Query)
	texts = append(texts, params.Documents...)
	vectors, tokens, err := embedAll(r.Context(), target, texts)
	if err != nil {
		writeRerankRunError(w, r, trace, err)
		return
	}
	if len(vectors) != len(texts) {
		fail(500, contracts.ErrBackend.Error())
		return
	}
	query := vectors[0]
	scored := make([]rerankScore, len(params.Documents))
	for i, vec := range vectors[1:] {
		score, err := cosine(query, vec)
		if err != nil {
			fail(500, contracts.ErrBackend.Error())
			return
		}
		scored[i] = rerankScore{index: i, score: score}
	}
	sort.SliceStable(scored, func(i, j int) bool {
		if scored[i].score != scored[j].score {
			return scored[i].score > scored[j].score
		}
		return scored[i].index < scored[j].index
	})
	if params.TopN != nil {
		scored = scored[:*params.TopN]
	}
	results := make([]protocol.RerankResult, len(scored))
	for i, s := range scored {
		results[i] = protocol.RerankResult{Index: s.index, Score: s.score}
		if params.ReturnDocuments {
			results[i].Document = params.Documents[s.index]
			results[i].HasDocument = true
		}
	}
	data, err := protocol.EncodeRerankResponse(time.Now(), wire.Model, results, tokens)
	if err != nil {
		fail(500, contracts.ErrBackend.Error())
		return
	}
	respondBytes(w, 200, data)
}

// embedAll embeds texts in order, splitting the list at the embedding route's
// per-call count limit. The token counts are summed for the response.
func embedAll(ctx context.Context, run EmbedRun, texts []string) ([][]float32, int, error) {
	vectors := make([][]float32, 0, len(texts))
	tokens := 0
	for start := 0; start < len(texts); start += maxEmbedInputs {
		end := min(start+maxEmbedInputs, len(texts))
		// Each chunk is a separate admission and completion; give it its own
		// trace and log id so a chunk failure cannot claim the rerank
		// envelope's outcome.
		chunk := applog.Detach(observe.Detach(ctx))
		result, err := run(chunk, texts[start:end])
		if err != nil {
			return nil, 0, err
		}
		if len(result.Vectors) != end-start {
			return nil, 0, fmt.Errorf("%w: embedding route returned %d vectors for %d texts", contracts.ErrBackend, len(result.Vectors), end-start)
		}
		vectors = append(vectors, result.Vectors...)
		tokens += result.PromptTokens
	}
	return vectors, tokens, nil
}

// rerankScore is one document's position in the input list and its cosine
// similarity to the query.
type rerankScore struct {
	index int
	score float64
}

// cosine returns the cosine similarity of two vectors. The embedding engine
// already L2-normalises pooled vectors, but taking the norms here keeps the
// result correct for any embedding route a caller supplies.
func cosine(a, b []float32) (float64, error) {
	if len(a) != len(b) || len(a) == 0 {
		return 0, fmt.Errorf("vector width %d does not match %d", len(a), len(b))
	}
	var dot, na, nb float64
	for i := range a {
		x, y := float64(a[i]), float64(b[i])
		dot += x * y
		na += x * x
		nb += y * y
	}
	if na == 0 || nb == 0 {
		return 0, nil
	}
	score := dot / math.Sqrt(na*nb)
	// Clamp floating-point drift at the interval endpoints.
	return math.Max(-1, math.Min(1, score)), nil
}

// writeRerankRunError maps an embedding failure to the rerank route's status,
// matching the embeddings and chat routes.
func writeRerankRunError(w http.ResponseWriter, r *http.Request, trace *observe.Trace, err error) {
	fail := func(status int, msg string) { respond(w, status, errorBodyID(status, msg, "", "", trace.ID())) }
	if errors.Is(r.Context().Err(), context.DeadlineExceeded) {
		fail(protocol.StatusGatewayTimeout, "request deadline exceeded")
		return
	}
	if r.Context().Err() != nil {
		return
	}
	if errors.Is(err, scheduler.ErrBusy) {
		w.Header().Set("Retry-After", "1")
		fail(429, err.Error())
		return
	}
	if errors.Is(err, contracts.ErrBackend) {
		fail(500, contracts.ErrBackend.Error())
		return
	}
	fail(400, err.Error())
}
