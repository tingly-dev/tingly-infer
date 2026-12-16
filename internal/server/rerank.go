package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"sort"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	applog "github.com/tingly-dev/tingly-infer/internal/log"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

// maxRerankDocuments bounds one rerank request. Documents above the embedding
// engine's per-call limit are chunked, but the count stays bounded so a tiny
// body cannot fan out into an unbounded number of native calls.
const maxRerankDocuments = maxEmbedInputs

// rerankRequest is a Cohere-style rerank body. documents is Cohere's name and
// texts is TEI's; exactly one may be given. return_documents defaults to false
// as in Cohere's v1 API.
type rerankRequest struct {
	Model           string    `json:"model"`
	Query           string    `json:"query"`
	Documents       []*string `json:"documents"`
	Texts           []*string `json:"texts"`
	TopN            *int      `json:"top_n"`
	ReturnDocuments *bool     `json:"return_documents"`
}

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
	failWith := func(err error) {
		var api *APIError
		if errors.As(err, &api) {
			respond(w, api.Status, errorBodyID(api.Status, api.Message, api.Param, api.Code, trace.ID()))
			return
		}
		fail(400, err.Error())
	}
	var req rerankRequest
	d := json.NewDecoder(http.MaxBytesReader(w, r.Body, 4<<20))
	d.DisallowUnknownFields()
	if err := d.Decode(&req); err != nil {
		failWith(decodeError(err))
		return
	}
	if d.Decode(new(any)) != io.EOF {
		fail(400, "expected a single JSON object")
		return
	}
	model = req.Model
	target, ok := embeddings[req.Model]
	if !ok {
		respond(w, 404, errorBodyID(404, "model unavailable or not embedding-capable, see /v1/models", "model", "model_not_found", trace.ID()))
		return
	}
	if req.Query == "" {
		failWith(invalid("query", "query is required"))
		return
	}
	docs, err := rerankDocuments(req)
	if err != nil {
		failWith(err)
		return
	}
	if req.TopN != nil && (*req.TopN < 1 || *req.TopN > len(docs)) {
		failWith(invalid("top_n", "top_n must be between 1 and the number of documents"))
		return
	}
	trace.Decoded()
	// Embed the query and every document in one ordered list. Chunks keep
	// each native call within the embedding count limit, and the engine
	// further splits them by its token budget.
	texts := make([]string, 0, len(docs)+1)
	texts = append(texts, req.Query)
	texts = append(texts, docs...)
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
	scored := make([]rerankScore, len(docs))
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
	if req.TopN != nil {
		scored = scored[:*req.TopN]
	}
	returnDocs := req.ReturnDocuments != nil && *req.ReturnDocuments
	results := make([]map[string]any, len(scored))
	for i, s := range scored {
		entry := map[string]any{"index": s.index, "relevance_score": s.score}
		if returnDocs {
			entry["document"] = map[string]string{"text": docs[s.index]}
		}
		results[i] = entry
	}
	now := time.Now()
	respond(w, 200, map[string]any{
		"id": fmt.Sprintf("rerank-%d", now.UnixNano()), "model": req.Model, "results": results,
		"usage": map[string]any{"prompt_tokens": tokens, "total_tokens": tokens},
	})
}

// rerankDocuments normalises the documents/texts aliases and enforces the
// per-request count. Empty entries are rejected: they carry no ranking signal
// and the embedding engine would encode special tokens only. A present but
// empty list is still a choice, so sending both aliases is a conflict even
// when one of them is empty.
func rerankDocuments(req rerankRequest) ([]string, error) {
	if req.Documents != nil && req.Texts != nil {
		return nil, invalid("documents", "specify either documents or texts, not both")
	}
	list, param := req.Documents, "documents"
	if req.Texts != nil {
		list, param = req.Texts, "texts"
	}
	if len(list) == 0 {
		return nil, invalid(param, "%s must contain at least one string", param)
	}
	if len(list) > maxRerankDocuments {
		return nil, invalid(param, "%s accepts at most %d entries", param, maxRerankDocuments)
	}
	for _, doc := range list {
		if doc == nil {
			return nil, invalid(param, "%s must contain only strings", param)
		}
		if *doc == "" {
			return nil, invalid(param, "%s entries must not be empty", param)
		}
	}
	out := make([]string, len(list))
	for i, doc := range list {
		out[i] = *doc
	}
	return out, nil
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
		fail(http.StatusGatewayTimeout, "request deadline exceeded")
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
