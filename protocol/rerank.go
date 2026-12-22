package protocol

import "io"

// RerankRequest is a Cohere-style rerank body. documents is Cohere's name and
// texts is TEI's; exactly one may be given. return_documents defaults to false
// as in Cohere's v1 API.
type RerankRequest struct {
	Model           string    `json:"model"`
	Query           string    `json:"query"`
	Documents       []*string `json:"documents"`
	Texts           []*string `json:"texts"`
	TopN            *int      `json:"top_n"`
	ReturnDocuments *bool     `json:"return_documents"`
}

// ParseRerankRequest decodes one rerank body.
func ParseRerankRequest(r io.Reader) (RerankRequest, error) {
	var req RerankRequest
	if err := DecodeJSON(r, MaxRerankBodyBytes, &req); err != nil {
		return RerankRequest{}, err
	}
	return req, nil
}

// RerankParams are the validated values of one rerank request.
type RerankParams struct {
	Query     string
	Documents []string
	TopN      *int
	// ReturnDocuments is the defaulted return_documents flag.
	ReturnDocuments bool
}

// Resolve validates the request after the caller has resolved the model.
func (r RerankRequest) Resolve() (RerankParams, error) {
	var p RerankParams
	if r.Query == "" {
		return p, Invalid("query", "query is required")
	}
	docs, err := r.documents()
	if err != nil {
		return p, err
	}
	if r.TopN != nil && (*r.TopN < 1 || *r.TopN > len(docs)) {
		return p, Invalid("top_n", "top_n must be between 1 and the number of documents")
	}
	p.Query, p.Documents, p.TopN = r.Query, docs, r.TopN
	p.ReturnDocuments = r.ReturnDocuments != nil && *r.ReturnDocuments
	return p, nil
}

// documents normalises the documents/texts aliases and enforces the
// per-request count. Empty entries are rejected: they carry no ranking signal
// and the embedding engine would encode special tokens only. A present but
// empty list is still a choice, so sending both aliases is a conflict even
// when one of them is empty.
func (r RerankRequest) documents() ([]string, error) {
	if r.Documents != nil && r.Texts != nil {
		return nil, Invalid("documents", "specify either documents or texts, not both")
	}
	list, param := r.Documents, "documents"
	if r.Texts != nil {
		list, param = r.Texts, "texts"
	}
	if len(list) == 0 {
		return nil, Invalid(param, "%s must contain at least one string", param)
	}
	if len(list) > MaxRerankDocuments {
		return nil, Invalid(param, "%s accepts at most %d entries", param, MaxRerankDocuments)
	}
	for _, doc := range list {
		if doc == nil {
			return nil, Invalid(param, "%s must contain only strings", param)
		}
		if *doc == "" {
			return nil, Invalid(param, "%s entries must not be empty", param)
		}
	}
	out := make([]string, len(list))
	for i, doc := range list {
		out[i] = *doc
	}
	return out, nil
}
