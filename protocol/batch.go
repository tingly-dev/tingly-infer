package protocol

import (
	"encoding/json"
	"errors"
	"io"
)

// BatchBody is the inline request list accepted by POST /v1/batches.
type BatchBody struct {
	Model    string      `json:"model"`
	Requests []BatchItem `json:"requests"`
}

// BatchItem flattens the Chat Completions inputs and adds batch scheduling.
type BatchItem struct {
	ID        string `json:"id"`
	Priority  *int   `json:"priority"`
	TimeoutMS *int64 `json:"timeout_ms"`
	ChatRequest
}

// ParseBatch decodes one inline batch envelope. The batch endpoint keeps every
// input problem at 400, including a body over the cap, as documented for this
// development API. Item-level policy (prompt limits, options, model agreement)
// is validated by the caller, which also resolves the model.
func ParseBatch(r io.Reader) (BatchBody, error) {
	var body BatchBody
	d := json.NewDecoder(LimitedBody(r, MaxBatchBytes))
	d.DisallowUnknownFields()
	if err := d.Decode(&body); err != nil {
		if errors.Is(err, ErrBodyTooLarge) {
			return body, RequestError("request body exceeds %d bytes", MaxBatchBytes)
		}
		return body, RequestError("%s", err.Error())
	}
	if err := d.Decode(new(any)); err != io.EOF {
		if errors.Is(err, ErrBodyTooLarge) {
			return body, RequestError("request body exceeds %d bytes", MaxBatchBytes)
		}
		return body, RequestError("expected a single JSON object")
	}
	if len(body.Requests) == 0 {
		return body, RequestError("requests must not be empty")
	}
	if len(body.Requests) > MaxBatchItems {
		return body, RequestError("at most %d requests", MaxBatchItems)
	}
	return body, nil
}
