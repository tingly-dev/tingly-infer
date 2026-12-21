package server

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"math/rand/v2"
	"mime/multipart"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	applog "github.com/tingly-dev/tingly-infer/internal/log"
	"github.com/tingly-dev/tingly-infer/internal/media"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

const (
	// maxTextBytes bounds prompt text independently of image payloads.
	maxTextBytes = 32 << 10
	// maxBodyBytes leaves room for base64 image or audio data (4/3 of the
	// decoded limit plus small JSON overhead) on top of the text budget. A
	// request cannot combine the two media kinds, so only the larger budget
	// is needed; the decoder runs before that rule can be checked.
	maxBodyBytes = maxTextBytes + max(media.DefaultMaxImages*(media.DefaultMaxImageBytes*4/3+2048),
		media.DefaultMaxAudios*(media.DefaultMaxAudioBytes*4/3+2048)) + 64<<10
)

var mediaPolicy = media.DefaultPolicy()

// MaxImageInputBytes bounds each input image of an edit request: the init
// image and the mask are capped independently, over HTTP and the native API.
const MaxImageInputBytes = 16 << 20

// ChatRequest is the supported subset of Chat Completions inputs. Unknown
// fields are rejected, so a parameter is either honoured or a 400.
type ChatRequest struct {
	Tools             []contracts.Tool    `json:"tools"`
	ToolChoice        json.RawMessage     `json:"tool_choice"`
	ParallelToolCalls *bool               `json:"parallel_tool_calls"`
	EnableThinking    bool                `json:"enable_thinking"`
	Model             string              `json:"model"`
	Messages          []contracts.Message `json:"messages"`
	TopP              float64             `json:"top_p"`
	// Seed nil draws a fresh seed per request, as OpenAI samples do.
	Seed          *int64 `json:"seed"`
	StreamOptions *struct {
		IncludeUsage bool `json:"include_usage"`
	} `json:"stream_options"`
	MaxTokens           *int    `json:"max_tokens"`
	MaxCompletionTokens *int    `json:"max_completion_tokens"`
	Stream              bool    `json:"stream"`
	Temperature         float64 `json:"temperature"`
	// Stop is a string or an array of up to four strings.
	Stop             json.RawMessage    `json:"stop"`
	N                *int               `json:"n"`
	ResponseFormat   *responseFormat    `json:"response_format"`
	Logprobs         bool               `json:"logprobs"`
	TopLogprobs      *int               `json:"top_logprobs"`
	PresencePenalty  float64            `json:"presence_penalty"`
	FrequencyPenalty float64            `json:"frequency_penalty"`
	LogitBias        map[string]float32 `json:"logit_bias"`
	// User is accepted for SDK compatibility and ignored. It is never an
	// identity: isolation comes only from trusted middleware.
	User string `json:"user"`
	// Adapter selects a configured LoRA adapter by name. AdapterScale
	// defaults to 1 when omitted; zero runs the base model.
	Adapter      string   `json:"adapter"`
	AdapterScale *float32 `json:"adapter_scale"`
}

type responseFormat struct {
	Type       string `json:"type"`
	JSONSchema *struct {
		Name        string          `json:"name"`
		Description string          `json:"description"`
		Schema      json.RawMessage `json:"schema"`
		Strict      *bool           `json:"strict"`
	} `json:"json_schema"`
}

// APIError is an OpenAI-style error with an optional offending parameter.
type APIError struct {
	Status         int
	Message, Param string
	Code           string
}

func (e *APIError) Error() string { return e.Message }

func invalid(param, format string, args ...any) error {
	return &APIError{Status: 400, Message: fmt.Sprintf(format, args...), Param: param}
}

// errorBody renders the OpenAI error object. type follows the status class
// and code is null unless known.
func errorBody(status int, msg, param, code string) map[string]any {
	kind := "invalid_request_error"
	switch {
	case status >= 500:
		kind = "server_error"
	case status == 429:
		kind = "rate_limit_error"
	case status == 401:
		kind = "authentication_error"
	case status == 404:
		kind = "not_found_error"
	}
	e := map[string]any{"message": msg, "type": kind, "param": nil, "code": nil}
	if param != "" {
		e["param"] = param
	}
	if code != "" {
		e["code"] = code
	}
	return map[string]any{"error": e}
}

// errorBodyID is errorBody with the request correlation id at the top level,
// so a client can quote it without exposing request content.
func errorBodyID(status int, msg, param, code, id string) map[string]any {
	b := errorBody(status, msg, param, code)
	if id != "" {
		b["request_id"] = id
	}
	return b
}

// beginRequest starts the per-request trace and echoes its id. A bearer-
// authenticated caller may choose the id through X-Request-Id; anyone else
// gets a generated one, so the header can never carry request content into
// logs or the debug ring.
func beginRequest(w http.ResponseWriter, r *http.Request) (*http.Request, *observe.Trace) {
	id := ""
	if trusted(r.Context()) {
		id = observe.CleanRequestID(r.Header.Get(observe.RequestIDHeader))
	}
	ctx, t := observe.Begin(r.Context(), id)
	ctx = applog.WithRequest(ctx, applog.NewRequest(t.ID()))
	w.Header().Set(observe.RequestIDHeader, t.ID())
	return r.WithContext(ctx), t
}

// requestID only establishes the id and header for a route that dispatches
// several independent requests, such as a batch. It does not begin a shared
// trace that the items would adopt.
func requestID(w http.ResponseWriter, r *http.Request) string {
	id := ""
	if trusted(r.Context()) {
		id = observe.CleanRequestID(r.Header.Get(observe.RequestIDHeader))
	}
	if id == "" {
		id = observe.NewRequestID()
	}
	w.Header().Set(observe.RequestIDHeader, id)
	return id
}

// checkPrompt validates media placement and the text budget of one chat
// input. Chat and every batch item share it so the development batch route
// cannot admit a prompt the single-request route would reject.
func checkPrompt(msgs []contracts.Message) error {
	stats, err := media.Check(msgs, mediaPolicy)
	if err != nil {
		return err
	}
	if stats.TextBytes > maxTextBytes {
		return fmt.Errorf("request text exceeds %d bytes", maxTextBytes)
	}
	return nil
}

// decodeError names the offending field of a JSON decoding failure.
func decodeError(err error) error {
	var typeErr *json.UnmarshalTypeError
	if errors.As(err, &typeErr) && typeErr.Field != "" {
		return invalid(typeErr.Field, "invalid type for %s", typeErr.Field)
	}
	msg := err.Error()
	if field, ok := strings.CutPrefix(msg, "json: unknown field "); ok {
		field = strings.Trim(field, `"`)
		return &APIError{Status: 400, Message: "unsupported parameter: " + field, Param: field, Code: "unsupported_parameter"}
	}
	var tooLarge *http.MaxBytesError
	if errors.As(err, &tooLarge) {
		return &APIError{Status: 413, Message: "request body too large"}
	}
	return invalid("", "%s", msg)
}

func respond(w http.ResponseWriter, status int, data any) {
	w.Header().Set("Content-Type", "application/json")
	// Every JSON response is data, never a document a browser should render;
	// a reflected value must not be sniffed into HTML.
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(data)
}

const SessionHeader = "X-Tingly-Infer-Session"

// Batch limits keep the development endpoint bounded. The production batch
// surface belongs to Tingly Box, which can use file uploads and durable jobs.
const (
	MaxBatchBytes = 1 << 20
	MaxBatchItems = 1024
)

type Run func(context.Context, []contracts.Message, contracts.ChatOptions, func(string) error, contracts.SessionRequest) (contracts.Result, error)

// BatchRun executes a batch against one model and must preserve input order.
// Item failures belong in BatchResult.Err, not in the returned error.
type BatchRun func(context.Context, string, []contracts.BatchRequest) ([]contracts.BatchResult, error)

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

// ImageProgress is one native diffusion progress event. Sampling reports
// Step of Steps completed for image Pass of a batch; other stages pass the
// library's stage name through unchanged.
type ImageProgress struct {
	Stage       string
	Step, Steps int
	Pass        int
	StepSeconds float64
}

// ImageRequest is one image call to a model. Zero Width, Height, Steps, CFG,
// FlowShift, Count, Sampler, Scheduler and Strength take the model defaults.
// Seed nil draws a random seed, which ImageResult reports. OnProgress runs on
// the generating goroutine and must return quickly.
type ImageRequest struct {
	Prompt, NegativePrompt string
	Width, Height, Steps   int
	CFG, FlowShift         float64
	Seed                   *int64
	Sampler, Scheduler     string
	Count                  int
	// InitImage is a PNG or JPEG to start from (img2img). When set, Count
	// must be 1 and Width or Height left zero is derived from the image.
	InitImage []byte
	// Mask restricts an edit to its white or transparent pixels and requires
	// InitImage.
	Mask []byte
	// Strength is the img2img denoising strength in (0,1]; zero selects the
	// model default of 0.75. It requires InitImage.
	Strength   float64
	Priority   int
	OnProgress func(ImageProgress)
}

// GeneratedImage is one encoded result. PNG holds a complete image file.
type GeneratedImage struct {
	PNG           []byte
	Width, Height int
}

// ImageUsage describes one completed image request for metering.
type ImageUsage struct {
	Images     int
	Steps      int
	Megapixels float64
	QueueWait  time.Duration
	Duration   time.Duration
}

// ImageResult is the output of one image request.
type ImageResult struct {
	Images []GeneratedImage
	Seed   int64
	Usage  ImageUsage
}

// ImageRun serves one image model. The model ID is the route key.
type ImageRun func(context.Context, ImageRequest) (ImageResult, error)

// EmbedResult is one embedding batch result. Vectors keep the input order.
type EmbedResult struct {
	Vectors      [][]float32
	PromptTokens int
}

// EmbedRun serves one embedding model. The model ID is the route key.
type EmbedRun func(context.Context, []string) (EmbedResult, error)

// The routes and advertised list belong to the same immutable snapshot.
// metrics writes the Prometheus text exposition served at /metrics. Like
// /healthz it is protected only by the middleware wrapping this handler.
func Handler[T any](routes map[string]Run, statusSnapshot func() map[string]T, metrics func(io.Writer) error) http.Handler {
	return HandlerWithModels(routes, nil, nil, nil, statusSnapshot, metrics, nil, nil)
}

// HandlerWith lets health add top-level /healthz fields, such as the
// configuration generation of a reloadable catalog.
func HandlerWith[T any](routes map[string]Run, statusSnapshot func() map[string]T, metrics func(io.Writer) error, health func(map[string]any)) http.Handler {
	return HandlerWithModels(routes, nil, nil, nil, statusSnapshot, metrics, health, nil)
}

// ModelCap is the capability summary of an advertised model. It tells a
// gateway which endpoint can serve the ID before calling it. Only features
// meaningful before a request are listed.
type ModelCap struct {
	Chat       bool `json:"chat"`
	Embeddings bool `json:"embeddings"`
	Images     bool `json:"images"`
	// Transcriptions marks a speech model served by /v1/audio/transcriptions.
	Transcriptions bool `json:"transcriptions,omitempty"`
	Vision         bool `json:"vision,omitempty"`
	Audio          bool `json:"audio,omitempty"`
}

func (c ModelCap) with(chat, embeddings, images, transcriptions bool) ModelCap {
	return ModelCap{Chat: c.Chat || chat, Embeddings: c.Embeddings || embeddings, Images: c.Images || images,
		Transcriptions: c.Transcriptions || transcriptions, Vision: c.Vision, Audio: c.Audio}
}

// modelCapper lets a status snapshot describe a model's capabilities. Types
// without the method still serve /v1/models, just without the object.
type modelCapper interface {
	ModelCapabilities() ModelCap
}

// HandlerWithImages adds a thin OpenAI-style /v1/images/generations route for
// image models. It is a development surface: TB owns the production gateway.
// Both chat and image model IDs are advertised by /v1/models.
func HandlerWithImages[T any](routes map[string]Run, images map[string]ImageRun, statusSnapshot func() map[string]T, metrics func(io.Writer) error, health func(map[string]any)) http.Handler {
	return HandlerWithModels(routes, images, nil, nil, statusSnapshot, metrics, health, nil)
}

// HandlerWithModels serves chat, image and embedding routes. caps is optional;
// omitted entries are derived from the route maps. Both chat and image model
// IDs are advertised by /v1/models, with a capabilities flag. batch may be nil
// to leave POST /v1/batches unregistered.
func HandlerWithModels[T any](routes map[string]Run, images map[string]ImageRun, embeddings map[string]EmbedRun, caps map[string]ModelCap, statusSnapshot func() map[string]T, metrics func(io.Writer) error, health func(map[string]any), batch BatchRun) http.Handler {
	return handlerWithModels(routes, images, embeddings, nil, caps, statusSnapshot, metrics, health, batch)
}

// HandlerWithSpeechModels adds speech models served by
// POST /v1/audio/transcriptions to HandlerWithModels.
func HandlerWithSpeechModels[T any](routes map[string]Run, images map[string]ImageRun, embeddings map[string]EmbedRun, speech map[string]SpeechRun, caps map[string]ModelCap, statusSnapshot func() map[string]T, metrics func(io.Writer) error, health func(map[string]any), batch BatchRun) http.Handler {
	return handlerWithModels(routes, images, embeddings, speech, caps, statusSnapshot, metrics, health, batch)
}

func handlerWithModels[T any](routes map[string]Run, images map[string]ImageRun, embeddings map[string]EmbedRun, speech map[string]SpeechRun, caps map[string]ModelCap, statusSnapshot func() map[string]T, metrics func(io.Writer) error, health func(map[string]any), batch BatchRun) http.Handler {
	mux := http.NewServeMux()
	ids := make(map[string]bool, len(routes)+len(images)+len(embeddings)+len(speech)+len(caps))
	for id := range routes {
		ids[id] = true
	}
	for id := range images {
		ids[id] = true
	}
	for id := range embeddings {
		ids[id] = true
	}
	for id := range speech {
		ids[id] = true
	}
	for id := range caps {
		ids[id] = true
	}
	// Build the list per request so capabilities follow reloads and workers.
	models := func() []map[string]any {
		status := statusSnapshot()
		out := make([]map[string]any, 0, len(ids))
		for _, id := range slices.Sorted(maps.Keys(ids)) {
			c := caps[id].with(routes[id] != nil, embeddings[id] != nil, images[id] != nil, speech[id] != nil)
			if declared, ok := any(status[id]).(modelCapper); ok {
				d := declared.ModelCapabilities()
				c = c.with(d.Chat, d.Embeddings, d.Images, d.Transcriptions)
				c.Vision = c.Vision || d.Vision
				c.Audio = c.Audio || d.Audio
			}
			card := map[string]any{"id": id, "object": "model", "created": 0, "owned_by": "tingly-infer"}
			// Plain chat models keep the original card shape; the object is
			// added only when a capability is actually known.
			if c != (ModelCap{}) {
				card["capabilities"] = c
			}
			out = append(out, card)
		}
		return out
	}
	mux.HandleFunc("GET /v1/models", func(w http.ResponseWriter, r *http.Request) {
		respond(w, 200, map[string]any{"object": "list", "data": models()})
	})
	mux.HandleFunc("GET /v1/models/{model...}", func(w http.ResponseWriter, r *http.Request) {
		for _, m := range models() {
			if m["id"] == r.PathValue("model") {
				respond(w, 200, m)
				return
			}
		}
		respond(w, 404, errorBody(404, "model unavailable, see /v1/models", "model", "model_not_found"))
	})
	// Unknown routes answer with an API error object instead of the mux's
	// plain-text 404. The catch-all also receives method mismatches on known
	// paths, which the mux would otherwise answer with 405.
	allowed := map[string]string{"/v1/chat/completions": "POST", "/v1/models": "GET, HEAD", "/healthz": "GET, HEAD", "/metrics": "GET, HEAD", "/debug/requests": "GET, HEAD"}
	if len(routes) > 0 {
		// Legacy plain completion: deprecated by OpenAI but kept for client
		// compatibility. It bypasses the chat template.
		allowed["/v1/completions"] = "POST"
	}
	if len(images) > 0 {
		allowed["/v1/images/generations"] = "POST"
		allowed["/v1/images/edits"] = "POST"
	}
	if len(embeddings) > 0 {
		allowed["/v1/embeddings"] = "POST"
		// Rerank is embedding-based and available for every embedding route.
		allowed["/v1/rerank"] = "POST"
	}
	if len(speech) > 0 {
		allowed["/v1/audio/transcriptions"] = "POST"
	}
	if batch != nil {
		allowed["/v1/batches"] = "POST"
	}
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		if allow, ok := allowed[r.URL.Path]; ok || strings.HasPrefix(r.URL.Path, "/v1/models/") {
			if !ok {
				allow = "GET, HEAD"
			}
			w.Header().Set("Allow", allow)
			respond(w, 405, errorBody(405, "method not allowed", "", ""))
			return
		}
		// The request path is not echoed: it is caller input and carries no
		// information a client needs.
		respond(w, 404, errorBody(404, "unsupported endpoint", "", "unknown_url"))
	})
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, r *http.Request) {
		body := map[string]any{"status": "ready", "models": statusSnapshot()}
		if health != nil {
			health(body)
		}
		respond(w, 200, body)
	})
	mux.HandleFunc("GET /metrics", func(w http.ResponseWriter, r *http.Request) {
		if metrics == nil {
			respond(w, 404, errorBody(404, "metrics unavailable", "", "unknown_url"))
			return
		}
		observe.Serve(w, metrics)
	})
	// The request ring is an operator diagnostic like /metrics and is
	// protected the same way, by the middleware that wraps this handler. It
	// records sizes, a prompt digest prefix and decisions, never text,
	// outputs or identity values.
	mux.HandleFunc("GET /debug/requests", func(w http.ResponseWriter, r *http.Request) {
		enabled, capacity, stored, dropped, records := observe.Requests()
		respond(w, 200, map[string]any{"enabled": enabled, "capacity": capacity, "stored": stored, "dropped": dropped, "requests": records})
	})
	if batch != nil {
		mux.HandleFunc("POST /v1/batches", func(w http.ResponseWriter, r *http.Request) {
			// Items dispatch independently, so this id covers the batch
			// envelope only; each item begins its own trace.
			id := requestID(w, r)
			fail := func(status int, msg string) { respond(w, status, errorBodyID(status, msg, "", "", id)) }
			var body BatchBody
			d := json.NewDecoder(http.MaxBytesReader(w, r.Body, MaxBatchBytes))
			d.DisallowUnknownFields()
			if err := d.Decode(&body); err != nil {
				// The batch endpoint keeps every input problem at 400, including
				// a body over the cap, as documented for this development API.
				var tooLarge *http.MaxBytesError
				if errors.As(err, &tooLarge) {
					fail(400, fmt.Sprintf("request body exceeds %d bytes", MaxBatchBytes))
					return
				}
				fail(400, err.Error())
				return
			}
			if d.Decode(new(any)) != io.EOF {
				fail(400, "expected a single JSON object")
				return
			}
			if len(body.Requests) == 0 {
				fail(400, "requests must not be empty")
				return
			}
			if len(body.Requests) > MaxBatchItems {
				fail(400, fmt.Sprintf("at most %d requests", MaxBatchItems))
				return
			}
			model := body.Model
			reqs := make([]contracts.BatchRequest, len(body.Requests))
			for i, item := range body.Requests {
				if item.Stream {
					fail(400, "streaming is not supported in batches")
					return
				}
				switch {
				case item.ChatRequest.Model != "" && model != "" && item.ChatRequest.Model != model:
					fail(400, "one model per batch")
					return
				case model == "":
					model = item.ChatRequest.Model
				}
				if err := checkPrompt(item.ChatRequest.Messages); err != nil {
					fail(400, "requests["+strconv.Itoa(i)+"]: "+err.Error())
					return
				}
				opt, err := item.ChatRequest.Options()
				if err != nil {
					fail(400, err.Error())
					return
				}
				if item.Priority != nil {
					opt.Priority = *item.Priority
				}
				if item.TimeoutMS != nil && (*item.TimeoutMS < 0 || *item.TimeoutMS > math.MaxInt64/int64(time.Millisecond)) {
					fail(400, "timeout_ms is out of range")
					return
				}
				var timeout time.Duration
				if item.TimeoutMS != nil {
					timeout = time.Duration(*item.TimeoutMS) * time.Millisecond
				}
				reqs[i] = contracts.BatchRequest{ID: item.ID, Messages: item.ChatRequest.Messages, Options: opt, Timeout: timeout}
			}
			if model == "" {
				fail(400, "model required")
				return
			}
			if _, ok := routes[model]; !ok {
				respond(w, 404, errorBodyID(404, "model unavailable, see /v1/models", "model", "model_not_found", id))
				return
			}
			results, err := batch(r.Context(), model, reqs)
			if err != nil {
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
				return
			}
			if len(results) != len(reqs) {
				fail(500, "batch result count mismatch")
				return
			}
			out := make([]map[string]any, len(results))
			for i, result := range results {
				entry := map[string]any{"id": result.ID, "index": result.Index}
				if result.Err != nil {
					entry["error"] = result.Err.Error()
				} else {
					entry["content"] = result.Result.Text
					entry["finish_reason"] = result.Result.FinishReason
					if len(result.Result.ToolCalls) > 0 {
						entry["tool_calls"] = result.Result.ToolCalls
					}
					entry["usage"] = usage(result.Result)
				}
				out[i] = entry
			}
			respond(w, 200, map[string]any{"object": "batch", "model": model, "requests": out})
		})
	}
	mux.HandleFunc("POST /v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		r, trace := beginRequest(w, r)
		fail := func(status int, msg string) { respond(w, status, errorBodyID(status, msg, "", "", trace.ID())) }
		failWith := func(err error) {
			var api *APIError
			if errors.As(err, &api) {
				respond(w, api.Status, errorBodyID(api.Status, api.Message, api.Param, api.Code, trace.ID()))
				return
			}
			fail(400, err.Error())
		}
		var req ChatRequest
		d := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxBodyBytes))
		d.DisallowUnknownFields()
		if err := d.Decode(&req); err != nil {
			failWith(decodeError(err))
			return
		}
		if d.Decode(new(any)) != io.EOF {
			fail(400, "expected a single JSON object")
			return
		}
		// Image bytes have their own limits and count toward the request
		// budget together with prompt text.
		if err := checkPrompt(req.Messages); err != nil {
			fail(400, err.Error())
			return
		}
		modelID := req.Model
		target, ok := routes[modelID]
		if !ok {
			respond(w, 404, errorBodyID(404, "model unavailable, see /v1/models", "model", "model_not_found", trace.ID()))
			return
		}
		if !req.Stream && req.StreamOptions != nil {
			failWith(invalid("stream_options", "stream_options requires stream=true"))
			return
		}
		if req.Stream && req.Logprobs {
			failWith(invalid("logprobs", "logprobs requires stream=false"))
			return
		}
		opt, err := req.Options()
		if err != nil {
			failWith(err)
			return
		}
		if untrustedIdentity(r) {
			fail(400, identityRejection)
			return
		}
		// Identity comes only from trusted middleware, never from the body.
		// It also enables automatic prefix reuse within this credential.
		if opt.Identity = identityFrom(r.Context()); !opt.Identity.IsZero() {
			opt.Prefix = cache.PrefixKey{Scope: "http:" + r.Header.Get("Authorization")}
		}
		session := contracts.SessionRequest{Key: r.Header.Get(SessionHeader), Owner: "http:" + r.Header.Get("Authorization"), Publish: func(key string) {
			w.Header().Set(SessionHeader, key)
			w.Header().Set("Cache-Control", "no-store")
		}}
		var stream *eventStream
		var emit func(string) error
		if req.Stream {
			stream = NewEventStream(w, modelID)
			stream.requestID = trace.ID()
			emit = stream.content
			opt.OnToolCall = stream.Call
			contracts.BindStart(&opt, stream.start)
		}
		trace.Decoded()
		result, err := target(r.Context(), req.Messages, opt, emit, session)
		if err != nil {
			w.Header().Del(SessionHeader)
			if errors.Is(r.Context().Err(), context.DeadlineExceeded) {
				if stream != nil && stream.started {
					stream.failure()
				} else {
					fail(http.StatusGatewayTimeout, "request deadline exceeded")
				}
				return
			}
			if r.Context().Err() != nil {
				return
			}
			if stream != nil && stream.started {
				stream.failure()
				return
			}
			var overflow *contracts.ContextOverflowError
			if errors.As(err, &overflow) {
				respond(w, 400, errorBodyID(400, overflow.Error(), "messages", "context_length_exceeded", trace.ID()))
				return
			}
			if errors.Is(err, scheduler.ErrBusy) {
				w.Header().Set("Retry-After", "1")
				fail(429, err.Error())
				return
			}
			if errors.Is(err, cache.ErrStale) {
				fail(409, err.Error())
				return
			}
			if errors.Is(err, contracts.ErrBackend) {
				fail(500, contracts.ErrBackend.Error())
				return
			}
			fail(400, err.Error())
			return
		}

		if stream != nil {
			stream.Finish(result, req.StreamOptions != nil && req.StreamOptions.IncludeUsage)
			return
		}
		message := map[string]any{"role": "assistant", "content": result.Text, "refusal": nil}
		if len(result.ToolCalls) > 0 {
			message["tool_calls"] = result.ToolCalls
			if result.Text == "" {
				message["content"] = nil
			}
		}
		now := time.Now()
		respond(w, 200, map[string]any{
			"id": fmt.Sprintf("chatcmpl-%d", now.UnixNano()), "created": now.Unix(), "object": "chat.completion", "model": modelID,
			"choices": []any{map[string]any{"index": 0, "finish_reason": result.FinishReason, "message": message, "logprobs": logprobs(req.Logprobs, result)}},
			"usage":   usage(result),
		})
	})
	if len(routes) > 0 {
		// Deprecated OpenAI plain-completion route. It reuses the chat run
		// with a raw prompt, so no chat template is applied.
		mux.HandleFunc("POST /v1/completions", func(w http.ResponseWriter, r *http.Request) {
			handleCompletions(w, r, routes)
		})
	}
	if len(images) > 0 {
		mux.HandleFunc("POST /v1/images/generations", func(w http.ResponseWriter, r *http.Request) {
			r, trace := beginRequest(w, r)
			fail := func(status int, msg string) { respond(w, status, errorBodyID(status, msg, "", "", trace.ID())) }
			var req imageWireRequest
			d := json.NewDecoder(http.MaxBytesReader(w, r.Body, 64<<10))
			d.DisallowUnknownFields()
			if err := d.Decode(&req); err != nil {
				writeImageBadRequest(w, trace, decodeError(err))
				return
			}
			if d.Decode(new(any)) != io.EOF {
				fail(400, "expected a single JSON object")
				return
			}
			target, ok := images[req.Model]
			if !ok {
				respond(w, 404, errorBodyID(404, "model unavailable, see /v1/models", "model", "model_not_found", trace.ID()))
				return
			}
			// Only inline output is offered; there is no URL or object storage.
			format := req.ResponseFormat
			if format == "" {
				format = "b64_json"
			}
			if format != "b64_json" {
				writeImageBadRequest(w, trace, invalid("response_format", "response_format %q is not supported, use b64_json", format))
				return
			}
			width, height, err := parseImageSize(req.Size)
			if err != nil {
				writeImageBadRequest(w, trace, err)
				return
			}
			count := 1
			if req.N != nil {
				count = *req.N
			}
			if count < 1 {
				writeImageBadRequest(w, trace, invalid("n", "n must be at least 1"))
				return
			}
			if strings.TrimSpace(req.Prompt) == "" {
				writeImageBadRequest(w, trace, invalid("prompt", "prompt is required"))
				return
			}
			var cfg, flow float64
			if req.CFGScale != nil {
				cfg = *req.CFGScale
			}
			if req.FlowShift != nil {
				flow = *req.FlowShift
			}
			result, err := target(r.Context(), ImageRequest{
				Prompt: req.Prompt, NegativePrompt: req.NegativePrompt,
				Width: width, Height: height, Steps: req.Steps,
				CFG: cfg, FlowShift: flow, Seed: req.Seed,
				Sampler: req.Sampler, Scheduler: req.Scheduler, Count: count,
			})
			if err != nil {
				writeImageRunError(w, r, trace, err)
				return
			}
			writeImageResult(w, result)
		})
		// The edits route is the OpenAI multipart shape: image, optional mask,
		// prompt and the same numeric fields as generations. TB owns the
		// production gateway; this is the development surface.
		mux.HandleFunc("POST /v1/images/edits", func(w http.ResponseWriter, r *http.Request) {
			r, trace := beginRequest(w, r)
			form, err := readImageEditForm(w, r)
			if err != nil {
				writeImageBadRequest(w, trace, err)
				return
			}
			target, ok := images[form.Model]
			if !ok {
				respond(w, 404, errorBodyID(404, "model unavailable, see /v1/models", "model", "model_not_found", trace.ID()))
				return
			}
			format := form.ResponseFormat
			if format == "" {
				format = "b64_json"
			}
			if format != "b64_json" {
				writeImageBadRequest(w, trace, invalid("response_format", "response_format %q is not supported, use b64_json", format))
				return
			}
			width, height, err := parseImageSize(form.Size)
			if err != nil {
				writeImageBadRequest(w, trace, err)
				return
			}
			count := 1
			if form.N != nil {
				count = *form.N
			}
			if count < 1 {
				writeImageBadRequest(w, trace, invalid("n", "n must be at least 1"))
				return
			}
			if count != 1 {
				writeImageBadRequest(w, trace, invalid("n", "n must be 1 when an image is provided"))
				return
			}
			if strings.TrimSpace(form.Prompt) == "" {
				writeImageBadRequest(w, trace, invalid("prompt", "prompt is required"))
				return
			}
			var cfg, flow, strength float64
			if form.CFGScale != nil {
				cfg = *form.CFGScale
			}
			if form.FlowShift != nil {
				flow = *form.FlowShift
			}
			if form.Strength != nil {
				if *form.Strength <= 0 || *form.Strength > 1 {
					writeImageBadRequest(w, trace, invalid("strength", "strength must be in (0,1]"))
					return
				}
				strength = *form.Strength
			}
			result, err := target(r.Context(), ImageRequest{
				Prompt: form.Prompt, NegativePrompt: form.NegativePrompt,
				Width: width, Height: height, Steps: form.Steps,
				CFG: cfg, FlowShift: flow, Seed: form.Seed,
				Sampler: form.Sampler, Scheduler: form.Scheduler, Count: count,
				InitImage: form.Image, Mask: form.Mask, Strength: strength,
			})
			if err != nil {
				writeImageRunError(w, r, trace, err)
				return
			}
			writeImageResult(w, result)
		})
	}
	if len(speech) > 0 {
		// The OpenAI-compatible transcription surface. The file is bounded
		// before the runtime decodes it; srt/vtt are documented as unsupported.
		mux.HandleFunc("POST /v1/audio/transcriptions", func(w http.ResponseWriter, r *http.Request) {
			r, trace := beginRequest(w, r)
			form, err := readTranscribeForm(w, r)
			if err != nil {
				writeTranscriptionError(w, r, trace, err)
				return
			}
			target, ok := speech[form.Model]
			if !ok {
				respond(w, 404, errorBodyID(404, "model unavailable, see /v1/models", "model", "model_not_found", trace.ID()))
				return
			}
			trace.Decoded()
			result, err := target(r.Context(), SpeechRequest{
				Audio: form.Audio, Filename: form.Filename, Language: form.Language,
				Prompt: form.Prompt, Translate: form.Translate, Temperature: form.Temperature,
			})
			if err != nil {
				writeTranscriptionError(w, r, trace, err)
				return
			}
			writeTranscription(w, result, form.ResponseFormat)
		})
	}
	if len(embeddings) > 0 {
		mux.HandleFunc("POST /v1/embeddings", func(w http.ResponseWriter, r *http.Request) {
			r, trace := beginRequest(w, r)
			fail := func(status int, msg string) { respond(w, status, errorBodyID(status, msg, "", "", trace.ID())) }
			failWith := func(err error) {
				var api *APIError
				if errors.As(err, &api) {
					respond(w, api.Status, errorBodyID(api.Status, api.Message, api.Param, api.Code, trace.ID()))
					return
				}
				fail(400, err.Error())
			}
			var req embedWireRequest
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
			target, ok := embeddings[req.Model]
			if !ok {
				respond(w, 404, errorBodyID(404, "model unavailable, see /v1/models", "model", "model_not_found", trace.ID()))
				return
			}
			// Only float vectors are returned. base64 is a transport encoding
			// OpenAI clients can request; it is not implemented here.
			if req.EncodingFormat != "" && req.EncodingFormat != "float" {
				failWith(invalid("encoding_format", "encoding_format %q is not supported, use float", req.EncodingFormat))
				return
			}
			if req.Dimensions != nil {
				failWith(&APIError{Status: 400, Message: "dimensions is not supported: the model returns its full pooled width", Param: "dimensions", Code: "unsupported_parameter"})
				return
			}
			texts, err := parseEmbedInput(req.Input)
			if err != nil {
				failWith(err)
				return
			}
			trace.Decoded()
			result, err := target(r.Context(), texts)
			if err != nil {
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
				return
			}
			if len(result.Vectors) != len(texts) {
				fail(500, contracts.ErrBackend.Error())
				return
			}
			data := make([]map[string]any, len(result.Vectors))
			for i, vec := range result.Vectors {
				data[i] = map[string]any{"object": "embedding", "index": i, "embedding": vec}
			}
			respond(w, 200, map[string]any{
				"object": "list", "data": data, "model": req.Model,
				"usage": map[string]any{"prompt_tokens": result.PromptTokens, "total_tokens": result.PromptTokens},
			})
		})
		mux.HandleFunc("POST /v1/rerank", func(w http.ResponseWriter, r *http.Request) {
			handleRerank(w, r, embeddings)
		})
	}
	return mux
}

// embedWireRequest is the accepted subset of OpenAI embedding inputs. input is
// a string or an array of strings; token-ID arrays are not supported.
type embedWireRequest struct {
	Model          string          `json:"model"`
	Input          json.RawMessage `json:"input"`
	EncodingFormat string          `json:"encoding_format"`
	Dimensions     *int            `json:"dimensions"`
	// User is accepted for SDK compatibility and ignored. It is never an
	// identity: isolation comes only from trusted middleware.
	User string `json:"user"`
}

// maxEmbedInputs mirrors the engine's per-request text limit.
const maxEmbedInputs = 2048

func parseEmbedInput(raw json.RawMessage) ([]string, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return nil, invalid("input", "input is required")
	}
	var one string
	if json.Unmarshal(raw, &one) == nil {
		return []string{one}, nil
	}
	// Decode through pointers so null array elements are rejected instead of
	// silently becoming empty strings.
	var many []*string
	if err := json.Unmarshal(raw, &many); err != nil {
		return nil, invalid("input", "input must be a string or an array of strings; token ID arrays are not supported")
	}
	if len(many) == 0 {
		return nil, invalid("input", "input must contain at least one string")
	}
	if len(many) > maxEmbedInputs {
		return nil, invalid("input", "input contains %d strings, limit %d", len(many), maxEmbedInputs)
	}
	out := make([]string, len(many))
	for i, text := range many {
		if text == nil {
			return nil, invalid("input", "input array must contain only strings")
		}
		out[i] = *text
	}
	return out, nil
}

// imageWireRequest is the accepted subset of OpenAI image generation inputs.
// Unknown fields are rejected. size is "WxH"; response_format only b64_json.
type imageWireRequest struct {
	Model          string   `json:"model"`
	Prompt         string   `json:"prompt"`
	NegativePrompt string   `json:"negative_prompt"`
	Size           string   `json:"size"`
	ResponseFormat string   `json:"response_format"`
	N              *int     `json:"n"`
	Steps          int      `json:"steps"`
	CFGScale       *float64 `json:"cfg_scale"`
	FlowShift      *float64 `json:"flow_shift"`
	Seed           *int64   `json:"seed"`
	Sampler        string   `json:"sampler"`
	Scheduler      string   `json:"scheduler"`
}

// maxImageEditBodyBytes bounds a multipart edit: two input images at their
// individual caps plus text fields and framing.
const maxImageEditBodyBytes = 2*MaxImageInputBytes + 1<<20

// imageEditForm is the multipart form accepted by /v1/images/edits. Image
// and Mask hold the encoded PNG or JPEG bytes.
type imageEditForm struct {
	Model, Prompt, NegativePrompt, Size, ResponseFormat, Sampler, Scheduler string
	Steps                                                                   int
	N                                                                       *int
	CFGScale, FlowShift, Strength                                           *float64
	Seed                                                                    *int64
	Image, Mask                                                             []byte
}

var imageEditFields = map[string]bool{
	"model": true, "prompt": true, "negative_prompt": true, "size": true,
	"response_format": true, "n": true, "steps": true, "cfg_scale": true,
	"flow_shift": true, "seed": true, "sampler": true, "scheduler": true,
	"strength": true, "image": true, "mask": true,
}

// readImageEditForm streams the multipart body, enforcing the per-image and
// total caps without spooling request parts to disk. Unknown and duplicate
// fields are rejected, matching the JSON routes.
func readImageEditForm(w http.ResponseWriter, r *http.Request) (imageEditForm, error) {
	var out imageEditForm
	r.Body = http.MaxBytesReader(w, r.Body, maxImageEditBodyBytes)
	mr, err := r.MultipartReader()
	if err != nil {
		return out, invalid("", "expected multipart/form-data: %v", err)
	}
	seen := make(map[string]bool, len(imageEditFields))
	for {
		p, err := mr.NextPart()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return out, decodeError(err)
		}
		name := p.FormName()
		if !imageEditFields[name] {
			p.Close()
			return out, &APIError{Status: 400, Message: "unsupported parameter: " + name, Param: name, Code: "unsupported_parameter"}
		}
		if seen[name] {
			p.Close()
			return out, invalid(name, "%s is specified more than once", name)
		}
		seen[name] = true
		if name == "image" || name == "mask" {
			data, err := readImagePart(p, name)
			p.Close()
			if err != nil {
				return out, err
			}
			if name == "image" {
				out.Image = data
			} else {
				out.Mask = data
			}
			continue
		}
		text, err := readFormText(p, name)
		p.Close()
		if err != nil {
			return out, err
		}
		if err := out.set(name, text); err != nil {
			return out, err
		}
	}
	if len(out.Image) == 0 {
		return out, invalid("image", "image is required")
	}
	return out, nil
}

func readFormText(p *multipart.Part, name string) (string, error) {
	b, err := io.ReadAll(io.LimitReader(p, maxTextBytes+1))
	if err != nil {
		return "", decodeError(err)
	}
	if len(b) > maxTextBytes {
		return "", invalid(name, "%s exceeds %d bytes", name, maxTextBytes)
	}
	return string(b), nil
}

func readImagePart(p *multipart.Part, name string) ([]byte, error) {
	b, err := io.ReadAll(io.LimitReader(p, MaxImageInputBytes+1))
	if err != nil {
		return nil, decodeError(err)
	}
	if len(b) > MaxImageInputBytes {
		return nil, &APIError{Status: http.StatusRequestEntityTooLarge, Param: name,
			Message: fmt.Sprintf("%s exceeds %d MiB", name, MaxImageInputBytes>>20)}
	}
	if len(b) == 0 {
		return nil, invalid(name, "%s is empty", name)
	}
	return b, nil
}

func (f *imageEditForm) set(name, text string) error {
	switch name {
	case "model":
		f.Model = text
	case "prompt":
		f.Prompt = text
	case "negative_prompt":
		f.NegativePrompt = text
	case "size":
		f.Size = text
	case "response_format":
		f.ResponseFormat = text
	case "sampler":
		f.Sampler = text
	case "scheduler":
		f.Scheduler = text
	case "steps":
		v, err := strconv.Atoi(text)
		if err != nil {
			return invalid(name, "steps must be an integer")
		}
		f.Steps = v
	case "n":
		v, err := strconv.Atoi(text)
		if err != nil {
			return invalid(name, "n must be an integer")
		}
		f.N = &v
	case "seed":
		v, err := strconv.ParseInt(text, 10, 64)
		if err != nil {
			return invalid(name, "seed must be an integer")
		}
		f.Seed = &v
	case "cfg_scale", "flow_shift", "strength":
		v, err := strconv.ParseFloat(text, 64)
		if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
			return invalid(name, "%s must be a finite number", name)
		}
		switch name {
		case "cfg_scale":
			f.CFGScale = &v
		case "flow_shift":
			f.FlowShift = &v
		default:
			f.Strength = &v
		}
	}
	return nil
}

// writeImageResult renders one successful image run in the OpenAI shape.
func writeImageResult(w http.ResponseWriter, result ImageResult) {
	data := make([]map[string]any, len(result.Images))
	for i, im := range result.Images {
		data[i] = map[string]any{"b64_json": base64.StdEncoding.EncodeToString(im.PNG), "revised_prompt": nil}
	}
	respond(w, 200, map[string]any{
		"created": time.Now().Unix(),
		"data":    data,
		"usage": map[string]any{
			"images": result.Usage.Images, "steps": result.Usage.Steps,
			"megapixels":  result.Usage.Megapixels,
			"queue_ms":    float64(result.Usage.QueueWait) / float64(time.Millisecond),
			"duration_ms": float64(result.Usage.Duration) / float64(time.Millisecond),
		},
	})
}

// writeImageBadRequest renders a parsing or validation failure.
func writeImageBadRequest(w http.ResponseWriter, trace *observe.Trace, err error) {
	var api *APIError
	if errors.As(err, &api) {
		respond(w, api.Status, errorBodyID(api.Status, api.Message, api.Param, api.Code, trace.ID()))
		return
	}
	respond(w, 400, errorBodyID(400, err.Error(), "", "", trace.ID()))
}

// writeImageRunError maps a backend failure to the image endpoint's status.
// Busy is 429 with Retry-After; a backend fault is 500; anything else is a
// request error, which includes admission and input-image validation.
func writeImageRunError(w http.ResponseWriter, r *http.Request, trace *observe.Trace, err error) {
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

func parseImageSize(size string) (int, int, error) {
	if size == "" {
		return 0, 0, nil
	}
	w, h, ok := strings.Cut(size, "x")
	if !ok {
		w, h, ok = strings.Cut(size, "X")
	}
	width, err1 := strconv.Atoi(w)
	height, err2 := strconv.Atoi(h)
	if !ok || err1 != nil || err2 != nil || width < 1 || height < 1 || width > 16384 || height > 16384 {
		return 0, 0, invalid("size", "size must be WxH with positive dimensions")
	}
	return width, height, nil
}

// Options applies the same limits and defaults for HTTP and native clients.
// Errors are *APIError values naming the offending parameter.
func (req ChatRequest) Options() (contracts.ChatOptions, error) {
	// An omitted limit leaves the budget to the serving model: the context
	// left after the prompt, capped by the deployment default.
	var limit int
	fit := req.MaxTokens == nil && req.MaxCompletionTokens == nil
	if req.MaxTokens != nil {
		limit = *req.MaxTokens
	}
	if req.MaxCompletionTokens != nil {
		if req.MaxTokens != nil {
			return contracts.ChatOptions{}, invalid("max_completion_tokens", "specify only one token limit")
		}
		limit = *req.MaxCompletionTokens
	}
	if req.N != nil && *req.N != 1 {
		return contracts.ChatOptions{}, invalid("n", "only n=1 is supported")
	}
	stop, err := parseStop(req.Stop)
	if err != nil {
		return contracts.ChatOptions{}, err
	}
	if len(stop) > 4 {
		return contracts.ChatOptions{}, invalid("stop", "stop accepts at most 4 sequences")
	}
	format, err := req.ResponseFormat.options()
	if err != nil {
		return contracts.ChatOptions{}, err
	}
	var bias map[int]float32
	if len(req.LogitBias) > 0 {
		bias = make(map[int]float32, len(req.LogitBias))
		for k, v := range req.LogitBias {
			id, err := strconv.Atoi(k)
			if err != nil {
				return contracts.ChatOptions{}, invalid("logit_bias", "logit_bias keys must be token IDs")
			}
			bias[id] = v
		}
	}
	top := 0
	if req.TopLogprobs != nil {
		top = *req.TopLogprobs
	}
	var seed int64
	if req.Seed != nil {
		seed = *req.Seed
	} else {
		seed = rand.Int64()
	}
	scale := float32(0)
	if req.Adapter != "" {
		scale = 1
	}
	if req.AdapterScale != nil {
		if req.Adapter == "" {
			return contracts.ChatOptions{}, invalid("adapter_scale", "adapter_scale requires adapter")
		}
		scale = *req.AdapterScale
	}
	return contracts.ChatOptions{Tools: req.Tools, ToolChoice: req.ToolChoice, ParallelToolCalls: req.ParallelToolCalls, EnableThinking: req.EnableThinking, MaxTokens: limit, FitContext: fit, Temperature: req.Temperature, TopP: req.TopP, Seed: seed,
		Stop: stop, ResponseFormat: format, Logprobs: req.Logprobs, TopLogprobs: top, PresencePenalty: req.PresencePenalty, FrequencyPenalty: req.FrequencyPenalty, LogitBias: bias,
		Adapter: req.Adapter, AdapterScale: scale}, nil
}

func parseStop(raw json.RawMessage) ([]string, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return nil, nil
	}
	var one string
	if json.Unmarshal(raw, &one) == nil {
		return []string{one}, nil
	}
	var many []string
	if err := json.Unmarshal(raw, &many); err != nil {
		return nil, invalid("stop", "stop must be a string or an array of strings")
	}
	return many, nil
}

func (f *responseFormat) options() (*contracts.ResponseFormat, error) {
	if f == nil || f.Type == "text" {
		if f != nil && f.JSONSchema != nil {
			return nil, invalid("response_format", "json_schema requires type json_schema")
		}
		return nil, nil
	}
	switch f.Type {
	case "json_object":
		if f.JSONSchema != nil {
			return nil, invalid("response_format", "json_schema requires type json_schema")
		}
		return &contracts.ResponseFormat{Type: f.Type}, nil
	case "json_schema":
		if f.JSONSchema == nil || len(f.JSONSchema.Schema) == 0 || f.JSONSchema.Name == "" {
			return nil, invalid("response_format", "json_schema needs a name and a schema")
		}
		return &contracts.ResponseFormat{Type: f.Type, Schema: f.JSONSchema.Schema}, nil
	}
	return nil, invalid("response_format", "unsupported response_format type %q", f.Type)
}

// logprobs renders choices[].logprobs: null unless requested.
func logprobs(requested bool, r contracts.Result) any {
	if !requested {
		return nil
	}
	content := make([]map[string]any, len(r.Logprobs))
	for i, e := range r.Logprobs {
		top := make([]map[string]any, len(e.Top))
		for j, alt := range e.Top {
			top[j] = map[string]any{"token": alt.Token, "logprob": alt.Logprob, "bytes": alt.Bytes}
		}
		content[i] = map[string]any{"token": e.Token, "logprob": e.Logprob, "bytes": e.Bytes, "top_logprobs": top}
	}
	return map[string]any{"content": content, "refusal": nil}
}
