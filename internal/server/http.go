package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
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
	"github.com/tingly-dev/tingly-infer/protocol"
)

const (
	// maxTextBytes bounds prompt text independently of image payloads.
	maxTextBytes = protocol.MaxTextBytes
	// maxCompletionPrompts bounds one legacy completion prompt array.
	maxCompletionPrompts = protocol.MaxCompletionPrompts
)

var mediaPolicy = media.DefaultPolicy()

// MaxImageInputBytes bounds each input image of an edit request: the init
// image and the mask are capped independently, over HTTP and the native API.
const MaxImageInputBytes = protocol.MaxImageInputBytes

// ChatRequest is the supported subset of Chat Completions inputs. Unknown
// fields are rejected, so a parameter is either honoured or a 400.
//
// It is the public compatibility shape exported as infer.ChatRequest and keeps
// the native message and tool types. HTTP parsing itself lives in protocol;
// this type exists for native callers and its Options method.
type ChatRequest struct {
	Tools             []contracts.Tool    `json:"tools"`
	ToolChoice        json.RawMessage     `json:"tool_choice"`
	ParallelToolCalls *bool               `json:"parallel_tool_calls"`
	EnableThinking    bool                `json:"enable_thinking"`
	Model             string              `json:"model"`
	Messages          []contracts.Message `json:"messages"`
	TopP              float64             `json:"top_p"`
	// Seed nil draws a fresh seed per request, as OpenAI samples do.
	Seed                *int64                  `json:"seed"`
	StreamOptions       *protocol.StreamOptions `json:"stream_options"`
	MaxTokens           *int                    `json:"max_tokens"`
	MaxCompletionTokens *int                    `json:"max_completion_tokens"`
	Stream              bool                    `json:"stream"`
	Temperature         float64                 `json:"temperature"`
	// Stop is a string or an array of up to four strings.
	Stop             json.RawMessage          `json:"stop"`
	N                *int                     `json:"n"`
	ResponseFormat   *protocol.ResponseFormat `json:"response_format"`
	Logprobs         bool                     `json:"logprobs"`
	TopLogprobs      *int                     `json:"top_logprobs"`
	PresencePenalty  float64                  `json:"presence_penalty"`
	FrequencyPenalty float64                  `json:"frequency_penalty"`
	LogitBias        map[string]float32       `json:"logit_bias"`
	// User is accepted for SDK compatibility and ignored. It is never an
	// identity: isolation comes only from trusted middleware.
	User string `json:"user"`
	// Adapter selects a configured LoRA adapter by name. AdapterScale
	// defaults to 1 when omitted; zero runs the base model.
	Adapter      string   `json:"adapter"`
	AdapterScale *float32 `json:"adapter_scale"`
}

func invalid(param, format string, args ...any) error {
	return protocol.Invalid(param, format, args...)
}

// errorBody renders the OpenAI error object. type follows the status class
// and code is null unless known.
func errorBody(status int, msg, param, code string) map[string]any {
	return protocol.ErrorBody(status, msg, param, code, "")
}

// errorBodyID is errorBody with the request correlation id at the top level,
// so a client can quote it without exposing request content.
func errorBodyID(status int, msg, param, code, id string) map[string]any {
	return protocol.ErrorBody(status, msg, param, code, id)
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
	MaxBatchBytes = protocol.MaxBatchBytes
	MaxBatchItems = protocol.MaxBatchItems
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
			r.Body = limitBody(w, r.Body, protocol.MaxBatchBytes)
			body, err := protocol.ParseBatch(r.Body)
			if err != nil {
				if pe, ok := protocolError(err); ok {
					fail(pe.Status, pe.Message)
				} else {
					fail(400, err.Error())
				}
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
				case item.Model != "" && model != "" && item.Model != model:
					fail(400, "one model per batch")
					return
				case model == "":
					model = item.Model
				}
				messages := toContractsMessages(item.Messages)
				if err := checkPrompt(messages); err != nil {
					fail(400, "requests["+strconv.Itoa(i)+"]: "+err.Error())
					return
				}
				opt, err := item.ChatRequest.Options()
				if err != nil {
					fail(400, err.Error())
					return
				}
				options := toContractsOptions(opt)
				if item.Priority != nil {
					options.Priority = *item.Priority
				}
				if item.TimeoutMS != nil && (*item.TimeoutMS < 0 || *item.TimeoutMS > math.MaxInt64/int64(time.Millisecond)) {
					fail(400, "timeout_ms is out of range")
					return
				}
				var timeout time.Duration
				if item.TimeoutMS != nil {
					timeout = time.Duration(*item.TimeoutMS) * time.Millisecond
				}
				reqs[i] = contracts.BatchRequest{ID: item.ID, Messages: messages, Options: options, Timeout: timeout}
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
					entry["usage"] = toProtocolResult(result.Result).Usage()
				}
				out[i] = entry
			}
			respond(w, 200, map[string]any{"object": "batch", "model": model, "requests": out})
		})
	}
	mux.HandleFunc("POST /v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		r, trace := beginRequest(w, r)
		fail := func(status int, msg string) { respond(w, status, errorBodyID(status, msg, "", "", trace.ID())) }
		failWith := func(err error) { respondProtocolError(w, trace, err) }
		r.Body = limitBody(w, r.Body, protocol.MaxBodyBytes)
		wire, err := protocol.ParseChatRequest(r.Body)
		if err != nil {
			failWith(err)
			return
		}
		// Image bytes have their own limits and count toward the request
		// budget together with prompt text.
		messages := toContractsMessages(wire.Messages)
		if err := checkPrompt(messages); err != nil {
			fail(400, err.Error())
			return
		}
		modelID := wire.Model
		target, ok := routes[modelID]
		if !ok {
			respond(w, 404, errorBodyID(404, "model unavailable, see /v1/models", "model", "model_not_found", trace.ID()))
			return
		}
		if !wire.Stream && wire.StreamOptions != nil {
			failWith(protocol.Invalid("stream_options", "stream_options requires stream=true"))
			return
		}
		if wire.Stream && wire.Logprobs {
			failWith(protocol.Invalid("logprobs", "logprobs requires stream=false"))
			return
		}
		opt, err := wire.Options()
		if err != nil {
			failWith(err)
			return
		}
		options := toContractsOptions(opt)
		if untrustedIdentity(r) {
			fail(400, identityRejection)
			return
		}
		// Identity comes only from trusted middleware, never from the body.
		// It also enables automatic prefix reuse within this credential.
		if options.Identity = identityFrom(r.Context()); !options.Identity.IsZero() {
			options.Prefix = cache.PrefixKey{Scope: "http:" + r.Header.Get("Authorization")}
		}
		session := contracts.SessionRequest{Key: r.Header.Get(SessionHeader), Owner: "http:" + r.Header.Get("Authorization"), Publish: func(key string) {
			w.Header().Set(SessionHeader, key)
			w.Header().Set("Cache-Control", "no-store")
		}}
		var stream *eventStream
		var emit func(string) error
		if wire.Stream {
			stream = NewEventStreamWithID(w, modelID, trace.ID())
			emit = stream.content
			options.OnToolCall = stream.Call
			contracts.BindStart(&options, stream.start)
		}
		trace.Decoded()
		result, err := target(r.Context(), messages, options, emit, session)
		if err != nil {
			w.Header().Del(SessionHeader)
			if errors.Is(r.Context().Err(), context.DeadlineExceeded) {
				if stream != nil && stream.Started() {
					stream.failure()
				} else {
					fail(protocol.StatusGatewayTimeout, "request deadline exceeded")
				}
				return
			}
			if r.Context().Err() != nil {
				return
			}
			if stream != nil && stream.Started() {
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
			stream.Finish(result, wire.StreamOptions != nil && wire.StreamOptions.IncludeUsage)
			return
		}
		data, err := protocol.EncodeChatResponse(time.Now(), modelID, toProtocolResult(result), wire.Logprobs)
		if err != nil {
			fail(500, contracts.ErrBackend.Error())
			return
		}
		respondBytes(w, 200, data)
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
			r.Body = limitBody(w, r.Body, protocol.MaxImageBodyBytes)
			wire, err := protocol.ParseImageRequest(r.Body)
			if err != nil {
				writeImageBadRequest(w, trace, err)
				return
			}
			target, ok := images[wire.Model]
			if !ok {
				respond(w, 404, errorBodyID(404, "model unavailable, see /v1/models", "model", "model_not_found", trace.ID()))
				return
			}
			params, err := wire.Resolve()
			if err != nil {
				writeImageBadRequest(w, trace, err)
				return
			}
			result, err := target(r.Context(), ImageRequest{
				Prompt: wire.Prompt, NegativePrompt: wire.NegativePrompt,
				Width: params.Width, Height: params.Height, Steps: wire.Steps,
				CFG: params.CFG, FlowShift: params.FlowShift, Seed: wire.Seed,
				Sampler: wire.Sampler, Scheduler: wire.Scheduler, Count: params.Count,
			})
			if err != nil {
				writeImageRunError(w, r, trace, err)
				return
			}
			writeImageResult(w, trace, result)
		})
		// The edits route is the OpenAI multipart shape: image, optional mask,
		// prompt and the same numeric fields as generations. TB owns the
		// production gateway; this is the development surface.
		mux.HandleFunc("POST /v1/images/edits", func(w http.ResponseWriter, r *http.Request) {
			r, trace := beginRequest(w, r)
			r.Body = limitBody(w, r.Body, protocol.MaxImageEditBodyBytes)
			mr, err := r.MultipartReader()
			if err != nil {
				writeImageBadRequest(w, trace, invalid("", "expected multipart/form-data: %v", err))
				return
			}
			form, err := protocol.ParseImageEditForm(mr)
			if err != nil {
				writeImageBadRequest(w, trace, err)
				return
			}
			target, ok := images[form.Model]
			if !ok {
				respond(w, 404, errorBodyID(404, "model unavailable, see /v1/models", "model", "model_not_found", trace.ID()))
				return
			}
			params, err := form.Resolve()
			if err != nil {
				writeImageBadRequest(w, trace, err)
				return
			}
			result, err := target(r.Context(), ImageRequest{
				Prompt: form.Prompt, NegativePrompt: form.NegativePrompt,
				Width: params.Width, Height: params.Height, Steps: form.Steps,
				CFG: params.CFG, FlowShift: params.FlowShift, Seed: form.Seed,
				Sampler: form.Sampler, Scheduler: form.Scheduler, Count: params.Count,
				InitImage: form.Image, Mask: form.Mask, Strength: params.Strength,
			})
			if err != nil {
				writeImageRunError(w, r, trace, err)
				return
			}
			writeImageResult(w, trace, result)
		})
	}
	if len(speech) > 0 {
		// The OpenAI-compatible transcription surface. The file is bounded
		// before the runtime decodes it; srt/vtt are documented as unsupported.
		mux.HandleFunc("POST /v1/audio/transcriptions", func(w http.ResponseWriter, r *http.Request) {
			r, trace := beginRequest(w, r)
			r.Body = limitBody(w, r.Body, protocol.MaxSpeechBodyBytes)
			mr, err := r.MultipartReader()
			if err != nil {
				writeTranscriptionError(w, r, trace, invalid("", "expected multipart/form-data: %v", err))
				return
			}
			form, err := protocol.ParseTranscribeForm(mr)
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
			failWith := func(err error) { respondProtocolError(w, trace, err) }
			r.Body = limitBody(w, r.Body, protocol.MaxEmbedBodyBytes)
			wire, err := protocol.ParseEmbedRequest(r.Body)
			if err != nil {
				failWith(err)
				return
			}
			target, ok := embeddings[wire.Model]
			if !ok {
				respond(w, 404, errorBodyID(404, "model unavailable, see /v1/models", "model", "model_not_found", trace.ID()))
				return
			}
			texts, err := wire.Inputs()
			if err != nil {
				failWith(err)
				return
			}
			trace.Decoded()
			result, err := target(r.Context(), texts)
			if err != nil {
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
				return
			}
			if len(result.Vectors) != len(texts) {
				fail(500, contracts.ErrBackend.Error())
				return
			}
			data, err := protocol.EncodeEmbeddingsResponse(wire.Model, result.Vectors, result.PromptTokens)
			if err != nil {
				fail(500, contracts.ErrBackend.Error())
				return
			}
			respondBytes(w, 200, data)
		})
		mux.HandleFunc("POST /v1/rerank", func(w http.ResponseWriter, r *http.Request) {
			handleRerank(w, r, embeddings)
		})
	}
	return mux
}

// writeImageResult renders one successful image run in the OpenAI shape.
func writeImageResult(w http.ResponseWriter, trace *observe.Trace, result ImageResult) {
	images := make([][]byte, len(result.Images))
	for i, im := range result.Images {
		images[i] = im.PNG
	}
	data, err := protocol.EncodeImageResponse(time.Now(), images, protocol.ImageUsage{
		Images: result.Usage.Images, Steps: result.Usage.Steps, Megapixels: result.Usage.Megapixels,
		QueueWait: result.Usage.QueueWait, Duration: result.Usage.Duration,
	})
	if err != nil {
		respond(w, 500, errorBodyID(500, contracts.ErrBackend.Error(), "", "", trace.ID()))
		return
	}
	respondBytes(w, 200, data)
}

// writeImageBadRequest renders a parsing or validation failure.
func writeImageBadRequest(w http.ResponseWriter, trace *observe.Trace, err error) {
	respondProtocolError(w, trace, err)
}

// writeImageRunError maps a backend failure to the image endpoint's status.
// Busy is 429 with Retry-After; a backend fault is 500; anything else is a
// request error, which includes admission and input-image validation.
func writeImageRunError(w http.ResponseWriter, r *http.Request, trace *observe.Trace, err error) {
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

// Options applies the same limits and defaults for HTTP and native clients.
// Errors are protocol.Error values naming the offending parameter.
//
// The logic lives in protocol; this method keeps the public native shape.
func (req ChatRequest) Options() (contracts.ChatOptions, error) {
	opt, err := protocol.OptionFields{
		Tools: toProtocolTools(req.Tools), ToolChoice: req.ToolChoice, ParallelToolCalls: req.ParallelToolCalls,
		EnableThinking: req.EnableThinking, MaxTokens: req.MaxTokens, MaxCompletionTokens: req.MaxCompletionTokens,
		N: req.N, Stop: req.Stop, ResponseFormat: req.ResponseFormat, Logprobs: req.Logprobs,
		TopLogprobs: req.TopLogprobs, PresencePenalty: req.PresencePenalty, FrequencyPenalty: req.FrequencyPenalty,
		LogitBias: req.LogitBias, Seed: req.Seed, Adapter: req.Adapter, AdapterScale: req.AdapterScale,
		Temperature: req.Temperature, TopP: req.TopP,
	}.Parse()
	if err != nil {
		return contracts.ChatOptions{}, err
	}
	out := toContractsOptions(opt)
	// Native callers may attach fields the OpenAI wire cannot carry, such as
	// cache_control on a tool. Keep their tool values as given.
	out.Tools = req.Tools
	return out, nil
}

func toProtocolTools(in []contracts.Tool) []protocol.Tool {
	if in == nil {
		return nil
	}
	out := make([]protocol.Tool, len(in))
	for i, t := range in {
		out[i] = protocol.Tool{Type: t.Type}
		out[i].Function.Name = t.Function.Name
		out[i].Function.Description = t.Function.Description
		out[i].Function.Parameters = t.Function.Parameters
		out[i].Function.Strict = t.Function.Strict
	}
	return out
}
