package eval

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image/png"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"sort"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer/llama"
	"github.com/tingly-dev/tingly-infer/sdcpp"

	"github.com/tingly-dev/tingly-infer"
	backendpkg "github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/sdcpppack"
)

// Engine is the backend eval cases execute against. ProcessEngine wraps the
// production Runtime (Chat, Embed and GenerateImage); HTTPEngine talks to a
// standalone worker over its OpenAI-compatible routes.
type Engine interface {
	Chat(ctx context.Context, msgs []contracts.Message, opt contracts.ChatOptions) (ChatResult, error)
	Embed(ctx context.Context, texts []string) ([][]float32, error)
	GenerateImage(ctx context.Context, req ImageRequest) ([]ImageOutput, error)
	Info() EngineInfo
	Close() error
}

// ChatResult is the normalized chat response used by the runner.
type ChatResult struct {
	Text             string
	ToolCalls        []contracts.ToolCall
	FinishReason     string
	PromptTokens     int
	CompletionTokens int
}

// ImageRequest is the subset of image options eval suites expose.
type ImageRequest struct {
	Prompt         string
	NegativePrompt string
	Width          int
	Height         int
	Steps          int
	Count          int
	Seed           *int64
}

// ImageOutput is one generated PNG.
type ImageOutput struct {
	PNG           []byte
	Width, Height int
}

// EngineInfo identifies what produced a report for the baseline fingerprint.
type EngineInfo struct {
	Mode            string // in-process or http
	Engine          string // goinfer-cpu, llama, sdcpp or http
	EngineVersion   string // engine build, e.g. goinfer v0.27.0, llama.cpp b13368, sd.cpp master-1247-bb5af6a
	ModelID         string
	ModelSHA256     string
	ProjectorSHA256 string
	AdapterSHA256   string
	Quant           string // weight quantization, e.g. Q8_0
}

// ProcessEngine runs cases in-process through the same Runtime used by
// serving: Runtime.Chat, Runtime.Embed and Runtime.GenerateImage.
type ProcessEngine struct {
	rt   *infer.Runtime
	info EngineInfo
}

// EngineUnavailableError reports that the runtime library needed to open a
// model is missing in this environment (for example the llama.cpp or
// stable-diffusion.cpp directory). The CLI maps it to exit status 3, matching
// model-resolution failures, instead of a check failure.
type EngineUnavailableError struct {
	Detail string
}

func (e *EngineUnavailableError) Error() string { return e.Detail }

// IsEngineUnavailable reports whether err means a required runtime library or
// backend is unavailable in this environment.
func IsEngineUnavailable(err error) bool {
	var unavailable *EngineUnavailableError
	return errors.As(err, &unavailable)
}

// libraryPathAvailable reports whether path is a usable stable-diffusion.cpp
// library: either the shared-library file itself or a directory holding it.
func libraryPathAvailable(path string) bool {
	info, err := os.Stat(path)
	if err != nil {
		return false
	}
	if !info.IsDir() {
		return info.Mode().IsRegular()
	}
	inner, err := os.Stat(filepath.Join(path, sdcpp.LibraryFile()))
	return err == nil && inner.Mode().IsRegular()
}

// llamaLibraryName is the llama.cpp shared-library file name for goos.
func llamaLibraryName(goos string) string {
	switch goos {
	case "darwin":
		return "libllama.dylib"
	case "windows":
		return "llama.dll"
	default:
		return "libllama.so"
	}
}

// libraryDirContains reports whether dir holds the llama.cpp shared library
// named for goos.
func libraryDirContains(dir, goos string) bool {
	info, err := os.Stat(dir)
	if err != nil || !info.IsDir() {
		return false
	}
	inner, err := os.Stat(filepath.Join(dir, llamaLibraryName(goos)))
	return err == nil && inner.Mode().IsRegular()
}

// libraryDirAvailable reports whether dir holds the llama.cpp shared library.
func libraryDirAvailable(dir string) bool {
	return libraryDirContains(dir, runtime.GOOS)
}

// OpenProcessEngine loads one local checkpoint and returns its in-process
// engine. backend is "cpu" (GoInfer) or "llama"; quant is a GoInfer
// quantization name; context zero keeps the runtime default (2048).
func OpenProcessEngine(ref ModelRef, backend, library, quant string, context int) (*ProcessEngine, error) {
	if backend == "" {
		backend = "cpu"
	}
	if quant == "" {
		quant = "auto"
	}
	if ref.Image {
		if library == "" {
			return nil, &EngineUnavailableError{Detail: "image models need --library pointing at the stable-diffusion.cpp directory or library file"}
		}
		// sdcpp.Load accepts either the shared library file or a directory
		// holding it; llama.cpp below requires a directory.
		if !libraryPathAvailable(library) {
			return nil, &EngineUnavailableError{Detail: fmt.Sprintf("stable-diffusion.cpp library %q is not available", library)}
		}
		rt, err := infer.OpenImage(infer.ImageModel{Diffusion: ref.Path, Library: library}, infer.CPUOptions{})
		if err != nil {
			return nil, err
		}
		sha, _ := FileSHA256(ref.Path)
		info := EngineInfo{Mode: "in-process", Engine: "sdcpp", EngineVersion: sdcppEngineVersion(runtimeStatus(rt)), ModelID: rt.ID(), ModelSHA256: sha}
		return &ProcessEngine{rt: rt, info: info}, nil
	}
	opts := infer.CPUOptions{Backend: backend, Quant: quant, Context: context}
	if ref.ProjectorPath != "" {
		opts.MMProj = ref.ProjectorPath
		if opts.Backend == "cpu" {
			opts.Backend = "llama"
		}
	}
	if ref.AdapterPath != "" {
		if opts.Backend != "llama" {
			if library != "" {
				opts.Backend = "llama"
			} else {
				return nil, &EngineUnavailableError{Detail: fmt.Sprintf("LoRA adapter %s requires the llama backend: pass --backend llama --library <llama.cpp directory>", ref.AdapterName)}
			}
		}
		opts.Adapters = []backendpkg.LoRA{{Name: ref.AdapterName, Path: ref.AdapterPath, SHA256: ref.AdapterSHA256}}
	}
	if opts.Backend == "llama" {
		if strings.TrimSpace(library) == "" {
			return nil, &EngineUnavailableError{Detail: "llama backend (needed by --backend llama, a projector or an adapter) requires --library <llama.cpp directory>"}
		}
		if !libraryDirAvailable(library) {
			return nil, &EngineUnavailableError{Detail: fmt.Sprintf("llama.cpp library directory %q is not available", library)}
		}
		opts.Library = library
	}
	rt, err := infer.Open(ref.Path, opts)
	if err != nil {
		return nil, err
	}
	modelInfo := rt.ModelInfo()
	engineName, engineVersion := "goinfer-cpu", GoInferVersion()
	if opts.Backend == "llama" {
		engineName, engineVersion = "llama", llamaEngineVersion(library)
	}
	info := EngineInfo{
		Mode:          "in-process",
		Engine:        engineName,
		EngineVersion: engineVersion,
		ModelID:       rt.ID(),
		ModelSHA256:   modelInfo.SHA256,
		AdapterSHA256: ref.AdapterSHA256,
		Quant:         modelInfo.Quantization,
	}
	if ref.ProjectorPath != "" {
		if sha, err := FileSHA256(ref.ProjectorPath); err == nil {
			info.ProjectorSHA256 = sha
		}
	}
	return &ProcessEngine{rt: rt, info: info}, nil
}

func (e *ProcessEngine) Chat(ctx context.Context, msgs []contracts.Message, opt contracts.ChatOptions) (ChatResult, error) {
	res, err := e.rt.Chat(ctx, msgs, opt, nil)
	if err != nil {
		return ChatResult{}, err
	}
	return ChatResult{
		Text:             res.Text,
		ToolCalls:        res.ToolCalls,
		FinishReason:     res.FinishReason,
		PromptTokens:     res.PromptTokens,
		CompletionTokens: res.CompletionTokens,
	}, nil
}

func (e *ProcessEngine) Embed(ctx context.Context, texts []string) ([][]float32, error) {
	vecs, _, err := e.rt.Embed(ctx, texts)
	return vecs, err
}

func (e *ProcessEngine) GenerateImage(ctx context.Context, req ImageRequest) ([]ImageOutput, error) {
	res, err := e.rt.GenerateImage(ctx, infer.ImageRequest{
		Prompt: req.Prompt, NegativePrompt: req.NegativePrompt,
		Width: req.Width, Height: req.Height, Steps: req.Steps,
		Count: req.Count, Seed: req.Seed,
	})
	if err != nil {
		return nil, err
	}
	out := make([]ImageOutput, len(res.Images))
	for i, im := range res.Images {
		out[i] = ImageOutput{PNG: im.PNG, Width: im.Width, Height: im.Height}
	}
	return out, nil
}

func (e *ProcessEngine) Info() EngineInfo { return e.info }

func (e *ProcessEngine) Close() error { return e.rt.Close() }

// HTTPEngine runs cases against a standalone tingly-infer worker over HTTP.
type HTTPEngine struct {
	BaseURL string
	Client  *http.Client
	Token   string
	info    EngineInfo
}

// NewHTTPEngine discovers the served model ID and returns a client for baseURL.
// When modelArg is empty, a single served model is selected; otherwise modelArg
// must match a served model ID. token, when non-empty, is sent as a bearer
// credential.
func NewHTTPEngine(ctx context.Context, baseURL, modelArg string, client *http.Client, token string) (*HTTPEngine, error) {
	baseURL = strings.TrimRight(strings.TrimSpace(baseURL), "/")
	if baseURL == "" {
		return nil, errors.New("eval: --http requires a URL")
	}
	if client == nil {
		client = &http.Client{}
	}
	e := &HTTPEngine{
		BaseURL: baseURL,
		Client:  client,
		Token:   token,
		info:    EngineInfo{Mode: "http", Engine: "http"},
	}
	ids, err := e.listModels(ctx)
	if err != nil {
		return nil, err
	}
	id, err := pickModel(modelArg, ids)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", baseURL, err)
	}
	e.info.ModelID = id
	return e, nil
}

// SetLocalIdentity fills the model digest, projector digest, adapter digest
// and quantization from local files when the operator ran --http against a
// model they can also resolve locally.
func (e *HTTPEngine) SetLocalIdentity(sha, quant, projectorSHA, adapterSHA string) {
	e.info.ModelSHA256 = sha
	e.info.Quant = quant
	e.info.ProjectorSHA256 = projectorSHA
	e.info.AdapterSHA256 = adapterSHA
}

func (e *HTTPEngine) Info() EngineInfo { return e.info }

func (e *HTTPEngine) Close() error { return nil }

func pickModel(arg string, ids []string) (string, error) {
	if len(ids) == 0 {
		return "", errors.New("worker advertises no models")
	}
	if arg != "" {
		for _, id := range ids {
			if id == arg {
				return id, nil
			}
		}
	}
	if len(ids) == 1 {
		return ids[0], nil
	}
	if arg == "" {
		return "", fmt.Errorf("worker serves several models (%s); pass --model with one of them", strings.Join(ids, ", "))
	}
	return "", fmt.Errorf("model %q is not served (available: %s)", arg, strings.Join(ids, ", "))
}

func (e *HTTPEngine) listModels(ctx context.Context) ([]string, error) {
	var out struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := e.doJSON(ctx, http.MethodGet, "/v1/models", nil, &out); err != nil {
		return nil, fmt.Errorf("GET /v1/models: %w", err)
	}
	ids := make([]string, 0, len(out.Data))
	for _, m := range out.Data {
		if m.ID != "" {
			ids = append(ids, m.ID)
		}
	}
	sort.Strings(ids)
	return ids, nil
}

type wireChatRequest struct {
	Model          string              `json:"model"`
	Messages       any                 `json:"messages"`
	MaxTokens      int                 `json:"max_tokens,omitempty"`
	Temperature    float64             `json:"temperature"`
	Seed           *int64              `json:"seed,omitempty"`
	Stop           any                 `json:"stop,omitempty"`
	Tools          []contracts.Tool    `json:"tools,omitempty"`
	ToolChoice     json.RawMessage     `json:"tool_choice,omitempty"`
	ResponseFormat *wireResponseFormat `json:"response_format,omitempty"`
	EnableThinking bool                `json:"enable_thinking,omitempty"`
	Adapter        string              `json:"adapter,omitempty"`
	AdapterScale   *float32            `json:"adapter_scale,omitempty"`
}

// wireMessages converts runtime messages to the OpenAI wire shape. Content
// blocks become an array of text, image_url (base64 data URI) and input_audio
// parts, matching what the worker's chat route accepts.
func wireMessages(msgs []contracts.Message) ([]any, error) {
	out := make([]any, len(msgs))
	for i, m := range msgs {
		if len(m.Blocks) == 0 {
			out[i] = map[string]any{"role": m.Role, "content": m.Content}
			continue
		}
		parts := make([]map[string]any, 0, len(m.Blocks))
		for j, b := range m.Blocks {
			switch b.Type {
			case contracts.BlockText:
				parts = append(parts, map[string]any{"type": "text", "text": b.Text})
			case contracts.BlockImage:
				if b.Source == nil || b.Source.Type != "base64" || b.Source.Data == "" {
					return nil, fmt.Errorf("messages[%d].blocks[%d]: image block needs a base64 source", i, j)
				}
				parts = append(parts, map[string]any{
					"type":      "image_url",
					"image_url": map[string]any{"url": "data:" + b.Source.MediaType + ";base64," + b.Source.Data},
				})
			case contracts.BlockAudio:
				if b.Source == nil || b.Source.Type != "base64" || b.Source.Data == "" {
					return nil, fmt.Errorf("messages[%d].blocks[%d]: audio block needs a base64 source", i, j)
				}
				if b.Source.MediaType != "audio/wav" {
					return nil, fmt.Errorf("messages[%d].blocks[%d]: HTTP audio input supports audio/wav only, got %q", i, j, b.Source.MediaType)
				}
				parts = append(parts, map[string]any{
					"type":        "input_audio",
					"input_audio": map[string]any{"data": b.Source.Data, "format": "wav"},
				})
			default:
				return nil, fmt.Errorf("messages[%d].blocks[%d]: block type %q is not supported over HTTP", i, j, b.Type)
			}
		}
		out[i] = map[string]any{"role": m.Role, "content": parts}
	}
	return out, nil
}

type wireResponseFormat struct {
	Type       string `json:"type"`
	JSONSchema *struct {
		Name   string          `json:"name"`
		Schema json.RawMessage `json:"schema"`
	} `json:"json_schema,omitempty"`
}

type wireChatResponse struct {
	Choices []struct {
		FinishReason string `json:"finish_reason"`
		Message      struct {
			Content   string               `json:"content"`
			ToolCalls []contracts.ToolCall `json:"tool_calls"`
		} `json:"message"`
	} `json:"choices"`
	Usage struct {
		PromptTokens     int `json:"prompt_tokens"`
		CompletionTokens int `json:"completion_tokens"`
	} `json:"usage"`
}

func (e *HTTPEngine) Chat(ctx context.Context, msgs []contracts.Message, opt contracts.ChatOptions) (ChatResult, error) {
	if opt.ThinkingBudget > 0 {
		// The OpenAI-compatible worker route exposes enable_thinking but no
		// token budget; refuse rather than silently drop the budget.
		return ChatResult{}, errors.New("thinking_budget is not supported over HTTP")
	}
	wireMsgs, err := wireMessages(msgs)
	if err != nil {
		return ChatResult{}, err
	}
	seed := opt.Seed
	var stop any
	if len(opt.Stop) == 1 {
		stop = opt.Stop[0]
	} else if len(opt.Stop) > 1 {
		stop = opt.Stop
	}
	req := wireChatRequest{
		Model:          e.info.ModelID,
		Messages:       wireMsgs,
		MaxTokens:      opt.MaxTokens,
		Temperature:    opt.Temperature,
		Seed:           &seed,
		Stop:           stop,
		Tools:          opt.Tools,
		ToolChoice:     opt.ToolChoice,
		EnableThinking: opt.EnableThinking,
		Adapter:        opt.Adapter,
	}
	if opt.Adapter != "" {
		scale := opt.AdapterScale
		req.AdapterScale = &scale
	}
	if rf := opt.ResponseFormat; rf != nil {
		w := &wireResponseFormat{Type: rf.Type}
		if rf.Type == "json_schema" {
			w.JSONSchema = &struct {
				Name   string          `json:"name"`
				Schema json.RawMessage `json:"schema"`
			}{Name: "eval", Schema: rf.Schema}
		}
		req.ResponseFormat = w
	}
	var out wireChatResponse
	if err := e.doJSON(ctx, http.MethodPost, "/v1/chat/completions", req, &out); err != nil {
		return ChatResult{}, err
	}
	if len(out.Choices) != 1 {
		return ChatResult{}, fmt.Errorf("chat response has %d choices, want 1", len(out.Choices))
	}
	ch := out.Choices[0]
	return ChatResult{
		Text:             ch.Message.Content,
		ToolCalls:        ch.Message.ToolCalls,
		FinishReason:     ch.FinishReason,
		PromptTokens:     out.Usage.PromptTokens,
		CompletionTokens: out.Usage.CompletionTokens,
	}, nil
}

type wireEmbedResponse struct {
	Data []struct {
		Index     int       `json:"index"`
		Embedding []float32 `json:"embedding"`
	} `json:"data"`
}

func (e *HTTPEngine) Embed(ctx context.Context, texts []string) ([][]float32, error) {
	req := map[string]any{"model": e.info.ModelID, "input": texts, "encoding_format": "float"}
	var out wireEmbedResponse
	if err := e.doJSON(ctx, http.MethodPost, "/v1/embeddings", req, &out); err != nil {
		return nil, err
	}
	if len(out.Data) != len(texts) {
		return nil, fmt.Errorf("embedding response has %d vectors, want %d", len(out.Data), len(texts))
	}
	sort.Slice(out.Data, func(i, j int) bool { return out.Data[i].Index < out.Data[j].Index })
	vecs := make([][]float32, len(texts))
	for i, d := range out.Data {
		if d.Index != i {
			return nil, fmt.Errorf("embedding response index %d at position %d", d.Index, i)
		}
		vecs[i] = d.Embedding
	}
	return vecs, nil
}

type wireImageRequest struct {
	Model          string `json:"model"`
	Prompt         string `json:"prompt"`
	NegativePrompt string `json:"negative_prompt,omitempty"`
	Size           string `json:"size,omitempty"`
	N              int    `json:"n,omitempty"`
	Steps          int    `json:"steps,omitempty"`
	Seed           *int64 `json:"seed,omitempty"`
	ResponseFormat string `json:"response_format"`
}

type wireImageResponse struct {
	Data []struct {
		B64JSON string `json:"b64_json"`
	} `json:"data"`
}

func (e *HTTPEngine) GenerateImage(ctx context.Context, req ImageRequest) ([]ImageOutput, error) {
	w := wireImageRequest{
		Model:          e.info.ModelID,
		Prompt:         req.Prompt,
		NegativePrompt: req.NegativePrompt,
		N:              req.Count,
		Steps:          req.Steps,
		Seed:           req.Seed,
		ResponseFormat: "b64_json",
	}
	if req.Width > 0 && req.Height > 0 {
		w.Size = fmt.Sprintf("%dx%d", req.Width, req.Height)
	}
	var out wireImageResponse
	if err := e.doJSON(ctx, http.MethodPost, "/v1/images/generations", w, &out); err != nil {
		return nil, err
	}
	images := make([]ImageOutput, len(out.Data))
	for i, d := range out.Data {
		pngBytes, err := base64.StdEncoding.DecodeString(d.B64JSON)
		if err != nil {
			return nil, fmt.Errorf("image %d: invalid base64: %w", i, err)
		}
		width, height := imageSize(pngBytes)
		images[i] = ImageOutput{PNG: pngBytes, Width: width, Height: height}
	}
	return images, nil
}

func imageSize(pngBytes []byte) (int, int) {
	cfg, err := png.DecodeConfig(bytes.NewReader(pngBytes))
	if err != nil {
		return 0, 0
	}
	return cfg.Width, cfg.Height
}

type wireAPIError struct {
	Error struct {
		Message string `json:"message"`
		Type    string `json:"type"`
		Code    any    `json:"code"`
	} `json:"error"`
}

func (e *HTTPEngine) doJSON(ctx context.Context, method, path string, body any, dst any) error {
	var reader io.Reader
	if body != nil {
		raw, err := json.Marshal(body)
		if err != nil {
			return err
		}
		reader = bytes.NewReader(raw)
	}
	req, err := http.NewRequestWithContext(ctx, method, e.BaseURL+path, reader)
	if err != nil {
		return err
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	if e.Token != "" {
		req.Header.Set("Authorization", "Bearer "+e.Token)
	}
	resp, err := e.Client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(io.LimitReader(resp.Body, 64<<20))
	if err != nil {
		return err
	}
	if resp.StatusCode/100 != 2 {
		var apiErr wireAPIError
		if json.Unmarshal(data, &apiErr) == nil && apiErr.Error.Message != "" {
			return fmt.Errorf("http %d: %s", resp.StatusCode, apiErr.Error.Message)
		}
		msg := strings.TrimSpace(string(data))
		if len(msg) > 200 {
			msg = msg[:200]
		}
		if msg == "" {
			msg = resp.Status
		}
		return fmt.Errorf("http %d: %s", resp.StatusCode, msg)
	}
	if dst == nil {
		return nil
	}
	if err := json.Unmarshal(data, dst); err != nil {
		return fmt.Errorf("decode %s response: %w", path, err)
	}
	return nil
}

// requestTimeout is the default per-request deadline when a run sets none.
const requestTimeout = 5 * time.Minute

// runtimeStatus returns the image library version string reported by rt, or
// empty for non-image runtimes.
func runtimeStatus(rt *infer.Runtime) string {
	if rt == nil {
		return ""
	}
	st := rt.Status()
	if st.Image == nil {
		return ""
	}
	return st.Image.Version
}

// sdcppEngineVersion turns the sd.cpp library's "version commit" string into a
// compact engine version for fingerprints and baseline filenames. Upstream
// sd_version() reports "unknown" for release builds, so the commit is used and
// matched against the pinned installer tag when possible.
func sdcppEngineVersion(raw string) string {
	fields := strings.Fields(strings.TrimSpace(raw))
	if len(fields) == 0 {
		return ""
	}
	version, commit := fields[0], ""
	if len(fields) > 1 {
		commit = fields[len(fields)-1]
	}
	if !strings.EqualFold(version, "unknown") && version != "" {
		if commit != "" && !strings.Contains(version, commit) {
			return version + "-" + commit
		}
		return version
	}
	if commit != "" {
		if strings.HasSuffix(sdcpppack.Version, commit) {
			return sdcpppack.Version
		}
		return commit
	}
	return ""
}

// llamaEngineVersion chooses the version recorded for a llama.cpp run. A
// managed or version-named install directory (for example
// lib/b13368/linux-amd64-cpu) wins over the compile-time pin, so a library
// with its own build tag in the path is named accurately; otherwise the pin
// the binding verified against is used.
func llamaEngineVersion(library string) string {
	if strings.TrimSpace(library) == "" {
		return llama.LlamaCPPVersion
	}
	dir := filepath.Clean(library)
	if info, err := os.Stat(dir); err == nil && !info.IsDir() {
		dir = filepath.Dir(dir)
	}
	for range 3 {
		base := filepath.Base(dir)
		if isVersionTag(base) {
			return base
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			break
		}
		dir = parent
	}
	return llama.LlamaCPPVersion
}

// isVersionTag reports whether s looks like a release/build tag such as
// b13368 or v1.2.0. Only simple numeric/b-labeled tags are accepted so
// ordinary path components are not mistaken for a version.
func isVersionTag(s string) bool {
	if s == "" || (s[0] != 'b' && s[0] != 'v') {
		return false
	}
	rest := s[1:]
	if rest == "" {
		return false
	}
	digits := 0
	for _, r := range rest {
		switch {
		case r >= '0' && r <= '9':
			digits++
		case r == '.':
		default:
			return false
		}
	}
	return digits > 0
}

// GoInferVersion returns the GoInfer module version compiled into this binary,
// or empty when build information does not carry it (for example a workspace
// build without module metadata or a local replace directive that points at
// unreleased source).
func GoInferVersion() string {
	if bi, ok := debug.ReadBuildInfo(); ok {
		return goInferVersionFrom(bi)
	}
	return ""
}

// goInferVersionFrom reads the GoInfer dependency version from build info. A
// replaced module only reports its replacement version when that version is
// known; a local filesystem replace yields empty so unreleased code is not
// mislabeled as the released dependency version.
func goInferVersionFrom(bi *debug.BuildInfo) string {
	if bi == nil {
		return ""
	}
	for _, dep := range bi.Deps {
		if dep.Path != "github.com/townsendmerino/goinfer" {
			continue
		}
		if dep.Replace != nil {
			if dep.Replace.Version != "" && dep.Replace.Version != "(devel)" {
				return dep.Replace.Version
			}
			return ""
		}
		if dep.Version == "" || dep.Version == "(devel)" {
			return ""
		}
		return dep.Version
	}
	return ""
}
