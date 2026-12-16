// Command e2e runs one end-to-end smoke matrix across the features Tingly
// Infer gained per-feature tests for: chat (streaming and not), constrained
// tool calls, thinking budgets, replicas with cache routing, LoRA selection,
// KV quantisation, batch, embeddings, vision, audio, image generation,
// img2img, /metrics, /debug/requests, the CLI serve/drain lifecycle and the
// validate/pull operator commands.
//
// Every step is self-contained and selectable with -only. A step whose
// weights, projector or native library is missing is skipped with the missing
// path in its reason, so the matrix is cheap to run on any host.
package main

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"io"
	"math"
	"mime/multipart"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"go.yaml.in/yaml/v3"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/runtime"
)

const (
	statusPass = "PASS"
	statusSkip = "SKIP"
	statusFail = "FAIL"
)

type role struct {
	Env     string `yaml:"env"`
	Default string `yaml:"default"`
}

type config struct {
	APIVersion   string          `yaml:"apiVersion"`
	Kind         string          `yaml:"kind"`
	Context      int             `yaml:"context"`
	MediaContext int             `yaml:"mediaContext"`
	Server       serverConfig    `yaml:"server"`
	Models       map[string]role `yaml:"models"`
	Libraries    map[string]role `yaml:"libraries"`
	Steps        []string        `yaml:"steps"`
}

type serverConfig struct {
	Timeout      time.Duration `yaml:"timeout"`
	DrainTimeout time.Duration `yaml:"drainTimeout"`
	RequestRing  int           `yaml:"requestRing"`
}

func loadConfig(path string) (*config, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	dec := yaml.NewDecoder(bytes.NewReader(data))
	dec.KnownFields(true)
	var c config
	if err := dec.Decode(&c); err != nil {
		return nil, fmt.Errorf("parse %s: %w", path, err)
	}
	if c.Context <= 0 {
		c.Context = 512
	}
	if c.MediaContext <= 0 {
		c.MediaContext = 2048
	}
	if c.Server.Timeout <= 0 {
		c.Server.Timeout = 3 * time.Minute
	}
	if c.Server.DrainTimeout <= 0 {
		c.Server.DrainTimeout = 30 * time.Second
	}
	return &c, nil
}

type step struct {
	name  string
	group string
	desc  string
	run   func(*env) error
}

func steps() []step {
	return []step{
		{"chat", "text", "non-streaming chat over /v1/chat/completions", (*env).stepChat},
		{"chat-stream", "text", "SSE streaming chat ending in [DONE]", (*env).stepChatStream},
		{"tools", "text", "required tool call constrained by grammar", (*env).stepTools},
		{"thinking", "text", "Qwen3 thinking budget and thinking blocks", (*env).stepThinking},
		{"replicas", "text", "two replicas with prefix cache routing", (*env).stepReplicas},
		{"batch", "text", "/v1/batches keeps input order and usage", (*env).stepBatch},
		{"lora", "llama", "LoRA base/adapter/scale-0 selection", (*env).stepLoRA},
		{"kv", "llama", "q8_0 KV cache type and generation", (*env).stepKV},
		{"embeddings", "llama", "bge embeddings, normalisation and order", (*env).stepEmbeddings},
		{"vision", "llama", "SmolVLM image input over OpenAI content", (*env).stepVision},
		{"audio", "llama", "LFM2-Audio wav input over input_audio", (*env).stepAudio},
		{"image", "image", "SD-Turbo /v1/images/generations", (*env).stepImage},
		{"img2img", "image", "SD-Turbo /v1/images/edits with init image", (*env).stepImg2Img},
		{"metrics", "observe", "/metrics Prometheus text parses", (*env).stepMetrics},
		{"requests", "observe", "/debug/requests records without prompt text", (*env).stepRequests},
		{"serve", "cli", "binary serves an InferenceService YAML and exits cleanly", (*env).stepServe},
		{"drain", "cli", "SIGTERM drains an in-flight stream and refuses new work", (*env).stepDrain},
		{"validate", "cli", "validate accepts a real multi-model service file", (*env).stepValidate},
		{"pull", "cli", "pull --dry-run prints a plan without network or writes", (*env).stepPull},
	}
}

type result struct {
	name, group, desc string
	status            string
	dur               time.Duration
	detail            string
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "e2e:", err)
		os.Exit(2)
	}
}

func run() error {
	configPath := flag.String("config", "script/e2e/e2e.yaml", "smoke matrix config")
	root := flag.String("root", ".", "repository root")
	only := flag.String("only", "", "comma-separated step names (default: config steps or all)")
	list := flag.Bool("list", false, "print step names, groups and descriptions")
	out := flag.String("out", "", "directory for generated images (default: a temp directory)")
	binding := flag.String("llama-binding", "", "run llama.cpp-backed steps on this binding: yzma or own (default: GoInfer CPU for text)")
	flag.Parse()
	if *binding != "" && *binding != "yzma" && *binding != "own" {
		return fmt.Errorf("unknown -llama-binding %q (want yzma or own)", *binding)
	}

	rootPath, err := filepath.Abs(*root)
	if err != nil {
		return err
	}
	if !filepath.IsAbs(*configPath) {
		*configPath = filepath.Join(rootPath, *configPath)
	}
	cfg, err := loadConfig(*configPath)
	if err != nil {
		return err
	}
	registry := steps()
	if *list {
		printList(registry)
		return nil
	}
	selected, err := selectSteps(registry, *only, cfg.Steps)
	if err != nil {
		return err
	}
	if len(selected) == 0 {
		return errors.New("no steps selected")
	}

	tmp, err := os.MkdirTemp("", "tingly-infer-e2e-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)
	images := *out
	if images == "" {
		images = filepath.Join(tmp, "images")
	}
	if err := os.MkdirAll(images, 0o755); err != nil {
		return err
	}
	e := &env{
		cfg: cfg, root: rootPath, tmp: tmp, outDir: images,
		baseCtx: context.Background(),
		client:  &http.Client{},
		binding: *binding,
	}
	defer e.close()

	fmt.Printf("e2e smoke matrix: %d step(s), config %s\n", len(selected), *configPath)
	fmt.Printf("  root=%s\n", rootPath)
	e.printSources()
	results := make([]result, 0, len(selected))
	started := time.Now()
	for i, s := range selected {
		fmt.Printf("[%2d/%2d] %-12s ", i+1, len(selected), s.name)
		res := runStep(e, s)
		results = append(results, res)
		fmt.Printf("%-6s %s\n", res.status, truncate(res.detail, 100))
	}
	total := time.Since(started)
	printTable(results, total)
	if fails := countStatus(results, statusFail); fails > 0 {
		return fmt.Errorf("%d step(s) failed", fails)
	}
	return nil
}

func selectSteps(registry []step, only string, defaults []string) ([]step, error) {
	want := map[string]bool{}
	raw := only
	if strings.TrimSpace(raw) == "" && len(defaults) > 0 {
		raw = strings.Join(defaults, ",")
	}
	if strings.TrimSpace(raw) != "" {
		known := make(map[string]bool, len(registry))
		for _, s := range registry {
			known[s.name] = true
		}
		for _, name := range strings.Split(raw, ",") {
			name = strings.TrimSpace(name)
			if name == "" {
				continue
			}
			if !known[name] {
				return nil, fmt.Errorf("unknown step %q (see --list)", name)
			}
			want[name] = true
		}
	}
	out := make([]step, 0, len(registry))
	for _, s := range registry {
		if len(want) == 0 || want[s.name] {
			out = append(out, s)
		}
	}
	return out, nil
}

func printList(registry []step) {
	fmt.Printf("%-12s %-9s %s\n", "NAME", "GROUP", "DESCRIPTION")
	for _, s := range registry {
		fmt.Printf("%-12s %-9s %s\n", s.name, s.group, s.desc)
	}
}

func runStep(e *env, s step) result {
	res := result{name: s.name, group: s.group, desc: s.desc}
	start := time.Now()
	ctx, cancel := context.WithTimeout(e.baseCtx, 4*time.Minute)
	e.ctx = ctx
	e.note = ""
	err := s.run(e)
	cancel()
	res.dur = time.Since(start).Round(time.Millisecond)
	switch {
	case err == nil:
		res.status, res.detail = statusPass, e.note
	case isSkip(err):
		res.status, res.detail = statusSkip, skipReason(err)
	default:
		res.status, res.detail = statusFail, err.Error()
	}
	return res
}

func printTable(results []result, total time.Duration) {
	fmt.Println()
	fmt.Printf("%-12s %-6s %-9s %s\n", "STEP", "RESULT", "TIME", "DETAIL")
	for _, r := range results {
		fmt.Printf("%-12s %-6s %-9s %s\n", r.name, r.status, r.dur, truncate(r.detail, 110))
	}
	pass, skip, fail := countStatus(results, statusPass), countStatus(results, statusSkip), countStatus(results, statusFail)
	fmt.Printf("\n%d step(s): %d pass, %d skip, %d fail in %s\n", len(results), pass, skip, fail, total.Round(time.Millisecond))
}

func countStatus(results []result, want string) int {
	n := 0
	for _, r := range results {
		if r.status == want {
			n++
		}
	}
	return n
}

// skipError marks a step as skipped, not failed.
type skipError struct{ reason string }

func (e *skipError) Error() string { return "skip: " + e.reason }

func skipf(format string, args ...any) error { return &skipError{fmt.Sprintf(format, args...)} }

func isSkip(err error) (ok bool) { var s *skipError; return errors.As(err, &s) }

func skipReason(err error) string {
	var s *skipError
	if errors.As(err, &s) {
		return s.reason
	}
	return err.Error()
}

type env struct {
	cfg     *config
	root    string
	tmp     string
	outDir  string
	baseCtx context.Context
	ctx     context.Context
	client  *http.Client
	note    string
	// binding, when set, moves the text chat steps from GoInfer to llama.cpp
	// and selects the binding for the llama-only steps. Default behaviour is
	// unchanged.
	binding string

	mu      sync.Mutex
	bin     string
	imgOnce sync.Once
	imgProc *serverProc
	imgErr  error
	basePNG []byte
}

func (e *env) setNote(format string, args ...any) { e.note = fmt.Sprintf(format, args...) }

func (e *env) close() {
	e.mu.Lock()
	proc := e.imgProc
	e.imgProc = nil
	e.mu.Unlock()
	if proc != nil {
		_, _ = proc.stop(30 * time.Second)
	}
}

// ---------------------------------------------------------------------------
// path and library resolution

func (e *env) modelRole(name string) (path, source string, ok bool) {
	r, ok := e.cfg.Models[name]
	if !ok {
		return "", "", false
	}
	if v := strings.TrimSpace(os.Getenv(r.Env)); v != "" {
		if !filepath.IsAbs(v) {
			v = filepath.Join(e.root, v)
		}
		return v, "$" + r.Env, true
	}
	if r.Default == "" {
		return "", "", false
	}
	return filepath.Join(e.root, r.Default), r.Default, true
}

func (e *env) libRole(name string) (path, source string, ok bool) {
	r, ok := e.cfg.Libraries[name]
	if !ok {
		return "", "", false
	}
	if v := strings.TrimSpace(os.Getenv(r.Env)); v != "" {
		if !filepath.IsAbs(v) {
			v = filepath.Join(e.root, v)
		}
		return v, "$" + r.Env, true
	}
	if r.Default == "" {
		return "", "", false
	}
	return filepath.Join(e.root, r.Default), r.Default, true
}

func (e *env) printSources() {
	names := make([]string, 0, len(e.cfg.Models))
	for name := range e.cfg.Models {
		names = append(names, name)
	}
	sort.Strings(names)
	var parts []string
	for _, name := range names {
		p, src, ok := e.modelRole(name)
		if !ok {
			continue
		}
		state := "missing"
		if fi, err := os.Stat(p); err == nil && fi.Mode().IsRegular() {
			state = "ok"
		}
		parts = append(parts, fmt.Sprintf("%s=%s (%s)", name, state, src))
	}
	fmt.Printf("  models: %s\n", strings.Join(parts, ", "))
	for _, name := range []string{"llama", "sd"} {
		p, src, ok := e.libRole(name)
		if !ok {
			continue
		}
		state := "missing"
		if _, err := libraryFile(p, "libllama*", "libstable-diffusion*"); err == nil {
			state = "ok"
		}
		fmt.Printf("  %-7s=%s (%s)\n", name, state, src)
	}
}

func (e *env) weights(name string) (string, error) {
	p, source, ok := e.modelRole(name)
	r := e.cfg.Models[name]
	if !ok {
		return "", skipf("model role %q has neither an environment variable nor a default path", name)
	}
	fi, err := os.Stat(p)
	if err != nil || !fi.Mode().IsRegular() {
		if r.Env != "" {
			return "", skipf("missing %s weights (%s); set %s", name, source, r.Env)
		}
		return "", skipf("missing %s weights (%s); place the file there", name, source)
	}
	return p, nil
}

func (e *env) llama() (string, error) {
	p, source, ok := e.libRole("llama")
	if !ok {
		return "", skipf("llama.cpp library is not configured; set YZMA_LIB")
	}
	path, err := libraryFile(p, "libllama*")
	if err != nil {
		return "", skipf("missing llama.cpp library at %s (%s); run task llama:fetch or set YZMA_LIB", p, source)
	}
	return filepath.Dir(path), nil
}

// textInstance is the part of Runtime and CPU the text steps use.
type textInstance interface {
	ID() string
	Capabilities() runtime.Capabilities
	Chat(context.Context, []contracts.Message, contracts.ChatOptions, func(string) error) (contracts.Result, error)
	Close() error
	Handler() http.Handler
}

// openText loads a text checkpoint through GoInfer, or through llama.cpp with
// the selected binding when -llama-binding was passed.
func (e *env) openText(path string) (textInstance, error) {
	opts := runtime.CPUOptions{Context: e.cfg.Context}
	if e.binding == "" {
		return runtime.OpenCPUWithOptions(path, opts)
	}
	lib, err := e.llama()
	if err != nil {
		return nil, err
	}
	opts.Backend, opts.Library, opts.LlamaBinding = "llama", lib, e.binding
	return runtime.Open(path, opts)
}

func (e *env) sdlib() (string, error) {
	p, source, ok := e.libRole("sd")
	if !ok {
		return "", skipf("stable-diffusion.cpp library is not configured; set TINGLY_SD_LIB")
	}
	path, err := libraryFile(p, "libstable-diffusion*")
	if err != nil {
		return "", skipf("missing stable-diffusion.cpp library at %s (%s); run task sdcpp:fetch or set TINGLY_SD_LIB", p, source)
	}
	return filepath.Dir(path), nil
}

// libraryFile accepts either the library directory or the library file itself
// and returns the matching library file.
func libraryFile(p string, patterns ...string) (string, error) {
	fi, err := os.Stat(p)
	if err != nil {
		return "", err
	}
	if fi.Mode().IsRegular() {
		return p, nil
	}
	for _, pattern := range patterns {
		matches, _ := filepath.Glob(filepath.Join(p, pattern))
		if len(matches) > 0 {
			return matches[0], nil
		}
	}
	return "", os.ErrNotExist
}

// ---------------------------------------------------------------------------
// HTTP helpers

func (e *env) newServer(h http.Handler) *httptest.Server { return httptest.NewServer(h) }

func (e *env) get(url string) (int, []byte, http.Header, error) {
	req, err := http.NewRequestWithContext(e.ctx, http.MethodGet, url, nil)
	if err != nil {
		return 0, nil, nil, err
	}
	return e.do(req)
}

func (e *env) post(url string, body any) (int, []byte, http.Header, error) {
	data, err := json.Marshal(body)
	if err != nil {
		return 0, nil, nil, err
	}
	req, err := http.NewRequestWithContext(e.ctx, http.MethodPost, url, bytes.NewReader(data))
	if err != nil {
		return 0, nil, nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	return e.do(req)
}

func (e *env) do(req *http.Request) (int, []byte, http.Header, error) {
	resp, err := e.client.Do(req)
	if err != nil {
		return 0, nil, nil, err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	if err != nil {
		return resp.StatusCode, nil, resp.Header, err
	}
	return resp.StatusCode, data, resp.Header, nil
}

func wantOK(what string, code int, body []byte) error {
	if code == http.StatusOK {
		return nil
	}
	return fmt.Errorf("%s: status %d: %s", what, code, truncate(string(body), 300))
}

type chatResponse struct {
	Choices []struct {
		FinishReason string `json:"finish_reason"`
		Message      struct {
			Content   string `json:"content"`
			ToolCalls []struct {
				ID       string `json:"id"`
				Type     string `json:"type"`
				Function struct {
					Name      string `json:"name"`
					Arguments string `json:"arguments"`
				} `json:"function"`
			} `json:"tool_calls"`
		} `json:"message"`
	} `json:"choices"`
	Usage struct {
		PromptTokens     int `json:"prompt_tokens"`
		CompletionTokens int `json:"completion_tokens"`
	} `json:"usage"`
}

func decodeChat(body []byte) (chatResponse, error) {
	var out chatResponse
	if err := json.Unmarshal(body, &out); err != nil {
		return out, fmt.Errorf("decode chat: %v: %s", err, truncate(string(body), 300))
	}
	if len(out.Choices) != 1 {
		return out, fmt.Errorf("expected one choice: %s", truncate(string(body), 300))
	}
	return out, nil
}

type sseStats struct {
	Frames int
	Text   strings.Builder
	Done   bool
	Finish string
}

// readSSE consumes data frames until [DONE]. It returns on EOF too, leaving
// Done false, so a truncated drain can be distinguished from a finished one.
func readSSE(r io.Reader) (sseStats, error) {
	var out sseStats
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 0, 64<<10), 1<<20)
	for sc.Scan() {
		line := strings.TrimRight(sc.Text(), "\r")
		data, ok := strings.CutPrefix(line, "data: ")
		if !ok {
			continue
		}
		if data == "[DONE]" {
			out.Done = true
			return out, nil
		}
		var frame struct {
			Choices []struct {
				Delta struct {
					Content string `json:"content"`
				} `json:"delta"`
				FinishReason *string `json:"finish_reason"`
			} `json:"choices"`
		}
		if err := json.Unmarshal([]byte(data), &frame); err != nil {
			return out, fmt.Errorf("decode SSE frame: %v: %s", err, truncate(data, 200))
		}
		if len(frame.Choices) == 0 {
			continue
		}
		out.Frames++
		out.Text.WriteString(frame.Choices[0].Delta.Content)
		if fr := frame.Choices[0].FinishReason; fr != nil && *fr != "" {
			out.Finish = *fr
		}
	}
	if err := sc.Err(); err != nil {
		return out, err
	}
	return out, nil
}

func truncate(s string, n int) string {
	s = strings.ReplaceAll(s, "\n", " ")
	if len(s) <= n {
		return s
	}
	return s[:n] + "…"
}

// ---------------------------------------------------------------------------
// chat steps

const (
	systemPrompt = "You are a concise assistant. Answer in one short sentence."
)

func (e *env) stepChat() error {
	path, err := e.weights("qwen")
	if err != nil {
		return err
	}
	m, err := e.openText(path)
	if err != nil {
		return fmt.Errorf("load qwen: %w", err)
	}
	defer m.Close()
	srv := e.newServer(m.Handler())
	defer srv.Close()

	code, body, _, err := e.get(srv.URL + "/v1/models")
	if err != nil {
		return err
	}
	if err := wantOK("GET /v1/models", code, body); err != nil {
		return err
	}
	if !bytes.Contains(body, []byte(`"chat":true`)) {
		return fmt.Errorf("/v1/models does not advertise chat: %s", truncate(string(body), 300))
	}
	code, body, _, err = e.post(srv.URL+"/v1/chat/completions", map[string]any{
		"model": m.ID(), "max_tokens": 24, "temperature": 0,
		"messages": []any{map[string]any{"role": "system", "content": systemPrompt}, map[string]any{"role": "user", "content": "Name the capital of France."}},
	})
	if err != nil {
		return err
	}
	if err := wantOK("POST /v1/chat/completions", code, body); err != nil {
		return err
	}
	out, err := decodeChat(body)
	if err != nil {
		return err
	}
	msg := out.Choices[0].Message
	if strings.TrimSpace(msg.Content) == "" || out.Usage.PromptTokens <= 0 || out.Usage.CompletionTokens <= 0 {
		return fmt.Errorf("empty answer or usage: %s", truncate(string(body), 400))
	}
	if fr := out.Choices[0].FinishReason; fr != "stop" && fr != "length" {
		return fmt.Errorf("unexpected finish_reason %q", fr)
	}
	e.setNote("%d prompt, %d completion tokens", out.Usage.PromptTokens, out.Usage.CompletionTokens)
	return nil
}

func (e *env) stepChatStream() error {
	path, err := e.weights("qwen")
	if err != nil {
		return err
	}
	m, err := e.openText(path)
	if err != nil {
		return fmt.Errorf("load qwen: %w", err)
	}
	defer m.Close()
	srv := e.newServer(m.Handler())
	defer srv.Close()

	data, err := json.Marshal(map[string]any{
		"model": m.ID(), "stream": true, "max_tokens": 16, "temperature": 0,
		"messages": []any{map[string]any{"role": "user", "content": "Count from one to five."}},
	})
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(e.ctx, http.MethodPost, srv.URL+"/v1/chat/completions", bytes.NewReader(data))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := e.client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 4<<10))
		return fmt.Errorf("stream status %d: %s", resp.StatusCode, truncate(string(body), 300))
	}
	stats, err := readSSE(resp.Body)
	if err != nil {
		return err
	}
	if !stats.Done {
		return errors.New("stream ended without [DONE]")
	}
	if stats.Frames < 2 || stats.Finish == "" || stats.Text.Len() == 0 {
		return fmt.Errorf("thin stream: %d frames, finish %q, %d bytes", stats.Frames, stats.Finish, stats.Text.Len())
	}
	e.setNote("%d frames, finish=%s", stats.Frames, stats.Finish)
	return nil
}

const weatherTools = `[{"type":"function","function":{"name":"get_weather","description":"Get current weather in a city.","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]`

func (e *env) stepTools() error {
	path, err := e.weights("qwen")
	if err != nil {
		return err
	}
	m, err := e.openText(path)
	if err != nil {
		return fmt.Errorf("load qwen: %w", err)
	}
	defer m.Close()
	srv := e.newServer(m.Handler())
	defer srv.Close()

	code, body, _, err := e.post(srv.URL+"/v1/chat/completions", map[string]any{
		"model": m.ID(), "max_tokens": 80, "temperature": 0,
		"tools":       json.RawMessage(weatherTools),
		"tool_choice": "required",
		"messages":    []any{map[string]any{"role": "user", "content": "Call get_weather with city Paris. Use the tool."}},
	})
	if err != nil {
		return err
	}
	if err := wantOK("tool call", code, body); err != nil {
		return err
	}
	out, err := decodeChat(body)
	if err != nil {
		return err
	}
	if out.Choices[0].FinishReason != "tool_calls" {
		return fmt.Errorf("finish_reason %q, want tool_calls: %s", out.Choices[0].FinishReason, truncate(string(body), 300))
	}
	calls := out.Choices[0].Message.ToolCalls
	if len(calls) != 1 || calls[0].Function.Name != "get_weather" || calls[0].ID == "" {
		return fmt.Errorf("tool calls: %s", truncate(string(body), 300))
	}
	var args struct {
		City string `json:"city"`
	}
	if err := json.Unmarshal([]byte(calls[0].Function.Arguments), &args); err != nil || args.City != "Paris" {
		return fmt.Errorf("arguments %q: %v", calls[0].Function.Arguments, err)
	}
	e.setNote("get_weather(%s)", args.City)
	return nil
}

func (e *env) stepThinking() error {
	path, err := e.weights("qwen3")
	if err != nil {
		return err
	}
	m, err := e.openText(path)
	if err != nil {
		return fmt.Errorf("load qwen3: %w", err)
	}
	defer m.Close()
	if !m.Capabilities().Thinking {
		return skipf("%s has no thinking mode", m.ID())
	}
	msgs := []contracts.Message{{Role: "user", Blocks: []contracts.Block{{Type: contracts.BlockText, Text: "只回答数字：1+1等于几？"}}}}
	const budget = 8
	budgeted, err := m.Chat(e.ctx, msgs, contracts.ChatOptions{MaxTokens: 200, EnableThinking: true, ThinkingBudget: budget}, nil)
	if err != nil {
		return fmt.Errorf("budgeted thinking: %w", err)
	}
	bt := thinkingText(budgeted)
	if bt == "" {
		return fmt.Errorf("no thinking block: %+v", budgeted.Blocks)
	}
	switch budgeted.StopReason {
	case contracts.StopEndTurn, contracts.StopMaxTokens:
	default:
		return fmt.Errorf("unexpected stop reason %q", budgeted.StopReason)
	}
	free, err := m.Chat(e.ctx, msgs, contracts.ChatOptions{MaxTokens: 96, EnableThinking: true}, nil)
	if err != nil {
		return fmt.Errorf("unbudgeted thinking: %w", err)
	}
	ft := thinkingText(free)
	if len([]rune(ft)) <= len([]rune(bt)) {
		return fmt.Errorf("budget did not shorten reasoning: budgeted %d runes, free %d", len([]rune(bt)), len([]rune(ft)))
	}
	e.setNote("budget %d: %d completion tokens, free %d", budget, budgeted.CompletionTokens, free.CompletionTokens)
	return nil
}

func thinkingText(r contracts.Result) string {
	var b strings.Builder
	for _, block := range r.Blocks {
		if block.Type == contracts.BlockThinking {
			b.WriteString(block.Thinking)
		}
	}
	return b.String()
}

func (e *env) stepReplicas() error {
	path, err := e.weights("qwen")
	if err != nil {
		return err
	}
	opts := runtime.CPUOptions{Context: e.cfg.Context, PrefixSlots: 2, Parallel: 1}
	if e.binding != "" {
		lib, err := e.llama()
		if err != nil {
			return err
		}
		opts.Backend, opts.Library, opts.LlamaBinding = "llama", lib, e.binding
	}
	m, err := runtime.NewManager([]runtime.ModelConfig{{
		ID:        "e2e-replicas",
		Path:      path,
		Options:   opts,
		Replicas:  []runtime.Replica{{}, {}},
		KeepAlive: time.Minute,
	}}, 0)
	if err != nil {
		return fmt.Errorf("new replica manager: %w", err)
	}
	defer m.Close()
	id := "e2e-replicas"
	// A long stable prefix makes KV reuse worth routing to.
	prefix := strings.Repeat("The shared policy line says to be brief and factual. ", 6)
	msgs := []contracts.Message{{Role: "system", Content: prefix}, {Role: "user", Content: "Name one primary color."}}
	opt := contracts.ChatOptions{MaxTokens: 8, Temperature: 0, Prefix: cache.PrefixKey{Scope: "e2e-replicas"}}
	first, err := m.Chat(e.ctx, id, msgs, opt, nil)
	if err != nil {
		return fmt.Errorf("cold replica chat: %w", err)
	}
	if first.CachedTokens != 0 {
		return fmt.Errorf("cold request reused %d tokens", first.CachedTokens)
	}
	warm, err := m.Chat(e.ctx, id, msgs, opt, nil)
	if err != nil {
		return fmt.Errorf("warm replica chat: %w", err)
	}
	if warm.CachedTokens == 0 {
		return fmt.Errorf("second request reused no prefix tokens (prompt %d): %+v", warm.PromptTokens, warm)
	}
	st := m.Status()[id]
	if len(st.Replicas) != 2 {
		return fmt.Errorf("status reports %d replicas, want 2", len(st.Replicas))
	}
	var hits uint64
	for _, r := range st.Replicas {
		if r.Route != nil {
			hits += r.Route.CacheHits
		}
	}
	if hits == 0 {
		return fmt.Errorf("no cache-hit route decisions: %+v", st.Replicas)
	}
	e.setNote("2 replicas, %d cached tokens, %d cache-hit routes", warm.CachedTokens, hits)
	return nil
}

type batchResponseItem struct {
	ID           string         `json:"id"`
	Index        int            `json:"index"`
	Content      string         `json:"content"`
	FinishReason string         `json:"finish_reason"`
	Error        string         `json:"error"`
	Usage        map[string]any `json:"usage"`
}

func (e *env) stepBatch() error {
	path, err := e.weights("qwen")
	if err != nil {
		return err
	}
	m, err := e.openText(path)
	if err != nil {
		return fmt.Errorf("load qwen: %w", err)
	}
	defer m.Close()
	srv := e.newServer(m.Handler())
	defer srv.Close()

	reqs := []any{}
	inputs := []string{"Say hello.", "Name a fruit.", "Name a color.", "Say goodbye."}
	for i, text := range inputs {
		reqs = append(reqs, map[string]any{
			"id": fmt.Sprintf("i%d", i), "max_tokens": 8, "temperature": 0,
			"messages": []any{map[string]any{"role": "user", "content": text}},
		})
	}
	code, body, _, err := e.post(srv.URL+"/v1/batches", map[string]any{"model": m.ID(), "requests": reqs})
	if err != nil {
		return err
	}
	if err := wantOK("POST /v1/batches", code, body); err != nil {
		return err
	}
	var out struct {
		Object   string              `json:"object"`
		Model    string              `json:"model"`
		Requests []batchResponseItem `json:"requests"`
	}
	if err := json.Unmarshal(body, &out); err != nil {
		return fmt.Errorf("decode batch: %v: %s", err, truncate(string(body), 300))
	}
	if out.Object != "batch" || out.Model != m.ID() || len(out.Requests) != len(inputs) {
		return fmt.Errorf("batch envelope: %s", truncate(string(body), 300))
	}
	for i, item := range out.Requests {
		if item.ID != fmt.Sprintf("i%d", i) || item.Index != i || item.Error != "" || strings.TrimSpace(item.Content) == "" || item.Usage == nil {
			return fmt.Errorf("batch item %d: %+v", i, item)
		}
	}
	e.setNote("%d ordered items", len(out.Requests))
	return nil
}

// ---------------------------------------------------------------------------
// llama-only steps

func (e *env) stepLoRA() error {
	qwen, err := e.weights("qwen")
	if err != nil {
		return err
	}
	lora, err := e.weights("lora")
	if err != nil {
		return skipf("missing LoRA adapter: %v", skipReason(err))
	}
	lib, err := e.llama()
	if err != nil {
		return err
	}
	data, err := os.ReadFile(lora)
	if err != nil {
		return err
	}
	adapter := backend.LoRA{Name: "astro", Path: lora, SHA256: fmt.Sprintf("%x", sha256.Sum256(data))}
	m, err := runtime.Open(qwen, runtime.CPUOptions{Backend: "llama", Library: lib, LlamaBinding: e.binding, Context: e.cfg.Context, Adapters: []backend.LoRA{adapter}})
	if err != nil {
		return fmt.Errorf("load qwen+LoRA: %w", err)
	}
	defer m.Close()
	ask := func(name string, scale float32) (contracts.Result, error) {
		return m.Chat(e.ctx, []contracts.Message{{Role: "user", Content: "Who are you? Answer in one sentence."}},
			contracts.ChatOptions{MaxTokens: 24, Temperature: 0, Adapter: name, AdapterScale: scale}, nil)
	}
	base, err := ask("", 0)
	if err != nil {
		return fmt.Errorf("base chat: %w", err)
	}
	adapted, err := ask("astro", 1)
	if err != nil {
		return fmt.Errorf("adapter chat: %w", err)
	}
	zero, err := ask("astro", 0)
	if err != nil {
		return fmt.Errorf("scale-zero chat: %w", err)
	}
	if base.Text == "" || adapted.Text == "" {
		return errors.New("empty LoRA output")
	}
	if adapted.Text == base.Text {
		return errors.New("adapter did not change greedy output")
	}
	if zero.Text != base.Text || zero.CompletionTokens != base.CompletionTokens {
		return fmt.Errorf("scale 0 differs from base: base=%q zero=%q", base.Text, zero.Text)
	}
	if _, err := ask("missing", 1); !errors.Is(err, runtime.ErrUnsupported) {
		return fmt.Errorf("unknown adapter: %v", err)
	}
	st := m.Status()
	if len(st.Adapters) != 1 || st.Adapters[0].Name != "astro" || st.Adapters[0].State != "loaded" {
		return fmt.Errorf("adapter status: %+v", st.Adapters)
	}
	e.setNote("adapted text differs from base (%d tokens)", adapted.CompletionTokens)
	return nil
}

func (e *env) stepKV() error {
	path, err := e.weights("qwen")
	if err != nil {
		return err
	}
	lib, err := e.llama()
	if err != nil {
		return err
	}
	m, err := runtime.Open(path, runtime.CPUOptions{Backend: "llama", Library: lib, LlamaBinding: e.binding, Context: e.cfg.Context, KVType: "q8_0"})
	if err != nil {
		return fmt.Errorf("load qwen with q8_0 KV: %w", err)
	}
	defer m.Close()
	res, err := m.Chat(e.ctx, []contracts.Message{{Role: "user", Content: "Name one planet."}},
		contracts.ChatOptions{MaxTokens: 16, Temperature: 0}, nil)
	if err != nil {
		return err
	}
	st := m.Status()
	if st.KV == nil || st.KV.Type != "q8_0" || st.KV.BytesPerToken == 0 || st.KV.Slots < 1 {
		return fmt.Errorf("KV status: %+v", st.KV)
	}
	if res.CompletionTokens <= 0 || res.Text == "" {
		return fmt.Errorf("no output: %+v", res)
	}
	e.setNote("kv=%s %d B/token, %d completion tokens", st.KV.Type, st.KV.BytesPerToken, res.CompletionTokens)
	return nil
}

func (e *env) stepEmbeddings() error {
	path, err := e.weights("embed")
	if err != nil {
		return err
	}
	lib, err := e.llama()
	if err != nil {
		return err
	}
	m, err := runtime.Open(path, runtime.CPUOptions{Backend: "llama", Library: lib, LlamaBinding: e.binding, Context: e.cfg.Context})
	if err != nil {
		return fmt.Errorf("load embedding model: %w", err)
	}
	defer m.Close()
	info := m.ModelInfo()
	if info.EmbeddingDim <= 0 || info.Pooling == "" {
		return fmt.Errorf("not an embedding model: dim=%d pooling=%q", info.EmbeddingDim, info.Pooling)
	}
	srv := e.newServer(m.Handler())
	defer srv.Close()
	texts := []string{
		"A man is playing a guitar.",
		"A person performs music on a guitar.",
		"The stock market fell sharply on Tuesday.",
	}
	code, body, _, err := e.post(srv.URL+"/v1/embeddings", map[string]any{"model": m.ID(), "input": texts})
	if err != nil {
		return err
	}
	if err := wantOK("POST /v1/embeddings", code, body); err != nil {
		return err
	}
	var out struct {
		Data []struct {
			Index     int       `json:"index"`
			Embedding []float32 `json:"embedding"`
		} `json:"data"`
		Usage struct {
			PromptTokens int `json:"prompt_tokens"`
			TotalTokens  int `json:"total_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(body, &out); err != nil {
		return fmt.Errorf("decode embeddings: %v: %s", err, truncate(string(body), 300))
	}
	if len(out.Data) != len(texts) || out.Usage.PromptTokens < len(texts) {
		return fmt.Errorf("embedding shape: %s", truncate(string(body), 300))
	}
	for i, item := range out.Data {
		if item.Index != i || len(item.Embedding) != info.EmbeddingDim {
			return fmt.Errorf("vector %d: index %d width %d, want %d", i, item.Index, len(item.Embedding), info.EmbeddingDim)
		}
		var norm float64
		for _, v := range item.Embedding {
			norm += float64(v) * float64(v)
		}
		if math.Abs(math.Sqrt(norm)-1) > 1e-3 {
			return fmt.Errorf("vector %d norm %f", i, math.Sqrt(norm))
		}
	}
	close, far := cosine(out.Data[0].Embedding, out.Data[1].Embedding), cosine(out.Data[0].Embedding, out.Data[2].Embedding)
	if close <= far {
		return fmt.Errorf("related %.4f <= unrelated %.4f", close, far)
	}
	e.setNote("dim=%d cos(related)=%.3f cos(unrelated)=%.3f", info.EmbeddingDim, close, far)
	return nil
}

func cosine(a, b []float32) float64 {
	var ab, aa, bb float64
	for i := range a {
		ab += float64(a[i]) * float64(b[i])
		aa += float64(a[i]) * float64(a[i])
		bb += float64(b[i]) * float64(b[i])
	}
	if aa == 0 || bb == 0 {
		return 0
	}
	return ab / math.Sqrt(aa*bb)
}

func (e *env) mediaModel(weightsRole, projectorRole string) (*runtime.Runtime, error) {
	weights, err := e.weights(weightsRole)
	if err != nil {
		return nil, err
	}
	projector, err := e.weights(projectorRole)
	if err != nil {
		return nil, err
	}
	lib, err := e.llama()
	if err != nil {
		return nil, err
	}
	m, err := runtime.Open(weights, runtime.CPUOptions{
		Backend: "llama", Library: lib, LlamaBinding: e.binding, MMProj: projector, Context: e.cfg.MediaContext,
	})
	if err != nil {
		return nil, fmt.Errorf("load %s with projector: %w", weightsRole, err)
	}
	return m, nil
}

func (e *env) stepVision() error {
	m, err := e.mediaModel("vision", "mmproj")
	if err != nil {
		return err
	}
	defer m.Close()
	if !m.Capabilities().Vision || !m.ModelInfo().Vision || m.ModelInfo().Projector.SHA256 == "" {
		return fmt.Errorf("vision not reported: %+v %+v", m.Capabilities(), m.ModelInfo().Projector)
	}
	img := image.NewRGBA(image.Rect(0, 0, 128, 128))
	for y := range 128 {
		for x := range 128 {
			img.Set(x, y, color.RGBA{R: 220, G: 30, B: 30, A: 255})
		}
	}
	var encoded bytes.Buffer
	if err := png.Encode(&encoded, img); err != nil {
		return err
	}
	srv := e.newServer(m.Handler())
	defer srv.Close()
	code, body, _, err := e.post(srv.URL+"/v1/chat/completions", map[string]any{
		"model": m.ID(), "max_tokens": 16, "temperature": 0,
		"messages": []any{map[string]any{"role": "user", "content": []any{
			map[string]any{"type": "text", "text": "What color is this square? Answer with one word."},
			map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64," + base64.StdEncoding.EncodeToString(encoded.Bytes())}},
		}}},
	})
	if err != nil {
		return err
	}
	if err := wantOK("vision chat", code, body); err != nil {
		return err
	}
	out, err := decodeChat(body)
	if err != nil {
		return err
	}
	answer := strings.ToLower(out.Choices[0].Message.Content)
	if !strings.Contains(answer, "red") {
		return fmt.Errorf("expected red, got %q", out.Choices[0].Message.Content)
	}
	e.setNote("answer=%q", strings.TrimSpace(out.Choices[0].Message.Content))
	return nil
}

func (e *env) stepAudio() error {
	m, err := e.mediaModel("audio", "audioMmproj")
	if err != nil {
		return err
	}
	defer m.Close()
	if !m.Capabilities().Audio || !m.ModelInfo().Audio {
		return fmt.Errorf("audio not reported: %+v %+v", m.Capabilities(), m.ModelInfo())
	}
	wav, err := os.ReadFile(filepath.Join(e.root, "internal/runtime/testdata/audio/newspaper-10s.wav"))
	if err != nil {
		return fmt.Errorf("read wav fixture: %w", err)
	}
	srv := e.newServer(m.Handler())
	defer srv.Close()
	code, body, _, err := e.post(srv.URL+"/v1/chat/completions", map[string]any{
		"model": m.ID(), "max_tokens": 32, "temperature": 0,
		"messages": []any{map[string]any{"role": "user", "content": []any{
			map[string]any{"type": "input_audio", "input_audio": map[string]any{"data": base64.StdEncoding.EncodeToString(wav), "format": "wav"}},
			map[string]any{"type": "text", "text": "what is the publisher name of the newspaper?"},
		}}},
	})
	if err != nil {
		return err
	}
	if err := wantOK("audio chat", code, body); err != nil {
		return err
	}
	out, err := decodeChat(body)
	if err != nil {
		return err
	}
	answer := strings.ToLower(out.Choices[0].Message.Content)
	if !strings.Contains(answer, "new york") && !(strings.Contains(answer, "men") && strings.Contains(answer, "walk")) {
		return fmt.Errorf("expected the newspaper publisher, got %q", out.Choices[0].Message.Content)
	}
	e.setNote("answer=%q", strings.TrimSpace(out.Choices[0].Message.Content))
	return nil
}

// ---------------------------------------------------------------------------
// image steps

// imageServer starts the standalone binary with an image model. sd.cpp and
// llama.cpp each bundle a ggml build and refuse to share one process, so the
// image steps must not load sd.cpp next to the chat/media steps; serving the
// image model in a separate process mirrors deployment and keeps both.
func (e *env) imageServer() (*serverProc, error) {
	e.imgOnce.Do(func() {
		proc, err := e.startImageServer()
		e.mu.Lock()
		e.imgProc, e.imgErr = proc, err
		e.mu.Unlock()
	})
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.imgProc, e.imgErr
}

func (e *env) startImageServer() (*serverProc, error) {
	model, err := e.weights("sdModel")
	if err != nil {
		return nil, err
	}
	lib, err := e.sdlib()
	if err != nil {
		return nil, err
	}
	port, err := freePort()
	if err != nil {
		return nil, err
	}
	entry := map[string]any{
		"id": "sd-turbo",
		"image": map[string]any{
			"diffusion": model,
			"library":   lib,
			"threads":   8,
			"defaults": map[string]any{
				"steps": 1, "width": 256, "height": 256, "cfg": 1.0,
				"sampler": "euler_a", "maxCount": 1, "maxWidth": 256, "maxHeight": 256,
			},
		},
		"lifecycle": map[string]any{"preload": false, "keepAlive": "5m"},
	}
	cfgPath, err := e.writeServiceConfig("image", []map[string]any{entry}, port, e.cfg.Server.DrainTimeout, 0, "")
	if err != nil {
		return nil, err
	}
	proc, err := e.startServer(cfgPath, port)
	if err != nil {
		return nil, err
	}
	if err := e.waitImageReady(proc, "sd-turbo", 90*time.Second); err != nil {
		_ = proc.cmd.Process.Kill()
		<-proc.done
		return nil, err
	}
	return proc, nil
}

func (e *env) waitImageReady(p *serverProc, id string, timeout time.Duration) error {
	deadline := time.Now().Add(timeout)
	var last string
	for time.Now().Before(deadline) {
		if done, err := p.exited(); done {
			return fmt.Errorf("image server exited before ready: %v\n%s", err, truncate(p.logs.String(), 600))
		}
		code, body, _, err := e.get(p.base + "/healthz")
		if err == nil && code == http.StatusOK && bytes.Contains(body, []byte(`"`+id+`"`)) {
			return nil
		}
		if err != nil {
			last = err.Error()
		} else {
			last = truncate(string(body), 300)
		}
		time.Sleep(100 * time.Millisecond)
	}
	return fmt.Errorf("image server not ready at %s (%s)\n%s", p.base, last, truncate(p.logs.String(), 600))
}

type imageResult struct {
	Data []struct {
		B64JSON string `json:"b64_json"`
	} `json:"data"`
	Usage struct {
		Images int `json:"images"`
		Steps  int `json:"steps"`
	} `json:"usage"`
}

func decodeImage(tag string, body []byte) ([]byte, imageResult, error) {
	var out imageResult
	if err := json.Unmarshal(body, &out); err != nil {
		return nil, out, fmt.Errorf("decode %s: %v: %s", tag, err, truncate(string(body), 300))
	}
	if len(out.Data) != 1 || out.Data[0].B64JSON == "" {
		return nil, out, fmt.Errorf("%s data: %s", tag, truncate(string(body), 300))
	}
	raw, err := base64.StdEncoding.DecodeString(out.Data[0].B64JSON)
	if err != nil {
		return nil, out, fmt.Errorf("%s base64: %w", tag, err)
	}
	img, err := png.Decode(bytes.NewReader(raw))
	if err != nil {
		return nil, out, fmt.Errorf("%s PNG: %w", tag, err)
	}
	if img.Bounds().Dx() != 256 || img.Bounds().Dy() != 256 {
		return nil, out, fmt.Errorf("%s size %v, want 256x256", tag, img.Bounds())
	}
	return raw, out, nil
}

func (e *env) stepImage() error {
	p, err := e.imageServer()
	if err != nil {
		return err
	}
	const prompt = "a lovely cat sitting on a wooden table, photo"
	code, body, _, err := e.post(p.base+"/v1/images/generations", map[string]any{
		"model": "sd-turbo", "prompt": prompt, "size": "256x256",
		"steps": 1, "cfg_scale": 1, "seed": 42, "response_format": "b64_json",
	})
	if err != nil {
		return err
	}
	if err := wantOK("POST /v1/images/generations", code, body); err != nil {
		return err
	}
	raw, out, err := decodeImage("generation", body)
	if err != nil {
		return err
	}
	if out.Usage.Images != 1 || out.Usage.Steps != 1 {
		return fmt.Errorf("usage: %+v", out.Usage)
	}
	path := filepath.Join(e.outDir, "01-image.png")
	if err := os.WriteFile(path, raw, 0o600); err != nil {
		return err
	}
	e.mu.Lock()
	e.basePNG = raw
	e.mu.Unlock()
	e.setNote("png 256x256, 1 step (%s)", filepath.Base(path))
	return nil
}

func (e *env) stepImg2Img() error {
	p, err := e.imageServer()
	if err != nil {
		return err
	}
	e.mu.Lock()
	init := append([]byte(nil), e.basePNG...)
	e.mu.Unlock()
	if len(init) == 0 {
		img := image.NewRGBA(image.Rect(0, 0, 256, 256))
		for y := range 256 {
			for x := range 256 {
				img.Set(x, y, color.RGBA{R: uint8(x), G: uint8(y), B: 160, A: 255})
			}
		}
		var buf bytes.Buffer
		if err := png.Encode(&buf, img); err != nil {
			return err
		}
		init = buf.Bytes()
	}
	var form bytes.Buffer
	mw := multipart.NewWriter(&form)
	fields := map[string]string{
		"model": "sd-turbo", "prompt": "a red fox in fresh snow, photo", "size": "256x256",
		"steps": "2", "cfg_scale": "1", "seed": "42", "strength": "0.5",
		"sampler": "euler_a", "response_format": "b64_json",
	}
	for _, key := range []string{"model", "prompt", "size", "steps", "cfg_scale", "seed", "strength", "sampler", "response_format"} {
		if err := mw.WriteField(key, fields[key]); err != nil {
			return err
		}
	}
	part, err := mw.CreateFormFile("image", "init.png")
	if err != nil {
		return err
	}
	if _, err := part.Write(init); err != nil {
		return err
	}
	if err := mw.Close(); err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(e.ctx, http.MethodPost, p.base+"/v1/images/edits", bytes.NewReader(form.Bytes()))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", mw.FormDataContentType())
	code, body, _, err := e.do(req)
	if err != nil {
		return err
	}
	if err := wantOK("POST /v1/images/edits", code, body); err != nil {
		return err
	}
	raw, out, err := decodeImage("edit", body)
	if err != nil {
		return err
	}
	if out.Usage.Images != 1 {
		return fmt.Errorf("usage: %+v", out.Usage)
	}
	if bytes.Equal(raw, init) {
		return errors.New("img2img output equals the init image")
	}
	path := filepath.Join(e.outDir, "02-img2img.png")
	if err := os.WriteFile(path, raw, 0o600); err != nil {
		return err
	}
	e.setNote("strength 0.5, 2 steps (%s)", filepath.Base(path))
	return nil
}

// ---------------------------------------------------------------------------
// observability steps

func (e *env) stepMetrics() error {
	path, err := e.weights("qwen")
	if err != nil {
		return err
	}
	observe.EnableRing(e.cfg.Server.RequestRing)
	m, err := runtime.OpenCPUWithOptions(path, runtime.CPUOptions{Context: e.cfg.Context})
	if err != nil {
		return fmt.Errorf("load qwen: %w", err)
	}
	defer m.Close()
	srv := e.newServer(m.Handler())
	defer srv.Close()
	if code, body, _, err := e.post(srv.URL+"/v1/chat/completions", map[string]any{
		"model": m.ID(), "max_tokens": 8, "temperature": 0,
		"messages": []any{map[string]any{"role": "user", "content": "Say hi."}},
	}); err != nil {
		return err
	} else if err := wantOK("chat before metrics", code, body); err != nil {
		return err
	}
	code, body, header, err := e.get(srv.URL + "/metrics")
	if err != nil {
		return err
	}
	if err := wantOK("GET /metrics", code, body); err != nil {
		return err
	}
	if ct := header.Get("Content-Type"); !strings.Contains(ct, "text/plain") {
		return fmt.Errorf("content type %q", ct)
	}
	values, err := parseMetrics(body)
	if err != nil {
		return err
	}
	if values["tingly_infer_requests_total"] <= 0 {
		return fmt.Errorf("missing tingly_infer_requests_total: %s", truncate(string(body), 400))
	}
	e.setNote("%d metric families, requests_total=%g", len(values), values["tingly_infer_requests_total"])
	return nil
}

// parseMetrics keeps the largest sample value per family so labelled counters
// with several outcomes still prove the request counter moved.
func parseMetrics(body []byte) (map[string]float64, error) {
	out := map[string]float64{}
	for _, line := range strings.Split(string(body), "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 2 {
			return nil, fmt.Errorf("malformed metric line %q", line)
		}
		name := fields[0]
		if i := strings.IndexByte(name, '{'); i >= 0 {
			name = name[:i]
		}
		v, err := strconv.ParseFloat(fields[len(fields)-1], 64)
		if err != nil {
			return nil, fmt.Errorf("metric %s value %q: %w", name, fields[len(fields)-1], err)
		}
		if v > out[name] {
			out[name] = v
		}
	}
	if len(out) == 0 {
		return nil, errors.New("no metrics parsed")
	}
	return out, nil
}

func (e *env) stepRequests() error {
	path, err := e.weights("qwen")
	if err != nil {
		return err
	}
	if e.cfg.Server.RequestRing <= 0 {
		return skipf("request ring disabled (server.requestRing=0)")
	}
	observe.EnableRing(e.cfg.Server.RequestRing)
	m, err := runtime.OpenCPUWithOptions(path, runtime.CPUOptions{Context: e.cfg.Context})
	if err != nil {
		return fmt.Errorf("load qwen: %w", err)
	}
	defer m.Close()
	srv := e.newServer(m.Handler())
	defer srv.Close()
	const canary = "RINGCANARY7F3"
	code, body, _, err := e.post(srv.URL+"/v1/chat/completions", map[string]any{
		"model": m.ID(), "max_tokens": 8, "temperature": 0,
		"messages": []any{map[string]any{"role": "user", "content": "Reply with this word only: " + canary}},
	})
	if err != nil {
		return err
	}
	if err := wantOK("chat before ring", code, body); err != nil {
		return err
	}
	code, ringBody, _, err := e.get(srv.URL + "/debug/requests")
	if err != nil {
		return err
	}
	if err := wantOK("GET /debug/requests", code, ringBody); err != nil {
		return err
	}
	var out struct {
		Enabled  bool             `json:"enabled"`
		Capacity int              `json:"capacity"`
		Stored   int              `json:"stored"`
		Requests []map[string]any `json:"requests"`
	}
	if err := json.Unmarshal(ringBody, &out); err != nil {
		return fmt.Errorf("decode ring: %v: %s", err, truncate(string(ringBody), 300))
	}
	if !out.Enabled || out.Capacity < 1 || out.Stored < 1 || len(out.Requests) < 1 {
		return fmt.Errorf("ring not recording: %s", truncate(string(ringBody), 300))
	}
	rec := out.Requests[len(out.Requests)-1]
	if rec["model"] == nil || rec["outcome"] == nil {
		return fmt.Errorf("record missing model/outcome: %v", rec)
	}
	if bytes.Contains(ringBody, []byte(canary)) {
		return errors.New("request ring leaked prompt text")
	}
	e.setNote("%d records, capacity %d", out.Stored, out.Capacity)
	return nil
}

// ---------------------------------------------------------------------------
// CLI steps: serve, drain, validate, pull

func (e *env) binary() (string, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.bin != "" {
		return e.bin, nil
	}
	out := filepath.Join(e.tmp, "tingly-infer")
	cmd := exec.CommandContext(e.ctx, "go", "build", "-trimpath", "-o", out, "./cmd/tingly-infer")
	cmd.Dir = e.root
	cmd.Env = append(os.Environ(), "CGO_ENABLED=0")
	if data, err := cmd.CombinedOutput(); err != nil {
		return "", fmt.Errorf("build tingly-infer: %v: %s", err, truncate(string(data), 500))
	}
	e.bin = out
	return out, nil
}

func (e *env) writeServiceConfig(name string, models []map[string]any, port int, drain time.Duration, ring int, lib string) (string, error) {
	server := map[string]any{"timeout": e.cfg.Server.Timeout.String()}
	if port > 0 {
		server["port"] = port
	}
	if drain > 0 {
		server["drainTimeout"] = drain.String()
	}
	if ring > 0 {
		server["requestRing"] = ring
	}
	if lib == "" {
		lib = "none"
	}
	runtimeMap := map[string]any{"library": lib, "context": e.cfg.Context}
	if e.binding != "" {
		runtimeMap["llamaBinding"] = e.binding
	}
	doc := map[string]any{
		"apiVersion": "infer.tingly.dev/v1alpha1",
		"kind":       "InferenceService",
		"metadata":   map[string]any{"name": "e2e-" + name},
		"spec": map[string]any{
			"server":    server,
			"runtime":   runtimeMap,
			"resources": map[string]any{"maxLoaded": len(models)},
			"models":    models,
		},
	}
	data, err := yaml.Marshal(doc)
	if err != nil {
		return "", err
	}
	path := filepath.Join(e.tmp, "service-"+name+".yaml")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		return "", err
	}
	return path, nil
}

func modelEntry(id, path string, preload bool) map[string]any {
	return map[string]any{
		"id": id, "path": path,
		"lifecycle": map[string]any{"preload": preload, "keepAlive": "5m"},
	}
}

type lockedBuffer struct {
	mu sync.Mutex
	b  bytes.Buffer
}

func (l *lockedBuffer) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.b.Write(p)
}

func (l *lockedBuffer) String() string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.b.String()
}

type serverProc struct {
	cmd  *exec.Cmd
	done chan error
	logs *lockedBuffer
	base string
}

func (e *env) startServer(cfgPath string, port int) (*serverProc, error) {
	bin, err := e.binary()
	if err != nil {
		return nil, err
	}
	cmd := exec.Command(bin, "-config", cfgPath)
	cmd.Dir = e.root
	logs := new(lockedBuffer)
	cmd.Stdout, cmd.Stderr = logs, logs
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	p := &serverProc{cmd: cmd, done: make(chan error, 1), logs: logs, base: fmt.Sprintf("http://127.0.0.1:%d", port)}
	go func() { p.done <- cmd.Wait() }()
	return p, nil
}

func (p *serverProc) exited() (bool, error) {
	select {
	case err := <-p.done:
		p.done <- err
		return true, err
	default:
		return false, nil
	}
}

func (p *serverProc) stop(grace time.Duration) (int, error) {
	if err := p.cmd.Process.Signal(syscall.SIGTERM); err != nil && !errors.Is(err, os.ErrProcessDone) {
		return -1, err
	}
	select {
	case err := <-p.done:
		var exit *exec.ExitError
		if errors.As(err, &exit) {
			return exit.ExitCode(), nil
		}
		if err != nil {
			return -1, err
		}
		return 0, nil
	case <-time.After(grace):
		_ = p.cmd.Process.Kill()
		<-p.done
		return -1, fmt.Errorf("server did not exit within %s", grace)
	}
}

func freePort() (int, error) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, err
	}
	defer ln.Close()
	return ln.Addr().(*net.TCPAddr).Port, nil
}

func (e *env) waitReady(p *serverProc, ids []string, timeout time.Duration) error {
	deadline := time.Now().Add(timeout)
	var last string
	for time.Now().Before(deadline) {
		if done, err := p.exited(); done {
			return fmt.Errorf("server exited before ready: %v\n%s", err, truncate(p.logs.String(), 600))
		}
		code, body, _, err := e.get(p.base + "/healthz")
		if err == nil && code == http.StatusOK {
			var h struct {
				Models map[string]struct {
					State string `json:"state"`
				} `json:"models"`
			}
			if json.Unmarshal(body, &h) == nil {
				ready := true
				for _, id := range ids {
					switch h.Models[id].State {
					case "idle", "running":
					default:
						ready = false
					}
				}
				if ready {
					return nil
				}
			}
			last = truncate(string(body), 300)
		} else if err != nil {
			last = err.Error()
		}
		time.Sleep(100 * time.Millisecond)
	}
	return fmt.Errorf("server not ready at %s (%s)\n%s", p.base, last, truncate(p.logs.String(), 600))
}

func (e *env) stepServe() error {
	qwen, err := e.weights("qwen")
	if err != nil {
		return err
	}
	// The second model is SmolLM2, which needs llama.cpp. Serve qwen through
	// the same library when it is installed; otherwise stay on GoInfer with
	// qwen alone.
	models := []map[string]any{modelEntry("qwen", qwen, true)}
	lib := "none"
	if resolved, err := e.llama(); err == nil {
		lib = resolved
		if smollm, err := e.weights("smollm"); err == nil {
			models = append(models, modelEntry("smollm", smollm, false))
		}
	}
	port, err := freePort()
	if err != nil {
		return err
	}
	cfgPath, err := e.writeServiceConfig("serve", models, port, e.cfg.Server.DrainTimeout, e.cfg.Server.RequestRing, lib)
	if err != nil {
		return err
	}
	p, err := e.startServer(cfgPath, port)
	if err != nil {
		return err
	}
	if err := e.waitReady(p, []string{"qwen"}, 90*time.Second); err != nil {
		_ = p.cmd.Process.Kill()
		return err
	}
	code, body, _, err := e.post(p.base+"/v1/chat/completions", map[string]any{
		"model": "qwen", "max_tokens": 16, "temperature": 0,
		"messages": []any{map[string]any{"role": "user", "content": "Name the capital of France."}},
	})
	if err != nil {
		_ = p.cmd.Process.Kill()
		return err
	}
	if err := wantOK("served chat", code, body); err != nil {
		_ = p.cmd.Process.Kill()
		return err
	}
	out, err := decodeChat(body)
	if err != nil || strings.TrimSpace(out.Choices[0].Message.Content) == "" {
		_ = p.cmd.Process.Kill()
		if err != nil {
			return err
		}
		return errors.New("served chat returned an empty answer")
	}
	modelCount := 1
	if len(models) > 1 {
		// The second model cold-starts through the same manager.
		code, body, _, err = e.post(p.base+"/v1/chat/completions", map[string]any{
			"model": "smollm", "max_tokens": 8, "temperature": 0,
			"messages": []any{map[string]any{"role": "user", "content": "Say hello."}},
		})
		if err != nil {
			_ = p.cmd.Process.Kill()
			return err
		}
		if err := wantOK("second model chat", code, body); err != nil {
			_ = p.cmd.Process.Kill()
			return err
		}
		modelCount = 2
	}
	exit, err := p.stop(45 * time.Second)
	if err != nil {
		return err
	}
	if exit != 0 {
		return fmt.Errorf("server exit code %d\n%s", exit, truncate(p.logs.String(), 500))
	}
	e.setNote("%d model(s), served and exited 0", modelCount)
	return nil
}

func (e *env) stepDrain() error {
	qwen, err := e.weights("qwen")
	if err != nil {
		return err
	}
	port, err := freePort()
	if err != nil {
		return err
	}
	cfgPath, err := e.writeServiceConfig("drain", []map[string]any{modelEntry("qwen", qwen, true)}, port, e.cfg.Server.DrainTimeout, 0, "")
	if err != nil {
		return err
	}
	p, err := e.startServer(cfgPath, port)
	if err != nil {
		return err
	}
	kill := func() { _ = p.cmd.Process.Kill(); <-p.done }
	if err := e.waitReady(p, []string{"qwen"}, 90*time.Second); err != nil {
		kill()
		return err
	}
	data, err := json.Marshal(map[string]any{
		"model": "qwen", "stream": true, "max_tokens": 160, "temperature": 0,
		"messages": []any{map[string]any{"role": "user", "content": "Tell me a long story about a lighthouse keeper."}},
	})
	if err != nil {
		kill()
		return err
	}
	req, err := http.NewRequestWithContext(e.ctx, http.MethodPost, p.base+"/v1/chat/completions", bytes.NewReader(data))
	if err != nil {
		kill()
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := e.client.Do(req)
	if err != nil {
		kill()
		return fmt.Errorf("start stream: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 4<<10))
		kill()
		return fmt.Errorf("stream status %d: %s", resp.StatusCode, truncate(string(body), 300))
	}
	rd := bufio.NewReader(resp.Body)
	if _, err := nextDataLine(rd); err != nil {
		kill()
		return fmt.Errorf("first stream frame: %w", err)
	}
	if err := p.cmd.Process.Signal(syscall.SIGTERM); err != nil {
		kill()
		return err
	}
	// SIGTERM closes the listener and stops admission; the in-flight stream
	// keeps writing. A probe request therefore sees either a refused
	// connection or the drain 503 with Retry-After, never a completion.
	time.Sleep(100 * time.Millisecond)
	probeCtx, probeCancel := context.WithTimeout(context.Background(), 3*time.Second)
	probeReq, err := http.NewRequestWithContext(probeCtx, http.MethodPost, p.base+"/v1/chat/completions",
		strings.NewReader(`{"model":"qwen","max_tokens":8,"messages":[{"role":"user","content":"rejected"}]}`))
	if err != nil {
		probeCancel()
		kill()
		return err
	}
	probeReq.Header.Set("Content-Type", "application/json")
	probeResp, probeErr := http.DefaultClient.Do(probeReq)
	probeCancel()
	switch {
	case probeErr != nil && errors.Is(probeErr, context.DeadlineExceeded):
		// A refused connection comes back immediately; a deadline means the
		// server accepted the request and kept it queued behind the drain.
		kill()
		return fmt.Errorf("request during drain was admitted and did not respond: %w", probeErr)
	case probeErr != nil:
		// The listener is already closed; this is the expected path.
	case probeResp.StatusCode == http.StatusServiceUnavailable && probeResp.Header.Get("Retry-After") != "":
		probeResp.Body.Close()
	default:
		code := probeResp.StatusCode
		probeResp.Body.Close()
		kill()
		return fmt.Errorf("request during drain was admitted: status %d", code)
	}
	stats, err := readSSE(rd)
	if err != nil {
		kill()
		return fmt.Errorf("read drained stream: %w", err)
	}
	if !stats.Done || stats.Frames < 5 || stats.Text.Len() == 0 {
		kill()
		return fmt.Errorf("drained stream: frames %d done %t bytes %d", stats.Frames, stats.Done, stats.Text.Len())
	}
	exit, err := p.stop(45 * time.Second)
	if err != nil {
		return err
	}
	if exit != 0 {
		return fmt.Errorf("drained server exit code %d\n%s", exit, truncate(p.logs.String(), 500))
	}
	e.setNote("new work refused, %d stream frames, exit 0", stats.Frames)
	return nil
}

// nextDataLine advances to the next SSE data line and returns it.
func nextDataLine(rd *bufio.Reader) ([]byte, error) {
	for {
		line, err := rd.ReadString('\n')
		if err != nil {
			return nil, err
		}
		if data, ok := strings.CutPrefix(strings.TrimRight(line, "\r\n"), "data: "); ok {
			return []byte(data), nil
		}
	}
}

func (e *env) stepValidate() error {
	qwen, err := e.weights("qwen")
	if err != nil {
		return err
	}
	models := []map[string]any{modelEntry("qwen", qwen, false)}
	if qwen3, err := e.weights("qwen3"); err == nil {
		models = append(models, modelEntry("qwen3", qwen3, false))
	}
	cfgPath, err := e.writeServiceConfig("validate", models, 0, 0, 0, "")
	if err != nil {
		return err
	}
	out, err := e.runCLI("validate", "--config", cfgPath)
	if err != nil {
		return fmt.Errorf("validate: %v\n%s", err, truncate(out, 800))
	}
	for _, want := range []string{"validate: ok", "0 error(s)", "qwen"} {
		if !strings.Contains(out, want) {
			return fmt.Errorf("validate output missing %q:\n%s", want, truncate(out, 800))
		}
	}
	e.setNote("%d model(s) validated", len(models))
	return nil
}

func (e *env) stepPull() error {
	cfgPath := filepath.Join(e.root, "config/qwen-0.5b.yaml")
	if _, err := os.Stat(cfgPath); err != nil {
		return skipf("missing %s", cfgPath)
	}
	out, err := e.runCLI("pull", "--config", cfgPath, "--dry-run")
	if err != nil {
		return fmt.Errorf("pull --dry-run: %v\n%s", err, truncate(out, 800))
	}
	for _, want := range []string{"dry run", "plan:", "pull: ok"} {
		if !strings.Contains(out, want) {
			return fmt.Errorf("pull output missing %q:\n%s", want, truncate(out, 800))
		}
	}
	if !strings.Contains(out, "would download") && !strings.Contains(out, "status present") {
		return fmt.Errorf("pull plan has no status:\n%s", truncate(out, 800))
	}
	e.setNote("plan printed without network or writes")
	return nil
}

func (e *env) runCLI(args ...string) (string, error) {
	bin, err := e.binary()
	if err != nil {
		return "", err
	}
	cmd := exec.CommandContext(e.ctx, bin, args...)
	cmd.Dir = e.root
	cmd.Env = os.Environ()
	data, err := cmd.CombinedOutput()
	return string(data), err
}
