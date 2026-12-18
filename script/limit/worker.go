package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

const (
	modelID = "limit-chat"

	// startupWait is how long startWorker waits for a worker to answer
	// /healthz as ready. It is also the run deadline that bounds each startup
	// probe request.
	startupWait = 3 * time.Minute
	// metadataRequestTimeout caps one /healthz, /metrics or /debug/requests
	// request so a worker that accepts a connection but never responds cannot
	// hang waitReady, the sampler or a scenario drain forever. Callers that
	// hold a run deadline pass a shorter one to getBefore.
	metadataRequestTimeout = 10 * time.Second
)

// worker is one running tingly-infer process under test.
type worker struct {
	o        *options
	scenario string
	dir      string
	cfgPath  string
	logPath  string
	offload  string
	port     int
	baseURL  string
	bin      string
	model    string
	cfg      WorkerConfig

	cmd     *exec.Cmd
	waited  chan struct{}
	exitErr error
	logFile *os.File
	client  *http.Client

	// readyTimeout and metaTimeout override startupWait and
	// metadataRequestTimeout in tests; zero means the default constant.
	readyTimeout time.Duration
	metaTimeout  time.Duration
}

func buildWorker(o *options, outDir string) (string, error) {
	if o.bin != "" {
		abs, err := filepath.Abs(o.bin)
		if err != nil {
			return "", err
		}
		st, err := os.Stat(abs)
		if err != nil {
			return "", fmt.Errorf("worker binary %s: %w", abs, err)
		}
		if st.IsDir() {
			return "", fmt.Errorf("worker binary %s is a directory", abs)
		}
		return abs, nil
	}
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return "", err
	}
	bin := filepath.Join(outDir, "tingly-infer")
	args := []string{"build", "-trimpath"}
	if o.profile != "cpu" {
		args = append(args, "-ldflags", "-X main.deviceProfile="+o.profile)
	}
	args = append(args, "-o", bin, "./cmd/tingly-infer")
	cmd := exec.Command("go", args...)
	cmd.Dir = o.repo
	// Clear cross-compile variables inherited from the shell so the host
	// binary matches the host worker the driver launches.
	cmd.Env = append(os.Environ(), "CGO_ENABLED=0", "GOOS=", "GOARCH=")
	cmd.Stdout, cmd.Stderr = o.stderr, o.stderr
	if err := cmd.Run(); err != nil {
		return "", fmt.Errorf("build worker (profile %s): %w", o.profile, err)
	}
	return bin, nil
}

func choosePort(port int) (int, error) {
	if port != 0 {
		return port, nil
	}
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, err
	}
	defer l.Close()
	return l.Addr().(*net.TCPAddr).Port, nil
}

// startWorker launches the worker for one scenario and waits until it is ready
// and has answered one warmup request.
func startWorker(o *options, bin, outDir, scenario, model string, port int, cfg WorkerConfig) (*worker, error) {
	dir := filepath.Join(outDir, scenario)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	w := &worker{
		o: o, scenario: scenario, dir: dir, cfgPath: filepath.Join(dir, "service.yaml"),
		logPath: filepath.Join(dir, "worker.log"), port: port, bin: bin, model: model, cfg: cfg,
		baseURL: fmt.Sprintf("http://127.0.0.1:%d", port),
	}
	transport := &http.Transport{
		Proxy:               nil,
		MaxIdleConns:        128,
		MaxIdleConnsPerHost: 64,
		IdleConnTimeout:     30 * time.Second,
	}
	w.client = &http.Client{Transport: transport}

	if cfg.OffloadMiB > 0 {
		w.offload = filepath.Join(dir, "offload")
		if err := os.RemoveAll(w.offload); err != nil {
			return nil, err
		}
		if err := os.MkdirAll(w.offload, 0o700); err != nil {
			return nil, err
		}
	}
	if err := os.WriteFile(w.cfgPath, []byte(workerYAML(scenario, modelID, model, cfg, port)), 0o600); err != nil {
		return nil, err
	}
	logFile, err := os.Create(w.logPath)
	if err != nil {
		return nil, err
	}
	w.logFile = logFile
	args := workerArgs(w.cfgPath, port, o.lib, w.offload, cfg)
	cmd := exec.Command(bin, args...)
	cmd.Dir = o.repo
	// Never inherit a bearer key from the calling shell: the limit driver owns
	// this child and talks to it unauthenticated on loopback.
	cmd.Env = withoutEnv(os.Environ(), "TINGLY_INFER_API_KEY")
	cmd.Stdout, cmd.Stderr = logFile, logFile
	if err := cmd.Start(); err != nil {
		logFile.Close()
		return nil, fmt.Errorf("start worker: %w", err)
	}
	w.cmd = cmd
	w.waited = make(chan struct{})
	go func() {
		w.exitErr = cmd.Wait()
		close(w.waited)
	}()
	if err := w.waitReady(); err != nil {
		w.stop()
		return nil, err
	}
	if err := w.warmup(); err != nil {
		w.stop()
		return nil, err
	}
	return w, nil
}

func (w *worker) startupTimeout() time.Duration {
	if w.readyTimeout > 0 {
		return w.readyTimeout
	}
	return startupWait
}

func (w *worker) metadataTimeout() time.Duration {
	if w.metaTimeout > 0 {
		return w.metaTimeout
	}
	return metadataRequestTimeout
}

func (w *worker) waitReady() error {
	limit := w.startupTimeout()
	deadline := time.Now().Add(limit)
	for time.Now().Before(deadline) {
		if w.exited() {
			return fmt.Errorf("worker exited during startup: %v\n%s", w.exitErr, tail(w.logPath, 20))
		}
		hbody, code, err := w.getBefore("/healthz", deadline)
		if err == nil && code == http.StatusOK {
			var h healthBody
			if json.Unmarshal(hbody, &h) == nil && h.Status == "ready" {
				if m, ok := h.Models[modelID]; ok && (m.State == "idle" || m.State == "running") {
					return nil
				}
			}
		}
		if w.exited() {
			return fmt.Errorf("worker exited during startup: %v\n%s", w.exitErr, tail(w.logPath, 20))
		}
		sleep := 200 * time.Millisecond
		if remaining := time.Until(deadline); remaining < sleep {
			if remaining <= 0 {
				break
			}
			sleep = remaining
		}
		time.Sleep(sleep)
	}
	return fmt.Errorf("worker not ready after %s\n%s", limit, tail(w.logPath, 20))
}

func (w *worker) warmup() error {
	lastErr := error(nil)
	for i := range 3 {
		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		res, err := w.chatNonStream(ctx, shortPrompt(0), 1, fmt.Sprintf("limit-warmup-%d", i), "")
		cancel()
		if err == nil && res.Status == http.StatusOK {
			return nil
		}
		if err != nil {
			lastErr = err
		} else {
			lastErr = fmt.Errorf("status %d: %s", res.Status, res.ErrorMessage)
		}
		time.Sleep(300 * time.Millisecond)
	}
	return fmt.Errorf("warmup chat failed: %v", lastErr)
}

func (w *worker) exited() bool {
	select {
	case <-w.waited:
		return true
	default:
		return false
	}
}

func (w *worker) exitCode() int {
	select {
	case <-w.waited:
		if w.exitErr == nil {
			return 0
		}
		var exit *exec.ExitError
		if errors.As(w.exitErr, &exit) {
			return exit.ExitCode()
		}
		return -1
	default:
		return -2
	}
}

// stop sends SIGTERM, waits for a clean exit and falls back to SIGKILL.
func (w *worker) stop() int {
	if w.cmd == nil || w.cmd.Process == nil || w.waited == nil {
		return -2
	}
	select {
	case <-w.waited:
	default:
		_ = signalStop(w.cmd.Process)
		select {
		case <-w.waited:
		case <-time.After(30 * time.Second):
			_ = w.cmd.Process.Kill()
			<-w.waited
		}
	}
	if w.logFile != nil {
		w.logFile.Close()
		w.logFile = nil
	}
	return w.exitCode()
}

// kill is the deferred safety net if a scenario panics or returns early.
func (w *worker) kill() {
	if w.cmd == nil || w.cmd.Process == nil || w.waited == nil {
		return
	}
	select {
	case <-w.waited:
	default:
		_ = w.cmd.Process.Kill()
		<-w.waited
	}
	if w.logFile != nil {
		w.logFile.Close()
		w.logFile = nil
	}
}

func withoutEnv(env []string, key string) []string {
	out := make([]string, 0, len(env))
	for _, e := range env {
		if !strings.HasPrefix(e, key+"=") {
			out = append(out, e)
		}
	}
	return out
}

func tail(path string, n int) string {
	data, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	lines := strings.Split(strings.TrimRight(string(data), "\n"), "\n")
	if len(lines) > n {
		lines = lines[len(lines)-n:]
	}
	return strings.Join(lines, "\n")
}

// countFiles reports how many regular files remain under dir (nil if dir is
// absent). Offload directories are private to one worker and must be empty
// after a clean shutdown.
func countFiles(dir string) *int {
	if dir == "" {
		return nil
	}
	if _, err := os.Stat(dir); err != nil {
		return nil
	}
	n := 0
	_ = filepath.WalkDir(dir, func(path string, d os.DirEntry, err error) error {
		if err == nil && path != dir && !d.IsDir() {
			n++
		}
		return nil
	})
	return &n
}

// ---- HTTP request helpers ----

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type chatReq struct {
	Model         string        `json:"model"`
	Messages      []chatMessage `json:"messages"`
	Temperature   float64       `json:"temperature"`
	MaxTokens     *int          `json:"max_tokens,omitempty"`
	Stream        bool          `json:"stream,omitempty"`
	StreamOptions *streamOpts   `json:"stream_options,omitempty"`
}

type streamOpts struct {
	IncludeUsage bool `json:"include_usage"`
}

type chatUsage struct {
	PromptTokens        int `json:"prompt_tokens"`
	CompletionTokens    int `json:"completion_tokens"`
	PromptTokensDetails struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
}

type chatResult struct {
	Status           int
	RetryAfter       string
	Session          string
	RequestID        string
	PromptTokens     int
	CompletionTokens int
	FinishReason     string
	Content          string
	ErrorMessage     string
	ErrorCode        string
	TotalMS          float64
	Usage            chatUsage
}

// chatNonStream sends one non-streaming chat request. A nil maxTokens omits
// the field so the worker applies FitContext (the full window left after the
// prompt, capped by defaultMaxTokens). session is "new", an existing handle, or "".
func (w *worker) chatNonStream(ctx context.Context, prompt string, maxTokens int, requestID, session string) (chatResult, error) {
	var mt *int
	if maxTokens > 0 {
		v := maxTokens
		mt = &v
	}
	body, _ := json.Marshal(chatReq{
		Model: modelID, Messages: []chatMessage{{Role: "user", Content: prompt}}, Temperature: 0,
		MaxTokens: mt,
	})
	return w.postChat(ctx, body, requestID, session)
}

func (w *worker) postChat(ctx context.Context, body []byte, requestID, session string) (chatResult, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, w.baseURL+"/v1/chat/completions", bytes.NewReader(body))
	if err != nil {
		return chatResult{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	if requestID != "" {
		req.Header.Set("X-Request-Id", requestID)
	}
	if session != "" {
		req.Header.Set("X-Tingly-Infer-Session", session)
	}
	start := time.Now()
	resp, err := w.client.Do(req)
	if err != nil {
		return chatResult{TotalMS: ms(time.Since(start))}, err
	}
	defer resp.Body.Close()
	res := chatResult{Status: resp.StatusCode, RetryAfter: resp.Header.Get("Retry-After"), Session: resp.Header.Get("X-Tingly-Infer-Session"), RequestID: resp.Header.Get("X-Request-Id")}
	data, rerr := io.ReadAll(io.LimitReader(resp.Body, 16<<20))
	res.TotalMS = ms(time.Since(start))
	if rerr != nil {
		return res, rerr
	}
	if resp.StatusCode != http.StatusOK {
		var e struct {
			Error struct {
				Message string `json:"message"`
				Code    string `json:"code"`
			} `json:"error"`
		}
		if json.Unmarshal(data, &e) == nil {
			res.ErrorMessage, res.ErrorCode = e.Error.Message, e.Error.Code
		} else {
			res.ErrorMessage = strings.TrimSpace(string(data))
		}
		return res, nil
	}
	var out struct {
		Choices []struct {
			FinishReason string `json:"finish_reason"`
			Message      struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
		Usage chatUsage `json:"usage"`
	}
	if err := json.Unmarshal(data, &out); err != nil {
		return res, fmt.Errorf("decode chat response: %w", err)
	}
	if len(out.Choices) > 0 {
		res.FinishReason = out.Choices[0].FinishReason
		res.Content = out.Choices[0].Message.Content
	}
	res.Usage = out.Usage
	res.PromptTokens = out.Usage.PromptTokens
	res.CompletionTokens = out.Usage.CompletionTokens
	return res, nil
}

type streamResult struct {
	Status           int
	RetryAfter       string
	RequestID        string
	TTFTMS           float64
	TotalMS          float64
	Chunks           int
	ContentBytes     int
	PromptTokens     int
	CompletionTokens int
	FinishReason     string
	Done             bool
	Canceled         bool
	CanceledAfterMS  float64
	Err              error
	ErrorMessage     string
	ErrorCode        string
	Usage            chatUsage
}

// streamChat sends a streaming chat request and parses SSE through [DONE].
// With cancelOnFirst, the request is cancelled as soon as the first content
// delta arrives, exercising the server's abort path.
func (w *worker) streamChat(parent context.Context, prompt string, maxTokens int, requestID string, cancelOnFirst bool) streamResult {
	ctx, cancel := context.WithCancel(parent)
	defer cancel()
	v := maxTokens
	body, _ := json.Marshal(chatReq{
		Model: modelID, Messages: []chatMessage{{Role: "user", Content: prompt}}, Temperature: 0,
		MaxTokens: &v, Stream: true, StreamOptions: &streamOpts{IncludeUsage: true},
	})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, w.baseURL+"/v1/chat/completions", bytes.NewReader(body))
	if err != nil {
		return streamResult{Err: err}
	}
	req.Header.Set("Content-Type", "application/json")
	if requestID != "" {
		req.Header.Set("X-Request-Id", requestID)
	}
	start := time.Now()
	resp, err := w.client.Do(req)
	if err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			if errors.Is(ctxErr, context.Canceled) {
				return streamResult{Canceled: true, CanceledAfterMS: ms(time.Since(start)), Err: ctxErr}
			}
			// A parent deadline expiring is a timeout, not a client cancel:
			// callers must count it as an error instead of a clean abort.
			return streamResult{Err: ctxErr, TotalMS: ms(time.Since(start))}
		}
		return streamResult{Err: err, TotalMS: ms(time.Since(start))}
	}
	defer resp.Body.Close()
	res := streamResult{Status: resp.StatusCode, RetryAfter: resp.Header.Get("Retry-After"), RequestID: resp.Header.Get("X-Request-Id")}
	if resp.StatusCode != http.StatusOK {
		data, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		var e struct {
			Error struct {
				Message string `json:"message"`
				Code    string `json:"code"`
			} `json:"error"`
		}
		if json.Unmarshal(data, &e) == nil {
			res.ErrorMessage, res.ErrorCode = e.Error.Message, e.Error.Code
		} else {
			res.ErrorMessage = strings.TrimSpace(string(data))
		}
		res.TotalMS = ms(time.Since(start))
		return res
	}
	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 0, 64<<10), 4<<20)
	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		payload := strings.TrimSpace(strings.TrimPrefix(line, "data: "))
		if payload == "[DONE]" {
			res.Done = true
			continue
		}
		var frame struct {
			Choices []struct {
				Delta struct {
					Content string `json:"content"`
				} `json:"delta"`
				FinishReason *string `json:"finish_reason"`
			} `json:"choices"`
			Usage *chatUsage `json:"usage"`
			Error *struct {
				Message string `json:"message"`
				Code    string `json:"code"`
			} `json:"error"`
		}
		if err := json.Unmarshal([]byte(payload), &frame); err != nil {
			continue
		}
		if frame.Error != nil {
			res.ErrorMessage, res.ErrorCode = frame.Error.Message, frame.Error.Code
			continue
		}
		for _, ch := range frame.Choices {
			if ch.Delta.Content != "" {
				if res.TTFTMS == 0 {
					res.TTFTMS = ms(time.Since(start))
				}
				res.ContentBytes += len(ch.Delta.Content)
				res.Chunks++
				if cancelOnFirst {
					res.CanceledAfterMS = ms(time.Since(start))
					cancel()
				}
			}
			if ch.FinishReason != nil && *ch.FinishReason != "" {
				res.FinishReason = *ch.FinishReason
			}
		}
		if frame.Usage != nil {
			res.Usage = *frame.Usage
			res.PromptTokens = frame.Usage.PromptTokens
			res.CompletionTokens = frame.Usage.CompletionTokens
		}
	}
	res.TotalMS = ms(time.Since(start))
	if err := scanner.Err(); err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			if errors.Is(ctxErr, context.Canceled) {
				res.Canceled = true
				if res.CanceledAfterMS == 0 {
					res.CanceledAfterMS = res.TotalMS
				}
				res.Err = ctxErr
			} else {
				// DeadlineExceeded is an unexpected timeout, not a client
				// cancellation, so the scenario's error checks must catch it.
				res.Err = ctxErr
			}
		} else {
			res.Err = err
		}
	}
	return res
}

// batchItemReq is one item of a POST /v1/batches payload.
type batchItemReq struct {
	ID        string        `json:"id"`
	Messages  []chatMessage `json:"messages"`
	MaxTokens int           `json:"max_tokens"`
	Priority  *int          `json:"priority,omitempty"`
	TimeoutMS *int64        `json:"timeout_ms,omitempty"`
}

type batchResp struct {
	Object   string `json:"object"`
	Model    string `json:"model"`
	Requests []struct {
		ID           string    `json:"id"`
		Index        int       `json:"index"`
		Content      string    `json:"content"`
		Error        string    `json:"error"`
		FinishReason string    `json:"finish_reason"`
		Usage        chatUsage `json:"usage"`
	} `json:"requests"`
}

type batchOutcome struct {
	Status       int
	RetryAfter   string
	WallMS       float64
	Body         batchResp
	ErrorMessage string
	ErrorCode    string
	RawLen       int
}

func (w *worker) postBatch(ctx context.Context, model string, items []batchItemReq, requestID string) (batchOutcome, error) {
	body, err := json.Marshal(map[string]any{"model": model, "requests": items})
	if err != nil {
		return batchOutcome{}, err
	}
	return w.postBatchRaw(ctx, body, requestID)
}

func (w *worker) postBatchRaw(ctx context.Context, body []byte, requestID string) (batchOutcome, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, w.baseURL+"/v1/batches", bytes.NewReader(body))
	if err != nil {
		return batchOutcome{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	if requestID != "" {
		req.Header.Set("X-Request-Id", requestID)
	}
	start := time.Now()
	resp, err := w.client.Do(req)
	if err != nil {
		return batchOutcome{WallMS: ms(time.Since(start))}, err
	}
	defer resp.Body.Close()
	out := batchOutcome{Status: resp.StatusCode, RetryAfter: resp.Header.Get("Retry-After")}
	data, rerr := io.ReadAll(io.LimitReader(resp.Body, 16<<20))
	out.WallMS = ms(time.Since(start))
	out.RawLen = len(data)
	if rerr != nil {
		return out, rerr
	}
	if resp.StatusCode != http.StatusOK {
		var e struct {
			Error struct {
				Message string `json:"message"`
				Code    string `json:"code"`
			} `json:"error"`
		}
		if json.Unmarshal(data, &e) == nil {
			out.ErrorMessage, out.ErrorCode = e.Error.Message, e.Error.Code
		} else {
			out.ErrorMessage = strings.TrimSpace(string(data))
		}
		return out, nil
	}
	if err := json.Unmarshal(data, &out.Body); err != nil {
		return out, fmt.Errorf("decode batch response: %w", err)
	}
	return out, nil
}

func ms(d time.Duration) float64 { return round(float64(d)/float64(time.Millisecond), 3) }

// shortPrompt builds a small deterministic chat prompt for load.
func shortPrompt(i int) string {
	return fmt.Sprintf("Item %d: answer with one short word about the weather in Paris.", i)
}
