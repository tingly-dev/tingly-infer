package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math/rand/v2"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

type message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// traffic drives the mixed HTTP load: plain and streaming chat,
// cancellations, multi-turn sessions, small batches and embeddings. Counters
// are lock-free so the sampler can read them while clients run.
type traffic struct {
	s      *soak
	client *http.Client

	mu     sync.RWMutex
	models []string
	embed  string

	sent      atomic.Int64
	ok        atomic.Int64
	canceled  atomic.Int64
	busy      atomic.Int64
	stale     atomic.Int64
	failed    atomic.Int64
	inflight  atomic.Int64
	batches   atomic.Int64
	batchItem atomic.Int64
	embeds    atomic.Int64

	wg       sync.WaitGroup
	finished chan struct{}

	noteMu sync.Mutex
	notes  []string
}

func newTraffic(s *soak) *traffic {
	t := &traffic{s: s, client: s.client, models: []string{chatID}, finished: make(chan struct{})}
	if s.o.embedModel != "" {
		t.embed = embedID
	}
	return t
}

func (t *traffic) addModel(id string) {
	t.mu.Lock()
	defer t.mu.Unlock()
	for _, m := range t.models {
		if m == id {
			return
		}
	}
	t.models = append(t.models, id)
}

func (t *traffic) model(r *rand.Rand) string {
	t.mu.RLock()
	defer t.mu.RUnlock()
	return t.models[r.IntN(len(t.models))]
}

func (t *traffic) run(ctx context.Context) {
	for i := range t.s.o.clients {
		t.wg.Add(1)
		go func() { defer t.wg.Done(); t.clientLoop(ctx, i) }()
	}
	t.wg.Add(1)
	go func() { defer t.wg.Done(); t.batchLoop(ctx) }()
	if t.embed != "" {
		t.wg.Add(1)
		go func() { defer t.wg.Done(); t.embedLoop(ctx) }()
	}
	t.wg.Wait()
	close(t.finished)
}

func (t *traffic) wait(timeout time.Duration) {
	select {
	case <-t.finished:
	case <-time.After(timeout):
	}
}

func (t *traffic) closeIdle() {
	if tr, ok := t.client.Transport.(*http.Transport); ok {
		tr.CloseIdleConnections()
	}
}

func (t *traffic) snapshot() driverStats {
	return driverStats{
		Sent: t.sent.Load(), OK: t.ok.Load(), Canceled: t.canceled.Load(), Busy: t.busy.Load(),
		Stale: t.stale.Load(), Failed: t.failed.Load(), Inflight: t.inflight.Load(),
		Batches: t.batches.Load(), BatchItem: t.batchItem.Load(), Embeds: t.embeds.Load(),
	}
}

func (t *traffic) clientLoop(ctx context.Context, i int) {
	r := rand.New(rand.NewPCG(t.s.o.seed, uint64(i)))
	session := &conversation{}
	for ctx.Err() == nil {
		switch x := r.Float64(); {
		case x < 0.08:
			t.canceledChat(ctx, r)
		case x < 0.32:
			t.streamChat(ctx, r)
		case x < 0.55 && t.s.o.sessions > 0:
			t.sessionChat(ctx, r, session)
		default:
			t.plainChat(ctx, r)
		}
		sleep(ctx, time.Duration(40+r.IntN(140))*time.Millisecond)
	}
}

func (t *traffic) plainChat(ctx context.Context, r *rand.Rand) {
	msgs := []message{{Role: "user", Content: prompt(r, 1)}}
	code, _, _, err := t.chat(ctx, t.model(r), msgs, 4+r.IntN(8), false, "")
	t.record(ctx, "chat", code, err)
}

func (t *traffic) streamChat(ctx context.Context, r *rand.Rand) {
	msgs := []message{{Role: "user", Content: prompt(r, 2)}}
	code, _, body, err := t.chat(ctx, t.model(r), msgs, 4+r.IntN(8), true, "")
	if err == nil && code == http.StatusOK && !bytes.Contains(body, []byte("[DONE]")) {
		t.note("stream ended without [DONE]")
		err = fmt.Errorf("stream ended without [DONE]")
	}
	t.record(ctx, "stream", code, err)
}

func (t *traffic) canceledChat(ctx context.Context, r *rand.Rand) {
	cctx, cancel := context.WithCancel(ctx)
	timer := time.AfterFunc(time.Duration(30+r.IntN(120))*time.Millisecond, cancel)
	defer timer.Stop()
	defer cancel()
	msgs := []message{{Role: "user", Content: prompt(r, 2)}}
	code, _, _, err := t.chat(cctx, t.model(r), msgs, 64, true, "")
	t.record(cctx, "cancel", code, err)
}

// conversation keeps one client's explicit session. A stale handle (409 after
// a reload) just starts a new conversation.
type conversation struct {
	key   string
	turns int
	msgs  []message
}

func (t *traffic) sessionChat(ctx context.Context, r *rand.Rand, c *conversation) {
	user := message{Role: "user", Content: prompt(r, 1)}
	if c.key == "" || c.turns >= 3 {
		c.msgs = []message{user}
		code, key, body, err := t.chat(ctx, chatID, c.msgs, 6, false, "new")
		if err == nil && code == http.StatusOK {
			c.key, c.turns = key, 1
			c.msgs = append(c.msgs, assistant(body))
		}
		t.record(ctx, "session", code, err)
		return
	}
	c.msgs = append(c.msgs, user)
	code, key, body, err := t.chat(ctx, chatID, c.msgs, 6, false, c.key)
	switch {
	case err != nil:
		t.record(ctx, "session", code, err)
		c.key = ""
	case code == http.StatusConflict:
		t.stale.Add(1)
		c.key = ""
	case code == http.StatusOK:
		c.key, c.turns = key, c.turns+1
		c.msgs = append(c.msgs, assistant(body))
		t.record(ctx, "session", code, nil)
		if c.turns >= 3 {
			c.key = ""
		}
	default:
		t.record(ctx, "session", code, nil)
	}
}

// assistant extracts the visible reply so the next session turn replays a
// conversation whose prefix can actually be reused.
func assistant(body []byte) message {
	var out struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if json.Unmarshal(body, &out) == nil && len(out.Choices) > 0 && out.Choices[0].Message.Content != "" {
		return message{Role: "assistant", Content: out.Choices[0].Message.Content}
	}
	return message{Role: "assistant", Content: "Sure."}
}

func (t *traffic) batchLoop(ctx context.Context) {
	ticker := time.NewTicker(5 * time.Second)
	defer ticker.Stop()
	r := rand.New(rand.NewPCG(t.s.o.seed, 99))
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			t.batch(ctx, r)
		}
	}
}

func (t *traffic) batch(ctx context.Context, r *rand.Rand) {
	n := 2 + r.IntN(2)
	items := make([]map[string]any, n)
	for i := range items {
		items[i] = map[string]any{
			"id":         fmt.Sprintf("b%d", i),
			"max_tokens": 3 + r.IntN(4),
			"messages":   []message{{Role: "user", Content: prompt(r, 1)}},
		}
	}
	body, _ := json.Marshal(map[string]any{"model": t.model(r), "requests": items})
	t.sent.Add(int64(n))
	t.batches.Add(1)
	t.batchItem.Add(int64(n))
	t.inflight.Add(1)
	defer t.inflight.Add(-1)
	req, err := http.NewRequestWithContext(ctx, "POST", t.s.baseURL+"/v1/batches", bytes.NewReader(body))
	if err != nil {
		t.failed.Add(int64(n))
		t.note("batch build: %v", err)
		return
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := t.client.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			t.canceled.Add(int64(n))
		} else {
			t.failed.Add(int64(n))
		}
		return
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		io.Copy(io.Discard, resp.Body)
		if resp.StatusCode == http.StatusTooManyRequests {
			t.busy.Add(int64(n))
		} else {
			t.failed.Add(int64(n))
			t.note("batch status %d", resp.StatusCode)
		}
		return
	}
	var out struct {
		Requests []struct {
			Error string `json:"error"`
		} `json:"requests"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 8<<20)).Decode(&out); err != nil || len(out.Requests) != n {
		t.failed.Add(int64(n))
		t.note("batch decode: %v (results %d of %d)", err, len(out.Requests), n)
		return
	}
	for _, item := range out.Requests {
		switch {
		case item.Error == "":
			t.ok.Add(1)
		case strings.Contains(item.Error, "inference busy"):
			// Item-local saturation is a documented batch outcome, like a 429.
			t.busy.Add(1)
		case strings.Contains(item.Error, "canceled") || strings.Contains(item.Error, "deadline exceeded"):
			t.canceled.Add(1)
		default:
			t.failed.Add(1)
			t.note("batch item: %s", item.Error)
		}
	}
}

func (t *traffic) embedLoop(ctx context.Context) {
	ticker := time.NewTicker(7 * time.Second)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			if !t.embedding(ctx) {
				return // the route is not served, do not keep polling
			}
		}
	}
}

// embedding returns false when the worker does not serve /v1/embeddings, so
// the loop can stop instead of counting every probe as a failure.
func (t *traffic) embedding(ctx context.Context) bool {
	t.sent.Add(1)
	t.embeds.Add(1)
	t.inflight.Add(1)
	defer t.inflight.Add(-1)
	body, _ := json.Marshal(map[string]any{"model": t.embed, "input": []string{"the harbor at dawn", "a ship leaves the port"}})
	req, _ := http.NewRequestWithContext(ctx, "POST", t.s.baseURL+"/v1/embeddings", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	resp, err := t.client.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			t.canceled.Add(1)
		} else {
			t.failed.Add(1)
		}
		return true
	}
	defer resp.Body.Close()
	io.Copy(io.Discard, resp.Body)
	switch resp.StatusCode {
	case http.StatusOK:
		t.ok.Add(1)
		return true
	case http.StatusNotFound, http.StatusMethodNotAllowed:
		t.sent.Add(-1)
		t.embeds.Add(-1)
		fmt.Println("embeddings: worker does not serve /v1/embeddings, stopping that stream")
		return false
	case http.StatusTooManyRequests:
		t.busy.Add(1)
	default:
		t.failed.Add(1)
		t.note("embedding status %d", resp.StatusCode)
	}
	return true
}

// record classifies one finished request. A transport error caused by the
// soak's own cancellation is expected, not a failure.
func (t *traffic) record(ctx context.Context, kind string, code int, err error) {
	switch {
	case err != nil && ctx.Err() != nil:
		t.canceled.Add(1)
	case err != nil:
		t.failed.Add(1)
		t.note("%s transport: %v", kind, err)
	case code >= 200 && code < 300:
		t.ok.Add(1)
	case code == http.StatusTooManyRequests:
		t.busy.Add(1)
	case code == http.StatusConflict:
		t.stale.Add(1)
	default:
		t.failed.Add(1)
		t.note("%s status %d", kind, code)
	}
}

// note keeps the first few failure details for the summary and JSON output.
func (t *traffic) note(format string, args ...any) {
	t.noteMu.Lock()
	defer t.noteMu.Unlock()
	if len(t.notes) < 8 {
		t.notes = append(t.notes, fmt.Sprintf(format, args...))
	}
}

func (t *traffic) failureNotes() []string {
	t.noteMu.Lock()
	defer t.noteMu.Unlock()
	return append([]string(nil), t.notes...)
}

// chat performs one counted POST. The body is read to the end so a stream is
// validated to its [DONE] marker.
func (t *traffic) chat(ctx context.Context, model string, msgs []message, maxTokens int, stream bool, session string) (int, string, []byte, error) {
	t.sent.Add(1)
	t.inflight.Add(1)
	defer t.inflight.Add(-1)
	return postChat(ctx, t.client, t.s.baseURL, model, msgs, maxTokens, stream, session)
}

// postChat sends one chat request and returns the status, the published
// session handle and the response body.
func postChat(ctx context.Context, client *http.Client, baseURL, model string, msgs []message, maxTokens int, stream bool, session string) (int, string, []byte, error) {
	payload := map[string]any{"model": model, "messages": msgs, "max_tokens": maxTokens, "temperature": 0, "stream": stream}
	body, err := json.Marshal(payload)
	if err != nil {
		return 0, "", nil, err
	}
	req, err := http.NewRequestWithContext(ctx, "POST", baseURL+"/v1/chat/completions", bytes.NewReader(body))
	if err != nil {
		return 0, "", nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	if session != "" {
		req.Header.Set("X-Tingly-Infer-Session", session)
	}
	resp, err := client.Do(req)
	if err != nil {
		return 0, "", nil, err
	}
	defer resp.Body.Close()
	data, readErr := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	return resp.StatusCode, resp.Header.Get("X-Tingly-Infer-Session"), data, readErr
}

var vocabulary = strings.Fields("ship port cargo season ledger harbor weight departure arrival crew " +
	"captain route storm tide manifest grain timber salt copper wool spice river coast anchor voyage")

func prompt(r *rand.Rand, turn int) string {
	var b strings.Builder
	b.WriteString("Read the harbor notes and answer briefly. ")
	for i := range 8 + r.IntN(10) {
		if i > 0 {
			b.WriteByte(' ')
		}
		b.WriteString(vocabulary[r.IntN(len(vocabulary))])
	}
	fmt.Fprintf(&b, ". Question %d: which port is mentioned most?", turn)
	return b.String()
}

func sleep(ctx context.Context, d time.Duration) {
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-ctx.Done():
	case <-timer.C:
	}
}
