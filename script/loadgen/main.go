// Command loadgen drives a running tingly-infer worker over HTTP with a mix
// of long and short prompts, multi-turn sessions, end-user identities and
// client cancellations, then reports TTFT, latency, throughput and status
// codes. It builds with CGO_ENABLED=0 and uses only the standard library.
//
//	go run ./script/loadgen -model qwen -n 200 -c 8 -dry-run
//	TINGLY_INFER_API_KEY=k go run ./script/loadgen -url http://127.0.0.1:8080 -model qwen -n 200 -c 8 -session-rate 0.5 -users 4
//
// The plan is derived from -seed, so -dry-run shows exactly the requests a
// run will send. Request priority is not part of the HTTP schema (only
// trusted native callers set it), so it is not a loadgen dimension.
package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math/rand/v2"
	"net/http"
	"os"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

type config struct {
	URL, Key, Model       string
	Requests, Clients     int
	LongRate, CancelRate  float64
	SessionRate           float64
	Turns                 int
	ShortWords, LongWords int
	MaxTokens             int
	Stream                bool
	Tenants, Users        int
	CancelMin, CancelMax  time.Duration
	Timeout               time.Duration
	Seed                  uint64
	DryRun, JSON, Quiet   bool
}

// request is one planned call. Turn 0 of a session sends "new"; later turns
// reuse the handle returned by the previous turn of the same conversation.
type request struct {
	Client, Conv, Turn int
	Long, Session      bool
	Tenant, User       string
	CancelAfter        time.Duration // zero: never cancel
	Prompt             string
}

// plan assigns requests round-robin to clients. Each client runs its list in
// order, so the turns of a conversation are sequential.
func plan(c config) [][]request {
	out := make([][]request, c.Clients)
	for i := range c.Clients {
		r := rand.New(rand.NewPCG(c.Seed, uint64(i)))
		quota := c.Requests / c.Clients
		if i < c.Requests%c.Clients {
			quota++
		}
		conv := 0
		for len(out[i]) < quota {
			session := r.Float64() < c.SessionRate
			turns := 1
			if session {
				turns = 1 + r.IntN(max(1, c.Turns))
			}
			tenant, user := "", ""
			if c.Users > 0 {
				tenant = fmt.Sprintf("t%d", r.IntN(max(1, c.Tenants)))
				user = fmt.Sprintf("u%d", r.IntN(c.Users))
			}
			for turn := 0; turn < turns && len(out[i]) < quota; turn++ {
				q := request{Client: i, Conv: conv, Turn: turn, Session: session, Tenant: tenant, User: user, Long: r.Float64() < c.LongRate}
				if r.Float64() < c.CancelRate {
					q.CancelAfter = c.CancelMin + time.Duration(r.Int64N(int64(c.CancelMax-c.CancelMin)+1))
				}
				words := c.ShortWords
				if q.Long {
					words = c.LongWords
				}
				q.Prompt = prompt(r, words, turn)
				out[i] = append(out[i], q)
			}
			conv++
		}
	}
	return out
}

var vocabulary = strings.Fields("ship port cargo season ledger harbor weight departure arrival crew captain route " +
	"storm tide manifest grain timber salt copper wool spice river coast anchor voyage")

// prompt shares a fixed preamble across requests so prefix caching applies.
func prompt(r *rand.Rand, words, turn int) string {
	var b strings.Builder
	b.WriteString("Read the ledger notes and answer briefly. ")
	for i := range words {
		if i > 0 {
			b.WriteByte(' ')
		}
		b.WriteString(vocabulary[r.IntN(len(vocabulary))])
	}
	fmt.Fprintf(&b, ". Question %d: which port is mentioned most?", turn)
	return b.String()
}

type outcome struct {
	status          string // HTTP code, "canceled", "timeout", "interrupted" or "network"
	ttft, latency   time.Duration
	completion, hit int
}

type message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// conversation keeps the history and handle of one session per client.
type conversation struct {
	conv int
	key  string
	msgs []message
}

func run(ctx context.Context, c config, client *http.Client, q request, conv *conversation) outcome {
	if conv.conv != q.Conv || !q.Session || q.Turn == 0 {
		*conv = conversation{conv: q.Conv}
	}
	msgs := append(slices.Clone(conv.msgs), message{"user", q.Prompt})
	body := map[string]any{"model": c.Model, "messages": msgs, "max_tokens": c.MaxTokens, "stream": c.Stream}
	if c.Stream {
		body["stream_options"] = map[string]bool{"include_usage": true}
	}
	data, _ := json.Marshal(body)
	ctx, cancel := context.WithTimeout(ctx, c.Timeout)
	defer cancel()
	var canceled atomic.Bool // the planned client cancellation fired
	if q.CancelAfter > 0 {
		t := time.AfterFunc(q.CancelAfter, func() { canceled.Store(true); cancel() })
		defer t.Stop()
	}
	req, err := http.NewRequestWithContext(ctx, "POST", strings.TrimRight(c.URL, "/")+"/v1/chat/completions", bytes.NewReader(data))
	if err != nil {
		return outcome{status: "network"}
	}
	req.Header.Set("Content-Type", "application/json")
	if c.Key != "" {
		req.Header.Set("Authorization", "Bearer "+c.Key)
	}
	if q.User != "" {
		req.Header.Set("X-Tingly-Infer-Tenant", q.Tenant)
		req.Header.Set("X-Tingly-Infer-User", q.User)
	}
	if q.Session {
		key := conv.key
		if q.Turn == 0 || key == "" {
			key = "new"
		}
		req.Header.Set("X-Tingly-Infer-Session", key)
	}
	start := time.Now()
	failed := func(o outcome) outcome {
		conv.key, conv.msgs = "", nil // a failed turn invalidates the session
		switch {
		case canceled.Load():
			o.status = "canceled"
		case errors.Is(ctx.Err(), context.DeadlineExceeded):
			o.status = "timeout"
		}
		o.latency = time.Since(start)
		return o
	}
	resp, err := client.Do(req)
	if err != nil {
		return failed(outcome{status: "network"})
	}
	defer resp.Body.Close()
	o := outcome{status: strconv.Itoa(resp.StatusCode)}
	if resp.StatusCode != 200 {
		io.Copy(io.Discard, resp.Body)
		return failed(o)
	}
	var text string
	if c.Stream {
		text, err = readStream(resp.Body, start, &o)
	} else {
		text, err = readJSON(resp.Body, &o) // no TTFT without streaming
	}
	if err != nil {
		if errors.Is(err, errInterrupted) {
			o.status = "interrupted"
		} else {
			o.status = "network"
		}
		return failed(o)
	}
	o.latency = time.Since(start)
	if q.Session {
		conv.key = resp.Header.Get("X-Tingly-Infer-Session")
		conv.msgs = append(msgs, message{"assistant", text})
	}
	return o
}

var errInterrupted = errors.New("stream interrupted")

type usage struct {
	Completion int `json:"completion_tokens"`
	Details    struct {
		Cached int `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
}

func readJSON(r io.Reader, o *outcome) (string, error) {
	var res struct {
		Choices []struct {
			Message struct{ Content string } `json:"message"`
		} `json:"choices"`
		Usage usage `json:"usage"`
	}
	if err := json.NewDecoder(r).Decode(&res); err != nil || len(res.Choices) == 0 {
		return "", fmt.Errorf("bad response: %v", err)
	}
	o.completion, o.hit = res.Usage.Completion, res.Usage.Details.Cached
	return res.Choices[0].Message.Content, nil
}

// readStream records TTFT at the first non-empty content delta.
func readStream(r io.Reader, start time.Time, o *outcome) (string, error) {
	sc := bufio.NewScanner(r)
	sc.Buffer(nil, 1<<20)
	var text strings.Builder
	for sc.Scan() {
		data, ok := strings.CutPrefix(sc.Text(), "data: ")
		if !ok {
			continue
		}
		if data == "[DONE]" {
			if o.ttft == 0 {
				o.ttft = time.Since(start)
			}
			return text.String(), nil
		}
		var ev struct {
			Error   json.RawMessage `json:"error"`
			Usage   *usage          `json:"usage"`
			Choices []struct {
				Delta struct{ Content string } `json:"delta"`
			} `json:"choices"`
		}
		if err := json.Unmarshal([]byte(data), &ev); err != nil {
			return "", err
		}
		if ev.Error != nil {
			return "", errInterrupted
		}
		if ev.Usage != nil {
			o.completion, o.hit = ev.Usage.Completion, ev.Usage.Details.Cached
		}
		for _, ch := range ev.Choices {
			if ch.Delta.Content != "" && o.ttft == 0 {
				o.ttft = time.Since(start)
			}
			text.WriteString(ch.Delta.Content)
		}
	}
	if err := sc.Err(); err != nil {
		return "", err
	}
	return "", io.ErrUnexpectedEOF
}

// report summarizes successful requests; percentiles use nearest rank.
type report struct {
	Requests       int            `json:"requests"`
	OK             int            `json:"ok"`
	Seconds        float64        `json:"seconds"`
	RequestsPerSec float64        `json:"requests_per_second"`
	TokensPerSec   float64        `json:"completion_tokens_per_second"`
	TTFTp50        float64        `json:"ttft_p50_ms,omitempty"` // streaming only
	TTFTp95        float64        `json:"ttft_p95_ms,omitempty"`
	Latencyp50     float64        `json:"latency_p50_ms"`
	Latencyp95     float64        `json:"latency_p95_ms"`
	CacheHits      int            `json:"cache_hits"`
	Status         map[string]int `json:"status"`
}

func percentile(sorted []time.Duration, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	i := int(float64(len(sorted))*p+0.999999) - 1
	return float64(sorted[min(max(i, 0), len(sorted)-1)]) / float64(time.Millisecond)
}

func summarize(outs []outcome, elapsed time.Duration) report {
	rep := report{Requests: len(outs), Seconds: elapsed.Seconds(), Status: map[string]int{}}
	var ttft, lat []time.Duration
	tokens := 0
	for _, o := range outs {
		rep.Status[o.status]++
		if o.status != "200" {
			continue
		}
		rep.OK++
		if o.ttft > 0 {
			ttft = append(ttft, o.ttft)
		}
		lat = append(lat, o.latency)
		tokens += o.completion
		if o.hit > 0 {
			rep.CacheHits++
		}
	}
	sort.Slice(ttft, func(i, j int) bool { return ttft[i] < ttft[j] })
	sort.Slice(lat, func(i, j int) bool { return lat[i] < lat[j] })
	rep.TTFTp50, rep.TTFTp95 = percentile(ttft, .5), percentile(ttft, .95)
	rep.Latencyp50, rep.Latencyp95 = percentile(lat, .5), percentile(lat, .95)
	if s := elapsed.Seconds(); s > 0 {
		rep.RequestsPerSec, rep.TokensPerSec = float64(rep.OK)/s, float64(tokens)/s
	}
	return rep
}

// progress draws a tqdm-like line on stderr.
func progress(w io.Writer, done, total, ok int, start time.Time) {
	const width = 30
	frac := float64(done) / float64(max(total, 1))
	fill := int(frac * width)
	elapsed := time.Since(start).Seconds()
	rate, eta := 0.0, "?"
	if elapsed > 0 && done > 0 {
		rate = float64(done) / elapsed
		eta = (time.Duration(float64(total-done)/rate) * time.Second).Round(time.Second).String()
	}
	fmt.Fprintf(w, "\r%3.0f%%|%s%s| %d/%d [%.1fs, %.1f req/s, ok=%d err=%d, eta %s]  ",
		frac*100, strings.Repeat("█", fill), strings.Repeat(" ", width-fill), done, total, elapsed, rate, ok, done-ok, eta)
}

func execute(ctx context.Context, c config, p [][]request, stderr io.Writer) report {
	client := &http.Client{Transport: &http.Transport{MaxIdleConnsPerHost: c.Clients}}
	total := 0
	for _, reqs := range p {
		total += len(reqs)
	}
	outs := make([]outcome, 0, total)
	var mu sync.Mutex
	var done, ok atomic.Int64
	start := time.Now()
	stop := make(chan struct{})
	var ticker sync.WaitGroup
	if !c.Quiet {
		ticker.Go(func() {
			t := time.NewTicker(200 * time.Millisecond)
			defer t.Stop()
			for {
				select {
				case <-stop:
					progress(stderr, int(done.Load()), total, int(ok.Load()), start)
					fmt.Fprintln(stderr)
					return
				case <-t.C:
					progress(stderr, int(done.Load()), total, int(ok.Load()), start)
				}
			}
		})
	}
	var wg sync.WaitGroup
	for _, reqs := range p {
		wg.Go(func() {
			var conv conversation
			conv.conv = -1
			for _, q := range reqs {
				if ctx.Err() != nil {
					return
				}
				o := run(ctx, c, client, q, &conv)
				mu.Lock()
				outs = append(outs, o)
				mu.Unlock()
				if o.status == "200" {
					ok.Add(1)
				}
				done.Add(1)
			}
		})
	}
	wg.Wait()
	elapsed := time.Since(start)
	close(stop)
	ticker.Wait()
	return summarize(outs, elapsed)
}

func describe(w io.Writer, c config, p [][]request) {
	var n, long, sessions, turns, cancels int
	for _, reqs := range p {
		for _, q := range reqs {
			n++
			if q.Long {
				long++
			}
			if q.CancelAfter > 0 {
				cancels++
			}
			if q.Session {
				turns++
				if q.Turn == 0 {
					sessions++
				}
			}
		}
	}
	fmt.Fprintf(w, "plan: %d requests to %s model=%q from %d clients (seed %d)\n", n, c.URL, c.Model, c.Clients, c.Seed)
	fmt.Fprintf(w, "  prompts: %d long (%d words), %d short (%d words), max_tokens=%d stream=%v\n", long, c.LongWords, n-long, c.ShortWords, c.MaxTokens, c.Stream)
	fmt.Fprintf(w, "  sessions: %d conversations, %d session turns; identities: %d tenants x %d users\n", sessions, turns, c.Tenants, c.Users)
	fmt.Fprintf(w, "  cancellations: %d planned between %v and %v; timeout %v\n", cancels, c.CancelMin, c.CancelMax, c.Timeout)
	for _, reqs := range p[:min(len(p), 2)] {
		for _, q := range reqs[:min(len(reqs), 3)] {
			fmt.Fprintf(w, "  client=%d conv=%d turn=%d session=%v long=%v user=%s/%s cancel=%v prompt=%.60q\n",
				q.Client, q.Conv, q.Turn, q.Session, q.Long, q.Tenant, q.User, q.CancelAfter, q.Prompt)
		}
	}
}

func parse(args []string) (config, error) {
	var c config
	fs := flag.NewFlagSet("loadgen", flag.ContinueOnError)
	fs.StringVar(&c.URL, "url", "http://127.0.0.1:8080", "worker base URL")
	fs.StringVar(&c.Model, "model", "", "model ID from /v1/models (required)")
	fs.IntVar(&c.Requests, "n", 100, "total requests")
	fs.IntVar(&c.Clients, "c", 4, "concurrent clients")
	fs.Float64Var(&c.LongRate, "long-rate", 0.2, "fraction of long prompts")
	fs.IntVar(&c.ShortWords, "short-words", 16, "words in a short prompt")
	fs.IntVar(&c.LongWords, "long-words", 400, "words in a long prompt")
	fs.IntVar(&c.MaxTokens, "max-tokens", 32, "max_tokens per request")
	fs.BoolVar(&c.Stream, "stream", true, "stream responses (needed for TTFT)")
	fs.Float64Var(&c.CancelRate, "cancel-rate", 0, "fraction of requests canceled by the client")
	fs.DurationVar(&c.CancelMin, "cancel-min", 0, "earliest client cancellation")
	fs.DurationVar(&c.CancelMax, "cancel-max", 500*time.Millisecond, "latest client cancellation")
	fs.Float64Var(&c.SessionRate, "session-rate", 0, "fraction of conversations using X-Tingly-Infer-Session")
	fs.IntVar(&c.Turns, "turns", 4, "maximum turns per session conversation")
	fs.IntVar(&c.Tenants, "tenants", 1, "tenants for identity headers")
	fs.IntVar(&c.Users, "users", 0, "users per run for identity headers (0 sends none; requires -trust-identity)")
	fs.DurationVar(&c.Timeout, "timeout", 2*time.Minute, "per-request timeout")
	fs.Uint64Var(&c.Seed, "seed", 1, "plan seed")
	fs.BoolVar(&c.DryRun, "dry-run", false, "print the plan and exit without sending requests")
	fs.BoolVar(&c.JSON, "json", false, "print the report as JSON")
	fs.BoolVar(&c.Quiet, "quiet", false, "no progress line")
	if err := fs.Parse(args); err != nil {
		return c, err
	}
	c.Key = os.Getenv("TINGLY_INFER_API_KEY")
	rate := func(f float64) bool { return f >= 0 && f <= 1 }
	switch {
	case c.Model == "":
		return c, errors.New("-model is required")
	case c.Requests < 1 || c.Clients < 1 || c.Clients > 1024:
		return c, errors.New("-n must be positive and -c 1..1024")
	case !rate(c.LongRate) || !rate(c.CancelRate) || !rate(c.SessionRate):
		return c, errors.New("rates must be within 0..1")
	case c.ShortWords < 0 || c.LongWords < 0 || c.MaxTokens < 1 || c.Turns < 1 || c.Tenants < 1 || c.Users < 0:
		return c, errors.New("sizes must be nonnegative, -max-tokens, -turns and -tenants positive")
	case c.CancelMin < 0 || c.CancelMax < c.CancelMin || c.Timeout <= 0:
		return c, errors.New("need 0 <= -cancel-min <= -cancel-max and a positive -timeout")
	case c.CancelRate > 0 && c.CancelMax == 0:
		return c, errors.New("-cancel-rate needs a positive -cancel-max")
	}
	return c, nil
}

func main() {
	c, err := parse(os.Args[1:])
	if err != nil {
		if !errors.Is(err, flag.ErrHelp) {
			fmt.Fprintln(os.Stderr, "loadgen:", err)
		}
		os.Exit(2)
	}
	p := plan(c)
	if c.DryRun {
		describe(os.Stdout, c, p)
		return
	}
	rep := execute(context.Background(), c, p, os.Stderr)
	if c.JSON {
		json.NewEncoder(os.Stdout).Encode(rep)
		return
	}
	fmt.Printf("requests=%d ok=%d in %.2fs: %.2f req/s, %.1f completion tok/s, cache hits %d\n",
		rep.Requests, rep.OK, rep.Seconds, rep.RequestsPerSec, rep.TokensPerSec, rep.CacheHits)
	ttft := "ttft n/a (set -stream)"
	if c.Stream {
		ttft = fmt.Sprintf("ttft p50=%.1fms p95=%.1fms", rep.TTFTp50, rep.TTFTp95)
	}
	fmt.Printf("%s  latency p50=%.1fms p95=%.1fms\n", ttft, rep.Latencyp50, rep.Latencyp95)
	codes := make([]string, 0, len(rep.Status))
	for k := range rep.Status {
		codes = append(codes, k)
	}
	sort.Strings(codes)
	for _, k := range codes {
		fmt.Printf("  %s: %d\n", k, rep.Status[k])
	}
	if rep.OK == 0 {
		os.Exit(1)
	}
}
