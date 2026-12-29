package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer"
	applog "github.com/tingly-dev/tingly-infer/internal/log"
)

// lockedBuffer is a string buffer safe for the logger and the test to share.
type lockedBuffer struct {
	mu  sync.Mutex
	buf strings.Builder
}

func (b *lockedBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.WriteString(string(p))
}

func (b *lockedBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

// captureLog routes the process logger into a buffer for one test, so an
// expected error path (a forced exit) is asserted instead of printed as
// error-level noise in the check output.
func captureLog(t *testing.T) *lockedBuffer {
	t.Helper()
	buf := &lockedBuffer{}
	l, err := applog.New(buf, "text", "info")
	if err != nil {
		t.Fatal(err)
	}
	old := applog.Default()
	applog.SetDefault(l)
	t.Cleanup(func() { applog.SetDefault(old) })
	return buf
}

// wantForcedExitLog asserts the forced-exit path logged both error events.
func wantForcedExitLog(t *testing.T, logs *lockedBuffer, grace string) {
	t.Helper()
	got := logs.String()
	for _, want := range []string{"msg=drain_grace_exceeded grace=" + grace, "msg=forced_exit"} {
		if !strings.Contains(got, want) {
			t.Errorf("log lacks %q:\n%s", want, got)
		}
	}
}

func authorized(t *testing.T, client *http.Client, method, url, key string) *http.Request {
	t.Helper()
	req, err := http.NewRequest(method, url, nil)
	if err != nil {
		t.Fatal(err)
	}
	if key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
	return req
}

func doJSON(t *testing.T, client *http.Client, method, url, key string) (int, map[string]any, http.Header) {
	t.Helper()
	resp, err := client.Do(authorized(t, client, method, url, key))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var body map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&body); err != nil {
		t.Fatalf("%s %s: %v", method, url, err)
	}
	return resp.StatusCode, body, resp.Header
}

func waitStatus(t *testing.T, client *http.Client, url, key string, want int) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for {
		resp, err := client.Do(authorized(t, client, "GET", url, key))
		if err == nil {
			resp.Body.Close()
			if resp.StatusCode == want {
				return
			}
		}
		if time.Now().After(deadline) {
			t.Fatalf("GET %s did not reach %d", url, want)
		}
		time.Sleep(5 * time.Millisecond)
	}
}

// streamHandler serves one SSE request that waits for release, plus health.
func streamHandler(started, release chan struct{}) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/healthz":
			w.Header().Set("Content-Type", "application/json")
			fmt.Fprint(w, `{"status":"ready","models":{"m":{"state":"idle"}}}`)
		case "/v1/chat/completions":
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			fmt.Fprint(w, "data: first\n\n")
			http.NewResponseController(w).Flush()
			close(started)
			<-release
			fmt.Fprint(w, "data: last\n\ndata: [DONE]\n\n")
		default:
			http.NotFound(w, r)
		}
	})
}

func TestDrainWaitsForStream(t *testing.T) {
	started, release := make(chan struct{}), make(chan struct{})
	d := newDrain(5*time.Second, nil)
	h := infer.RequireBearer(withDrain(streamHandler(started, release), d, true), "key")
	ts := httptest.NewServer(h)
	defer ts.Close()
	client := ts.Client()

	streamDone := make(chan string, 1)
	go func() {
		resp, err := client.Do(authorized(t, client, "POST", ts.URL+"/v1/chat/completions", "key"))
		if err != nil {
			streamDone <- "request error: " + err.Error()
			return
		}
		defer resp.Body.Close()
		b, _ := io.ReadAll(resp.Body)
		streamDone <- string(b)
	}()
	<-started

	if code, body, _ := doJSON(t, client, "GET", ts.URL+"/readyz", "key"); code != 200 || body["ready"] != true {
		t.Fatalf("ready before drain: %d %v", code, body)
	}

	drainDone := make(chan map[string]any, 1)
	go func() {
		_, body, _ := doJSON(t, client, "POST", ts.URL+"/admin/drain?grace=5s", "key")
		drainDone <- body
	}()
	waitStatus(t, client, ts.URL+"/readyz", "key", http.StatusServiceUnavailable)

	// A new inference request is refused with Retry-After, while health and
	// discovery stay available.
	resp, err := client.Do(authorized(t, client, "POST", ts.URL+"/v1/chat/completions", "key"))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusServiceUnavailable || resp.Header.Get("Retry-After") == "" {
		t.Fatalf("new request during drain: %d %q", resp.StatusCode, resp.Header.Get("Retry-After"))
	}
	if code, _, _ := doJSON(t, client, "GET", ts.URL+"/healthz", "key"); code != 200 {
		t.Fatal("healthz closed during drain", code)
	}
	// Models remain discoverable during a drain.
	if resp, err := client.Do(authorized(t, client, "GET", ts.URL+"/v1/models", "key")); err != nil || resp.StatusCode == http.StatusServiceUnavailable {
		t.Fatalf("models during drain: %v %v", err, resp)
	} else {
		resp.Body.Close()
		// The fake handler does not serve models; reaching it at all (404)
		// proves the drain gate let the probe through.
	}

	close(release)
	stream := <-streamDone
	if !strings.Contains(stream, "[DONE]") || !strings.Contains(stream, "last") {
		t.Fatalf("stream did not finish: %q", stream)
	}
	body := <-drainDone
	if body["status"] != "drained" || body["drained"] != true {
		t.Fatalf("drain answer: %v", body)
	}
	if code, _, _ := doJSON(t, client, "GET", ts.URL+"/readyz", "key"); code != http.StatusServiceUnavailable {
		t.Fatal("readyz became ready again after draining")
	}
}

func TestDrainAbortCancels(t *testing.T) {
	started, canceled := make(chan struct{}), make(chan struct{})
	next := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		http.NewResponseController(w).Flush()
		close(started)
		<-r.Context().Done()
		close(canceled)
	})
	d := newDrain(2*time.Second, nil)
	ts := httptest.NewServer(withDrain(next, d, true))
	defer ts.Close()
	client := ts.Client()

	go func() {
		resp, err := client.Do(authorized(t, client, "POST", ts.URL+"/v1/chat/completions", ""))
		if err == nil {
			io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
		}
	}()
	<-started

	if code, body, _ := doJSON(t, client, "POST", ts.URL+"/admin/drain?grace=0", ""); code != 200 || body["status"] != "draining" || body["inflight"].(float64) != 1 {
		t.Fatalf("drain start: %d %v", code, body)
	}
	code, body, _ := doJSON(t, client, "POST", ts.URL+"/admin/drain?abort=1", "")
	if code != 200 || body["status"] != "aborted" || body["canceled_now"].(float64) < 1 {
		t.Fatalf("abort: %d %v", code, body)
	}
	select {
	case <-canceled:
	case <-time.After(3 * time.Second):
		t.Fatal("in-flight request was not canceled")
	}
	// The canceled request is accounted for and a later drain reports empty.
	code, body, _ = doJSON(t, client, "POST", ts.URL+"/admin/drain?grace=2s", "")
	if code != 200 || body["status"] != "drained" || body["inflight"].(float64) != 0 {
		t.Fatalf("drain after abort: %d %v", code, body)
	}
}

func TestDrainMetrics(t *testing.T) {
	base := func(w io.Writer) error { _, err := fmt.Fprintln(w, "tingly_infer_base 1"); return err }
	d := newDrain(time.Second, base)
	d.Begin()
	if n := d.Abort(); n != 0 {
		t.Fatal(n)
	}
	d.recordKilled(2)
	ts := httptest.NewServer(withDrain(http.NotFoundHandler(), d, false))
	defer ts.Close()
	resp, err := ts.Client().Get(ts.URL + "/metrics")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	text := string(b)
	for _, want := range []string{
		"tingly_infer_base 1",
		"tingly_infer_draining 1",
		`tingly_infer_drain_inflight_requests 0`,
		"tingly_infer_drain_starts_total 1",
		"tingly_infer_drain_aborts_total 1",
		"tingly_infer_drain_workers_killed_total 2",
	} {
		if !strings.Contains(text, want) {
			t.Fatalf("metrics missing %q:\n%s", want, text)
		}
	}
}

func TestDrainRequiresBearer(t *testing.T) {
	d := newDrain(time.Second, nil)
	h := infer.RequireBearer(withDrain(http.NotFoundHandler(), d, true), "key")
	for _, tc := range []struct {
		method, path, auth string
		want               int
	}{
		{"POST", "/admin/drain", "", 401},
		{"POST", "/admin/drain", "Bearer bad", 401},
		{"GET", "/readyz", "", 401},
		{"GET", "/readyz", "Bearer key", 200},
	} {
		r := httptest.NewRequest(tc.method, tc.path, nil)
		if tc.auth != "" {
			r.Header.Set("Authorization", tc.auth)
		}
		w := httptest.NewRecorder()
		h.ServeHTTP(w, r)
		if w.Code != tc.want {
			t.Fatalf("%s %s auth=%q: %d, want %d", tc.method, tc.path, tc.auth, w.Code, tc.want)
		}
	}
}

// serveTest starts serveUntilSignal on a loopback listener.
func serveTest(t *testing.T, h http.Handler, grace time.Duration, closeFn func() error, terminate func() int, exit func(int)) (base string, signals chan<- os.Signal, result <-chan error) {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	d := newDrain(grace, nil)
	srv := &http.Server{Handler: withDrain(h, d, false)}
	sigs := make(chan os.Signal, 1)
	done := make(chan error, 1)
	go func() { done <- serveUntilSignal(srv, ln, sigs, d, grace, closeFn, terminate, exit) }()
	return "http://" + ln.Addr().String(), sigs, done
}

func TestServeDrainSignalWaitsForStream(t *testing.T) {
	started, release := make(chan struct{}), make(chan struct{})
	closed := make(chan struct{}, 1)
	base, signals, result := serveTest(t, streamHandler(started, release), 3*time.Second,
		func() error { closed <- struct{}{}; return nil }, nil, func(int) { t.Error("graceful shutdown must not force an exit") })
	client := &http.Client{}

	stream := make(chan string, 1)
	go func() {
		resp, err := client.Do(authorized(t, client, "POST", base+"/v1/chat/completions", ""))
		if err != nil {
			stream <- "error: " + err.Error()
			return
		}
		defer resp.Body.Close()
		b, _ := io.ReadAll(resp.Body)
		stream <- string(b)
	}()
	<-started
	select {
	case signals <- syscall.SIGTERM:
	case <-time.After(time.Second):
		t.Fatal("signal channel blocked")
	}
	// The stream may only finish because the drain let it run.
	close(release)
	if body := <-stream; !strings.Contains(body, "[DONE]") {
		t.Fatalf("stream lost during shutdown: %q", body)
	}
	select {
	case err := <-result:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("shutdown did not return")
	}
	select {
	case <-closed:
	default:
		t.Fatal("runtime was not closed after draining")
	}
}

func TestServeDrainSignalForcesExit(t *testing.T) {
	started := make(chan struct{})
	next := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		http.NewResponseController(w).Flush()
		close(started)
		<-r.Context().Done()
	})
	logs := captureLog(t)
	terminated := make(chan int, 1)
	exitCode := make(chan int, 1)
	base, signals, result := serveTest(t, next, 100*time.Millisecond,
		func() error { return nil },
		func() int { terminated <- 1; return 1 },
		func(code int) { exitCode <- code })
	client := &http.Client{}
	go func() {
		resp, err := client.Do(authorized(t, client, "POST", base+"/v1/chat/completions", ""))
		if err == nil {
			io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
		}
	}()
	<-started
	signals <- syscall.SIGTERM

	select {
	case code := <-exitCode:
		if code != 1 {
			t.Fatalf("forced exit code = %d", code)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("drain did not force an exit after the grace")
	}
	select {
	case <-terminated:
	default:
		t.Fatal("isolated workers were not terminated")
	}
	if err := <-result; err == nil {
		t.Fatal("forced shutdown returned nil")
	}
	wantForcedExitLog(t, logs, "100ms")
}

func TestDrainAbortCountsOnce(t *testing.T) {
	d := newDrain(time.Second, nil)
	id, ok := d.enter(func() {})
	if !ok {
		t.Fatal("not admitted")
	}
	if n := d.Abort(); n != 1 {
		t.Fatalf("first abort canceled %d", n)
	}
	if n := d.Abort(); n != 0 {
		t.Fatalf("repeated abort recounted %d requests", n)
	}
	if s := d.snapshot(); s.Canceled != 1 {
		t.Fatalf("canceled = %d", s.Canceled)
	}
	d.leave(id)
	if s := d.snapshot(); s.Inflight != 0 {
		t.Fatalf("inflight = %d", s.Inflight)
	}
}

func TestServeDrainZeroGraceForces(t *testing.T) {
	logs := captureLog(t)
	exitCode := make(chan int, 1)
	_, signals, result := serveTest(t, http.NotFoundHandler(), 0,
		func() error { t.Error("zero grace must not take the graceful path"); return nil },
		func() int { return 0 }, func(code int) { exitCode <- code })
	signals <- syscall.SIGTERM
	select {
	case code := <-exitCode:
		if code != 1 {
			t.Fatalf("exit code = %d", code)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("zero grace did not force an exit")
	}
	if err := <-result; err == nil {
		t.Fatal("zero grace returned nil")
	}
	wantForcedExitLog(t, logs, "0s")
}

func TestDrainRejectsNewWorkAfterBegin(t *testing.T) {
	d := newDrain(time.Second, nil)
	if !d.Begin() {
		t.Fatal("first Begin did not start the drain")
	}
	if d.Begin() {
		t.Fatal("second Begin restarted the drain")
	}
	if _, ok := d.enter(func() {}); ok {
		t.Fatal("admitted after Begin")
	}
	waitCtx, cancel := context.WithTimeout(t.Context(), time.Second)
	defer cancel()
	if !d.Wait(waitCtx) {
		t.Fatal("an empty drain must report drained")
	}
}
