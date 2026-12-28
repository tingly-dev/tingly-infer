package main

import (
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
	"runtime"
	"strings"
	"time"
)

// RealServe starts the built binary on a free port, waits for /healthz, sends
// a chat and a json_object request, reads the placement and stops the server.
func RealServe(ctx context.Context, e *Env, args []string, logPath string) (*ServeOutcome, error) {
	port, err := freePort()
	if err != nil {
		return nil, err
	}
	if err := os.MkdirAll(filepath.Dir(logPath), 0o755); err != nil {
		return nil, err
	}
	logf, err := os.Create(logPath)
	if err != nil {
		return nil, err
	}
	defer logf.Close()
	argv := append(append([]string{}, args...), "-port", fmt.Sprint(port))
	fmt.Fprintf(logf, "$ %s %s\n", e.Bin, strings.Join(argv, " "))
	cmd := exec.Command(e.Bin, argv...)
	cmd.Dir = e.Root
	cmd.Env = e.BaseEnv
	cmd.Stdout, cmd.Stderr = logf, logf
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	exited := make(chan error, 1)
	go func() { exited <- cmd.Wait() }()
	out := &ServeOutcome{}
	stop := func() error {
		if runtime.GOOS == "windows" {
			_ = cmd.Process.Kill()
		} else {
			_ = cmd.Process.Signal(os.Interrupt)
		}
		select {
		case <-exited:
			out.Key = append(out.Key, "server stopped")
			return nil
		case <-time.After(30 * time.Second):
			_ = cmd.Process.Kill()
			<-exited
			return errors.New("server did not stop within 30s after an interrupt; killed")
		}
	}
	base := fmt.Sprintf("http://127.0.0.1:%d", port)
	client := &http.Client{Timeout: 5 * time.Minute}
	run := func() error {
		deadline := time.Now().Add(5 * time.Minute)
		for {
			select {
			case err := <-exited:
				exited <- err
				return fmt.Errorf("server exited before it was ready: %v", err)
			case <-ctx.Done():
				return ctx.Err()
			default:
			}
			if resp, err := (&http.Client{Timeout: 2 * time.Second}).Get(base + "/healthz"); err == nil {
				resp.Body.Close()
				if resp.StatusCode == http.StatusOK {
					break
				}
			}
			if time.Now().After(deadline) {
				return errors.New("server not ready on /healthz within 5 minutes")
			}
			time.Sleep(500 * time.Millisecond)
		}
		id, err := modelID(client, base)
		if err != nil {
			return fmt.Errorf("/v1/models: %w", err)
		}
		q, _ := json.Marshal(id)
		start := time.Now()
		text, err := chat(client, base, `{"model":`+string(q)+`,"messages":[{"role":"user","content":"hi"}],"max_tokens":16}`)
		if err != nil {
			return fmt.Errorf("chat: %w", err)
		}
		out.Key = append(out.Key, fmt.Sprintf("chat (%s): %q", time.Since(start).Round(time.Millisecond), text))
		start = time.Now()
		text, err = chat(client, base, `{"model":`+string(q)+`,"max_tokens":64,"messages":[{"role":"user","content":"Return JSON with key ok=true"}],"response_format":{"type":"json_object"}}`)
		if err != nil {
			return fmt.Errorf("json_object: %w", err)
		}
		// The simulated engine emits filler text; only a real engine is held
		// to valid JSON.
		if !e.Preset.Simulated && !json.Valid([]byte(text)) {
			return fmt.Errorf("json_object returned invalid JSON: %q", text)
		}
		out.Key = append(out.Key, fmt.Sprintf("json_object (%s): %s", time.Since(start).Round(time.Millisecond), text))
		resp, err := client.Get(base + "/healthz")
		if err != nil {
			return fmt.Errorf("healthz: %w", err)
		}
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		resp.Body.Close()
		var rawPlacement string
		out.Placement, rawPlacement = placement(body)
		out.Key = append(out.Key, "healthz placement: "+out.Placement)
		if rawPlacement != "" {
			out.Key = append(out.Key, splitLines(rawPlacement)...)
		}
		return nil
	}
	runErr := run()
	stopErr := stop()
	if runErr != nil {
		return out, runErr
	}
	return out, stopErr
}

func modelID(c *http.Client, base string) (string, error) {
	resp, err := c.Get(base + "/v1/models")
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	var r struct {
		Data []struct{ ID string }
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&r); err != nil || len(r.Data) == 0 {
		return "", fmt.Errorf("no model listed (HTTP %d, %v)", resp.StatusCode, err)
	}
	return r.Data[0].ID, nil
}

func chat(c *http.Client, base, body string) (string, error) {
	resp, err := c.Post(base+"/v1/chat/completions", "application/json", bytes.NewBufferString(body))
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	data, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("HTTP %d: %s", resp.StatusCode, truncate(string(data), 300))
	}
	var r struct {
		Choices []struct {
			Message struct{ Content string }
		}
	}
	if err := json.Unmarshal(data, &r); err != nil || len(r.Choices) == 0 {
		return "", fmt.Errorf("unexpected response: %s", truncate(string(data), 300))
	}
	text := strings.TrimSpace(r.Choices[0].Message.Content)
	if text == "" {
		return "", errors.New("empty completion")
	}
	return text, nil
}

// placement summarizes every "placement" object in the /healthz document,
// e.g. "CUDA0 572 MiB + CUDA1 672 MiB, host 144 MiB, offload -1, split layer".
// The second result is the raw JSON for the key lines.
func placement(body []byte) (string, string) {
	var v any
	if json.Unmarshal(body, &v) != nil {
		return "", ""
	}
	var short, raw []string
	var walk func(any)
	walk = func(x any) {
		switch t := x.(type) {
		case map[string]any:
			for _, k := range sortedKeys(t) {
				if p, ok := t[k].(map[string]any); ok && k == "placement" {
					b, _ := json.Marshal(p)
					raw = append(raw, string(b))
					short = append(short, summarizePlacement(p))
					continue
				}
				walk(t[k])
			}
		case []any:
			for _, y := range t {
				walk(y)
			}
		}
	}
	walk(v)
	if len(short) == 0 {
		return "none reported (CPU only)", ""
	}
	return strings.Join(short, "; "), strings.Join(raw, "\n")
}

func summarizePlacement(p map[string]any) string {
	var devs []string
	if list, ok := p["devices"].([]any); ok {
		for _, d := range list {
			if m, ok := d.(map[string]any); ok {
				devs = append(devs, fmt.Sprintf("%v %v MiB", m["name"], num(m["estimated_mib"])))
			}
		}
	}
	parts := []string{}
	if len(devs) > 0 {
		parts = append(parts, strings.Join(devs, " + "))
	} else if lvl, ok := p["level"]; ok {
		parts = append(parts, fmt.Sprint(lvl))
	}
	if h, ok := p["host_mib"]; ok {
		parts = append(parts, fmt.Sprintf("host %v MiB", num(h)))
	}
	if o, ok := p["offload_layers"]; ok {
		parts = append(parts, fmt.Sprintf("offload %v", num(o)))
	}
	for _, k := range []string{"split_mode", "kv_placement"} {
		if v, ok := p[k]; ok && v != "" {
			parts = append(parts, strings.TrimSuffix(k, "_mode")+" "+fmt.Sprint(v))
		}
	}
	return strings.Join(parts, ", ")
}

func num(v any) any {
	if f, ok := v.(float64); ok && f == float64(int64(f)) {
		return int64(f)
	}
	return v
}

func freePort() (int, error) {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, err
	}
	defer l.Close()
	return l.Addr().(*net.TCPAddr).Port, nil
}
