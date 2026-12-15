package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestSelectSteps(t *testing.T) {
	registry := []step{{name: "chat"}, {name: "vision"}, {name: "serve"}}
	all, err := selectSteps(registry, "", nil)
	if err != nil || len(all) != 3 {
		t.Fatalf("all: %v %d", err, len(all))
	}
	picked, err := selectSteps(registry, "vision, serve", nil)
	if err != nil || len(picked) != 2 || picked[0].name != "vision" || picked[1].name != "serve" {
		t.Fatalf("only: %v %+v", err, picked)
	}
	defaulted, err := selectSteps(registry, "", []string{"chat"})
	if err != nil || len(defaulted) != 1 || defaulted[0].name != "chat" {
		t.Fatalf("defaults: %v %+v", err, defaulted)
	}
	if _, err := selectSteps(registry, "nope", nil); err == nil {
		t.Fatal("unknown step accepted")
	}
}

func TestModelRoleEnv(t *testing.T) {
	c := &config{Models: map[string]role{
		"qwen":  {Env: "E2E_TEST_QWEN", Default: ".local/qwen.gguf"},
		"other": {Env: "E2E_TEST_MISSING"},
	}}
	e := &env{cfg: c, root: "/repo"}
	t.Setenv("E2E_TEST_QWEN", "/models/qwen.gguf")
	path, source, ok := e.modelRole("qwen")
	if !ok || path != "/models/qwen.gguf" || source != "$E2E_TEST_QWEN" {
		t.Fatalf("env role: %q %q %t", path, source, ok)
	}
	if _, _, ok := e.modelRole("other"); ok {
		t.Fatal("role without env or default resolved")
	}
	os.Unsetenv("E2E_TEST_QWEN")
	path, _, ok = e.modelRole("qwen")
	if !ok || path != filepath.Join("/repo", ".local/qwen.gguf") {
		t.Fatalf("default role: %q %t", path, ok)
	}
}

func TestReadSSE(t *testing.T) {
	stream := strings.Join([]string{
		`data: {"choices":[{"delta":{"content":"hel"}}]}`,
		"",
		`data: {"choices":[{"delta":{"content":"lo"},"finish_reason":"stop"}]}`,
		"",
		"data: [DONE]",
		"",
	}, "\n")
	stats, err := readSSE(strings.NewReader(stream))
	if err != nil {
		t.Fatal(err)
	}
	if !stats.Done || stats.Frames != 2 || stats.Text.String() != "hello" || stats.Finish != "stop" {
		t.Fatalf("stats: %+v text %q", stats, stats.Text.String())
	}
	truncated, err := readSSE(strings.NewReader(`data: {"choices":[{"delta":{"content":"x"}}]}` + "\n"))
	if err != nil || truncated.Done {
		t.Fatalf("truncated: %v %+v", err, truncated)
	}
}

func TestParseMetrics(t *testing.T) {
	body := []byte(`# HELP tingly_infer_requests_total finished requests
# TYPE tingly_infer_requests_total counter
tingly_infer_requests_total{model="qwen",outcome="ok"} 1
tingly_infer_requests_total{model="qwen",outcome="failed"} 0
tingly_infer_admission_parallel{model="qwen"} 1
`)
	values, err := parseMetrics(body)
	if err != nil {
		t.Fatal(err)
	}
	if values["tingly_infer_requests_total"] != 1 || values["tingly_infer_admission_parallel"] != 1 {
		t.Fatalf("values: %+v", values)
	}
	if _, err := parseMetrics([]byte("not a metric\n")); err == nil {
		t.Fatal("malformed exposition accepted")
	}
	if _, err := parseMetrics([]byte("# only comments\n")); err == nil {
		t.Fatal("empty exposition accepted")
	}
}
