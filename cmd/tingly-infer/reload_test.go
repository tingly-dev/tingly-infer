package main

import (
	"errors"
	"flag"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer"
)

const reloadService = `apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata: {name: local}
spec:
  server: {port: 18200}
  runtime: {parallel: 2, context: 1024}
  resources: {maxLoaded: 2}
  models:
    - {id: chat, path: chat.gguf}
`

// startReloader mirrors the startup path: CLI flags, then the file.
func startReloader(t *testing.T, body string, cli map[string]string) *serviceReloader {
	t.Helper()
	path := filepath.Join(t.TempDir(), "service.yaml")
	if err := os.WriteFile(path, []byte(body), 0600); err != nil {
		t.Fatal(err)
	}
	fs := flag.NewFlagSet("start", flag.ContinueOnError)
	var opts infer.CPUOptions
	s := defineServiceFlags(fs, &opts)
	for k, v := range cli {
		if err := fs.Set(k, v); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := readConfig(path, fs); err != nil {
		t.Fatal(err)
	}
	if s.lib == "" {
		s.lib = "auto"
	}
	return &serviceReloader{path: path, cli: cli, start: *s, base: opts}
}

func (s *serviceReloader) rewrite(t *testing.T, body string) {
	t.Helper()
	if err := os.WriteFile(s.path, []byte(body), 0600); err != nil {
		t.Fatal(err)
	}
}

func TestReloadConfig(t *testing.T) {
	s := startReloader(t, reloadService, map[string]string{"queue": "3"})
	configs, maxLoaded, policy, err := s.prepare()
	if err != nil || len(configs) != 1 || maxLoaded != 2 || configs[0].Options.Parallel != 2 || configs[0].Options.Queue != 3 {
		t.Fatal(configs, maxLoaded, err)
	}
	if policy != infer.DefaultReloadPolicy {
		t.Fatal("omitted spec.reload must use the default policy", policy)
	}
	// The reload policy is live and validated like other fields.
	s.rewrite(t, strings.Replace(reloadService, "  models:", "  reload: {wait: 5s, inPlace: false}\n  models:", 1))
	if _, _, policy, err = s.prepare(); err != nil || policy != (infer.ReloadPolicy{Wait: 5 * time.Second}) {
		t.Fatal(policy, err)
	}
	// Model and runtime fields change live. The CLI -queue still wins.
	s.rewrite(t, strings.Replace(strings.Replace(reloadService, "parallel: 2", "parallel: 4, queue: 9", 1),
		"    - {id: chat, path: chat.gguf}", "    - {id: chat, path: chat.gguf}\n    - {id: code, path: code.gguf, lifecycle: {keepAlive: 5m}}", 1))
	configs, _, _, err = s.prepare()
	if err != nil || len(configs) != 2 || configs[1].ID != "code" || configs[0].Options.Parallel != 4 || configs[0].Options.Queue != 3 {
		t.Fatal(configs, err)
	}
	if configs[1].Path != filepath.Join(filepath.Dir(s.path), "code.gguf") {
		t.Fatal(configs[1].Path)
	}
	// The removed binding selector is rejected from the file with a message
	// that names the replacement.
	ownS := startReloader(t, reloadService, map[string]string{"lib": "/opt/llama"})
	ownS.rewrite(t, strings.Replace(reloadService, "parallel: 2", "parallel: 2, llamaBinding: own", 1))
	if _, _, _, err := ownS.prepare(); err == nil || !errors.Is(err, infer.ErrBindingRemoved) {
		t.Fatalf("file binding selector: %v", err)
	}
	// An explicit CLI binding is rejected the same way. Set it on the
	// reloader directly: startReloader applies flags through the same parser
	// that now refuses them.
	ownS = startReloader(t, reloadService, map[string]string{"lib": "/opt/llama"})
	ownS.cli["llama-binding"] = "yzma"
	if _, _, _, err := ownS.prepare(); err == nil || !errors.Is(err, infer.ErrBindingRemoved) {
		t.Fatalf("flag binding selector: %v", err)
	}
	// Omitting a field returns it to the flag default, as a restart would.
	s.rewrite(t, strings.Replace(reloadService, "runtime: {parallel: 2, context: 1024}", "runtime: {}", 1))
	if configs, _, _, err = s.prepare(); err != nil || configs[0].Options.Parallel != 1 || configs[0].Options.Context != 2048 {
		t.Fatal(configs, err)
	}
	for name, body := range map[string]string{
		"port":     strings.Replace(reloadService, "port: 18200", "port: 18201", 1),
		"drain":    strings.Replace(reloadService, "port: 18200", "port: 18200, drainTimeout: 1m", 1),
		"timeout":  strings.Replace(reloadService, "port: 18200", "port: 18200, timeout: 1m", 1),
		"observe":  strings.Replace(reloadService, "port: 18200", "port: 18200, observe: true", 1),
		"library":  strings.Replace(reloadService, "parallel: 2", "parallel: 2, library: /opt/llama", 1),
		"binding":  strings.Replace(reloadService, "parallel: 2", "parallel: 2, llamaBinding: other", 1),
		"device":   strings.Replace(reloadService, "maxLoaded: 2", "maxLoaded: 2, deviceMiB: 4096", 1),
		"typo":     strings.Replace(reloadService, "parallel: 2", "paralel: 2", 1),
		"parallel": strings.Replace(reloadService, "parallel: 2", "parallel: 0", 1),
		"limit":    strings.Replace(reloadService, "maxLoaded: 2", "maxLoaded: -1", 1),
		"models":   strings.Replace(reloadService, "    - {id: chat, path: chat.gguf}", "", 1),
		"version":  strings.Replace(reloadService, "v1alpha1", "v1", 1),
		"wait":     strings.Replace(reloadService, "  models:", "  reload: {wait: -1s}\n  models:", 1),
	} {
		s.rewrite(t, body)
		_, _, _, err := s.prepare()
		if err == nil {
			t.Fatal(name, "accepted")
		}
		if name == "port" && !strings.Contains(err.Error(), "spec.server.port cannot change without a restart") {
			t.Fatal(err)
		}
	}
	// A CLI -port overrides the file, so editing the file's port is harmless.
	s = startReloader(t, reloadService, map[string]string{"port": "18100"})
	s.rewrite(t, strings.Replace(reloadService, "port: 18200", "port: 18201", 1))
	if _, _, _, err := s.prepare(); err != nil {
		t.Fatal(err)
	}
}

func TestReloadEndpointRequiresKey(t *testing.T) {
	s := startReloader(t, reloadService, nil)
	h := infer.RequireBearer(withReload(http.NotFoundHandler(), s), "key")
	for _, c := range []struct {
		method, auth string
		want         int
	}{{"POST", "", 401}, {"POST", "Bearer wrong", 401}, {"GET", "Bearer key", 404}} {
		r := httptest.NewRequest(c.method, "/admin/reload", nil)
		if c.auth != "" {
			r.Header.Set("Authorization", c.auth)
		}
		w := httptest.NewRecorder()
		h.ServeHTTP(w, r)
		if w.Code != c.want {
			t.Fatal(c, w.Code)
		}
	}
}
