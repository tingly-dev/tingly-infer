package runtime

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
)

func fakeManager(t *testing.T, max int, ids ...string) *Manager {
	t.Helper()
	m := &Manager{max: max, models: map[string]*service{}, weights: DefaultRouteWeights()}
	for _, id := range ids {
		addService(m, id, 1)
	}
	return m
}

// addService registers n fake replicas whose endpoints report device id/i.
func addService(m *Manager, id string, n int) *service {
	svc := &service{config: ModelConfig{ID: id}}
	for i := range n {
		e := &managed{svc: svc, index: i}
		device := id
		if n > 1 {
			device = fmt.Sprintf("%s%d", id, i)
		}
		e.prepare = func() (loader, error) {
			return func([]string, bool) (*endpoint, error) {
				return &endpoint{admission: scheduler.NewAdmission(1, 0, 0), deviceNames: device, close: func() error { return nil }}, nil
			}, nil
		}
		svc.replicas = append(svc.replicas, e)
		m.all = append(m.all, e)
	}
	m.models[id] = svc
	return svc
}

func (m *Manager) one(id string) *managed { return m.models[id].replicas[0] }

func TestManagerLease(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m := fakeManager(t, 1, "a", "b")
		e := m.one("a")
		e.svc.config.KeepAlive = time.Minute
		load := e.prepare
		delay := make(chan struct{})
		e.prepare = func() (loader, error) { <-delay; return load() }
		ctx, cancel := context.WithCancel(t.Context())
		done := make(chan error, 2)
		go func() { _, err := m.acquire(ctx, e); done <- err }()
		go func() { _, err := m.acquire(t.Context(), e); done <- err }()
		synctest.Wait()
		if s := m.Status()["a"]; s.Leases != 2 || s.State != "loading" {
			t.Fatal(s)
		}
		cancel()
		if !errors.Is(<-done, context.Canceled) {
			t.Fatal("lost cancellation")
		}
		close(delay)
		if err := <-done; err != nil {
			t.Fatal(err)
		}
		time.Sleep(2 * time.Minute)
		if err := m.Unload("a"); !errors.Is(err, ErrBusy) {
			t.Fatal(err)
		}
		if _, err := m.acquire(t.Context(), m.one("b")); !errors.Is(err, ErrBusy) {
			t.Fatal(err)
		}
		m.release(e)
		time.Sleep(50 * time.Second)
		if _, err := m.acquire(t.Context(), e); err != nil {
			t.Fatal(err)
		}
		m.release(e)
		time.Sleep(20 * time.Second)
		if s := m.Status()["a"]; s.State != "idle" || s.Loads != 1 {
			t.Fatal(s)
		}
		time.Sleep(time.Minute)
		synctest.Wait()
		if s := m.Status()["a"]; s.State != "registered" || s.Unloads != 1 {
			t.Fatal(s)
		}
		if _, err := m.acquire(t.Context(), e); err != nil {
			t.Fatal(err)
		}
		go func() { done <- m.Close() }()
		synctest.Wait()
		if _, err := m.acquire(t.Context(), e); !errors.Is(err, ErrClosed) {
			t.Fatal(err)
		}
		m.release(e)
		if err := <-done; err != nil {
			t.Fatal(err)
		}
		if s := m.Status()["a"]; s.Unloads != 2 || s.Loads != 2 {
			t.Fatal(s)
		}
	})
}

func TestManagerLRU(t *testing.T) {
	m := fakeManager(t, 2, "a", "b", "c")
	defer m.Close()
	use := func(id string) {
		e := m.one(id)
		if _, err := m.acquire(t.Context(), e); err != nil {
			t.Fatal(err)
		}
		m.release(e)
	}
	use("a")
	use("b")
	use("a")
	use("c")
	if m.Status()["b"].Unloads != 1 {
		t.Fatal(m.Status())
	}
	m.one("a").svc.config.Persistent = true
	use("b")
	if m.Status()["c"].Unloads != 1 {
		t.Fatal(m.Status())
	}
	if err := m.Unload("a"); err != nil {
		t.Fatal(err)
	}
}

func TestManagerPressureAndRetry(t *testing.T) {
	m := fakeManager(t, 0, "a", "b", "c")
	defer m.Close()
	for _, id := range []string{"a", "b"} {
		e := m.one(id)
		if _, err := m.acquire(t.Context(), e); err != nil {
			t.Fatal(err)
		}
		m.release(e)
	}
	c := m.one("c")
	load, _ := c.prepare()
	attempt := 0
	c.prepare = func() (loader, error) {
		return func(avoid []string, _ bool) (*endpoint, error) {
			attempt++
			switch attempt {
			case 1:
				return nil, errors.New("read failed")
			case 2:
				return nil, &memory.Pressure{Device: "b"}
			}
			return load(avoid, false)
		}, nil
	}
	if _, err := m.acquire(t.Context(), c); err == nil {
		t.Fatal("ignored load error")
	}
	if _, err := m.acquire(t.Context(), c); err != nil {
		t.Fatal(err)
	}
	m.release(c)
	s := m.Status()
	if s["a"].Unloads != 0 || s["b"].Unloads != 1 || s["c"].Failures != 1 || attempt != 3 {
		t.Fatal(s)
	}
}

// A failed cold start is published in /healthz. With no API key the loopback
// listener is reachable by every local process, so the message must not carry
// the configured model or projector path.
func TestLoadErrorHidesPaths(t *testing.T) {
	m := fakeManager(t, 0, "a")
	defer m.Close()
	e := m.one("a")
	dir := t.TempDir()
	model, projector := filepath.Join(dir, "private", "model.gguf"), filepath.Join(dir, "private", "mmproj.gguf")
	e.svc.config.Path = model
	e.svc.config.Options.MMProj = projector
	e.prepare = func() (loader, error) {
		return func([]string, bool) (*endpoint, error) {
			return nil, fmt.Errorf("llama: cannot open %s or %s", model, projector)
		}, nil
	}
	if _, err := m.acquire(t.Context(), e); err == nil {
		t.Fatal("expected a load failure")
	}
	s := m.Status()["a"]
	if s.LoadError == "" || strings.Contains(s.LoadError, dir) || !strings.Contains(s.LoadError, "<path>") {
		t.Fatalf("load error discloses a path: %q", s.LoadError)
	}
}

func TestManagedCheckpoint(t *testing.T) {
	path, lib := testassets.Getenv("TINGLY_QWEN"), testassets.Getenv("YZMA_LIB")
	if path == "" || lib == "" {
		testassets.Skip(t, "set TINGLY_QWEN and YZMA_LIB")
	}
	m, err := NewManager([]ModelConfig{{ID: "chat", Path: path, Options: CPUOptions{Library: lib, Context: 512}}}, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if m.Status()["chat"].Loads != 0 {
		t.Fatal("unexpected preload")
	}
	for i := range 2 {
		res, err := m.Chat(t.Context(), "chat", []contracts.Message{{Role: "user", Content: "Hello!"}}, contracts.ChatOptions{MaxTokens: 4}, nil)
		if err != nil || res.Text == "" {
			t.Fatal(res, err)
		}
		if err = m.Unload("chat"); err != nil {
			t.Fatal(err)
		}
		if s := m.Status()["chat"]; s.Loads != uint64(i+1) || s.Runtime != nil {
			t.Fatal(s)
		}
	}
}

func TestManagerInvalidReplacementPreservesReadyModel(t *testing.T) {
	m := fakeManager(t, 1, "good", "bad")
	defer m.Close()
	e := m.one("good")
	if _, err := m.acquire(t.Context(), e); err != nil {
		t.Fatal(err)
	}
	m.release(e)
	m.one("bad").prepare = func() (loader, error) { return nil, errors.New("changed digest") }
	if _, err := m.acquire(t.Context(), m.one("bad")); err == nil {
		t.Fatal("accepted replacement")
	}
	if s := m.Status()["good"]; s.Unloads != 0 || s.State != "idle" {
		t.Fatal(s)
	}
}
