package runtime

import (
	"context"
	"errors"
	"os"
	"testing"
	"testing/synctest"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

func fakeManager(t *testing.T, max int, ids ...string) *Manager {
	t.Helper()
	m := &Manager{max: max, models: map[string]*managed{}}
	for _, id := range ids {
		m.models[id] = &managed{prepare: func() (loader, error) {
			return func() (*endpoint, error) {
				return &endpoint{admission: scheduler.NewAdmission(1, 0, 0), gpuDevice: id, close: func() error { return nil }}, nil
			}, nil
		}}
	}
	return m
}

func TestManagerLease(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m := fakeManager(t, 1, "a", "b")
		e := m.models["a"]
		e.config.KeepAlive = time.Minute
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
		if _, err := m.acquire(t.Context(), m.models["b"]); !errors.Is(err, ErrBusy) {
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
		e := m.models[id]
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
	m.models["a"].config.Persistent = true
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
		e := m.models[id]
		if _, err := m.acquire(t.Context(), e); err != nil {
			t.Fatal(err)
		}
		m.release(e)
	}
	c := m.models["c"]
	load, _ := c.prepare()
	attempt := 0
	c.prepare = func() (loader, error) {
		return func() (*endpoint, error) {
			attempt++
			switch attempt {
			case 1:
				return nil, errors.New("read failed")
			case 2:
				return nil, &memory.Pressure{Device: "b"}
			}
			return load()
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

func TestManagedCheckpoint(t *testing.T) {
	path, lib := os.Getenv("TINGLY_QWEN"), os.Getenv("YZMA_LIB")
	if path == "" || lib == "" {
		t.Skip("set TINGLY_QWEN and YZMA_LIB")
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
	e := m.models["good"]
	if _, err := m.acquire(t.Context(), e); err != nil {
		t.Fatal(err)
	}
	m.release(e)
	m.models["bad"].prepare = func() (loader, error) { return nil, errors.New("changed digest") }
	if _, err := m.acquire(t.Context(), m.models["bad"]); err == nil {
		t.Fatal("accepted replacement")
	}
	if s := m.Status()["good"]; s.Unloads != 0 || s.State != "idle" {
		t.Fatal(s)
	}
}
