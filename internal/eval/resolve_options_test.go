package eval

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/catalog"
	"github.com/tingly-dev/tingly-infer/internal/modelfetch"
)

func isolatedModelEnv(t *testing.T) string {
	t.Helper()
	root := t.TempDir()
	t.Setenv("HOME", root)
	t.Setenv("TINGLY_INFER_DIR", filepath.Join(root, "install"))
	t.Setenv("HF_HUB_CACHE", filepath.Join(root, "hub-cache"))
	t.Setenv("HF_HOME", "")
	t.Setenv("XDG_CACHE_HOME", "")
	t.Setenv("HF_HUB_OFFLINE", "")
	t.Setenv("TINGLY_QWEN", "")
	return root
}

func TestResolveModelWithPullFetchesPinnedCatalogFile(t *testing.T) {
	root := isolatedModelEnv(t)
	cat, err := catalog.Load()
	if err != nil {
		t.Fatal(err)
	}
	model, ok := cat.Get("qwen2.5-0.5b")
	if !ok {
		t.Fatal("catalog missing qwen2.5-0.5b")
	}
	primary, _ := model.Primary()
	var got []modelfetch.Request
	var logged []string
	opts := ResolveOptions{
		Pull: true,
		Logf: func(format string, args ...any) {
			logged = append(logged, strings.TrimSpace(fmt.Sprintf(format, args...)))
		},
		Fetch: func(ctx context.Context, reqs []modelfetch.Request, progress func(modelfetch.Progress)) ([]modelfetch.Result, error) {
			got = append(got, reqs...)
			for _, r := range reqs {
				if err := os.MkdirAll(filepath.Dir(r.Dest), 0o755); err != nil {
					return nil, err
				}
				if err := os.WriteFile(r.Dest, []byte("weights"), 0o644); err != nil {
					return nil, err
				}
				if progress != nil {
					progress(modelfetch.Progress{Index: 1, Total: 1, Repo: r.Repo, File: r.File, Dest: r.Dest, Bytes: 7, Verified: true})
				}
			}
			return []modelfetch.Result{{Dest: reqs[0].Dest}}, nil
		},
	}
	ref, err := ResolveModelWithOptions(context.Background(), "qwen2.5-0.5b", nil, opts)
	if err != nil {
		t.Fatalf("ResolveModelWithOptions: %v", err)
	}
	wantDest := filepath.Join(root, "install", "models", "qwen2.5-0.5b", primary.Dest)
	if ref.Path != wantDest || ref.Source != "fetched" || ref.Catalog != "qwen2.5-0.5b" {
		t.Fatalf("ref = %+v, want path %s source fetched", ref, wantDest)
	}
	if len(got) != 1 {
		t.Fatalf("fetch requests = %d", len(got))
	}
	r := got[0]
	if r.Repo != primary.Repo || r.Revision != primary.Revision || r.File != primary.Path || r.SHA256 != primary.SHA256 || r.MaxBytes != primary.Size || r.Offline {
		t.Fatalf("fetch request = %+v, want pinned catalog file %+v", r, primary)
	}
	joined := strings.Join(logged, "\n")
	if !strings.Contains(joined, "fetching pinned") || !strings.Contains(joined, "sha256 ok") {
		t.Fatalf("logs = %v", logged)
	}
}

func TestResolveModelWithPullDryRunDoesNotFetch(t *testing.T) {
	isolatedModelEnv(t)
	called := false
	var logged []string
	opts := ResolveOptions{
		Pull:   true,
		DryRun: true,
		Logf:   func(format string, args ...any) { logged = append(logged, format) },
		Fetch: func(context.Context, []modelfetch.Request, func(modelfetch.Progress)) ([]modelfetch.Result, error) {
			called = true
			return nil, errors.New("must not fetch in dry-run")
		},
	}
	ref, err := ResolveModelWithOptions(context.Background(), "qwen2.5-0.5b", nil, opts)
	if err != nil {
		t.Fatalf("ResolveModelWithOptions dry-run: %v", err)
	}
	if called {
		t.Fatal("dry-run called fetch")
	}
	if ref.Source != "planned" || !strings.Contains(ref.Path, filepath.Join("models", "qwen2.5-0.5b", "model.gguf")) {
		t.Fatalf("ref = %+v", ref)
	}
	if len(logged) == 0 || !strings.Contains(logged[0], "would fetch pinned") {
		t.Fatalf("logs = %v", logged)
	}
}

func TestResolveModelWithPullOfflineDoesNotFetch(t *testing.T) {
	isolatedModelEnv(t)
	called := false
	opts := ResolveOptions{
		Pull:    true,
		Offline: true,
		Fetch: func(context.Context, []modelfetch.Request, func(modelfetch.Progress)) ([]modelfetch.Result, error) {
			called = true
			return nil, errors.New("must not fetch offline")
		},
	}
	_, err := ResolveModelWithOptions(context.Background(), "qwen2.5-0.5b", nil, opts)
	if err == nil || !IsModelNotFound(err) {
		t.Fatalf("err = %v, want ModelNotFoundError", err)
	}
	if !strings.Contains(err.Error(), "offline") || !strings.Contains(err.Error(), "setup") {
		t.Fatalf("offline error lacks hint: %v", err)
	}
	if called {
		t.Fatal("offline called fetch")
	}

	// HF_HUB_OFFLINE=1 also disables auto-fetch.
	t.Setenv("HF_HUB_OFFLINE", "1")
	_, err = ResolveModelWithOptions(context.Background(), "qwen2.5-0.5b", nil, ResolveOptions{
		Pull: true,
		Fetch: func(context.Context, []modelfetch.Request, func(modelfetch.Progress)) ([]modelfetch.Result, error) {
			called = true
			return nil, errors.New("must not fetch with HF_HUB_OFFLINE")
		},
	})
	if err == nil || !IsModelNotFound(err) || called {
		t.Fatalf("HF_HUB_OFFLINE: err=%v called=%v", err, called)
	}
}

func TestResolveModelWithoutPullDoesNotFetch(t *testing.T) {
	isolatedModelEnv(t)
	_, err := ResolveModelWithOptions(context.Background(), "qwen2.5-0.5b", nil, ResolveOptions{
		Fetch: func(context.Context, []modelfetch.Request, func(modelfetch.Progress)) ([]modelfetch.Result, error) {
			t.Fatal("fetch called without Pull")
			return nil, nil
		},
	})
	if err == nil || !IsModelNotFound(err) {
		t.Fatalf("err = %v, want ModelNotFoundError", err)
	}
}
