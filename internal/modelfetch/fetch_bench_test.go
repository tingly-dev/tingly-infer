package modelfetch

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// benchFiles is a small multi-shard model. The payloads differ so hfcache
// cannot share blobs between them.
func benchFiles(shards int) map[string]string {
	files := map[string]string{
		"config.json":           `{"model_type":"bench"}`,
		"tokenizer.json":        `{"version":"1.0"}`,
		"tokenizer_config.json": `{"tokenizer_class":"Bench"}`,
	}
	for i := 1; i <= shards; i++ {
		files[fmt.Sprintf("model-%05d-of-%05d.gguf", i, shards)] =
			strings.Repeat(fmt.Sprintf("%d:", i), 32<<10)
	}
	return files
}

func benchReqs(repo, destDir string, names []string) []Request {
	reqs := make([]Request, 0, len(names))
	for _, name := range names {
		reqs = append(reqs, Request{Repo: repo, File: name, Dest: filepath.Join(destDir, filepath.Base(name))})
	}
	return reqs
}

func benchNames(files map[string]string) []string {
	names := make([]string, 0, len(files))
	for name := range files {
		names = append(names, name)
	}
	return names
}

// benchURL points hfcache at the fake hub and an empty, isolated cache home.
func benchEnv(b *testing.B, endpoint, cache string) {
	b.Helper()
	home := b.TempDir()
	os.Setenv("HOME", home)
	os.Setenv("XDG_CACHE_HOME", filepath.Join(home, "xdg"))
	os.Setenv("HF_ENDPOINT", endpoint)
	os.Setenv("HF_HUB_CACHE", cache)
	os.Setenv("HF_HOME", "")
	os.Setenv("HF_HUB_OFFLINE", "")
	os.Setenv("HF_TOKEN", "")
}

func benchDownload(b *testing.B, batched, cacheFirst bool, shards int) {
	const repo = "bench/model"
	files := benchFiles(shards)
	hub, srv := startBatchHub(b, repo, files)
	hub.latency = 40 * time.Millisecond
	names := benchNames(files)
	var total int64
	for _, body := range files {
		total += int64(len(body))
	}

	cache := b.TempDir()
	benchEnv(b, srv.URL, cache)
	if cacheFirst {
		// Warm the hub cache once; every iteration then publishes from it.
		if _, err := FetchMany(context.Background(), benchReqs(repo, b.TempDir(), names), nil); err != nil {
			b.Fatal(err)
		}
	}
	b.SetBytes(total)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if !cacheFirst {
			// A cold iteration starts with an empty hub cache; reusing one would
			// turn every iteration after the first into a cache hit.
			os.Setenv("HF_HUB_CACHE", b.TempDir())
		}
		dest := b.TempDir()
		reqs := benchReqs(repo, dest, names)
		if batched {
			if _, err := FetchMany(context.Background(), reqs, nil); err != nil {
				b.Fatal(err)
			}
			continue
		}
		for _, req := range reqs {
			if _, err := Fetch(context.Background(), req); err != nil {
				b.Fatal(err)
			}
		}
	}
}

// BenchmarkPerFileDownload is the shipped behavior before batching: each file
// of the repository is a separate resolver call. Sub-benchmarks distinguish a
// cold cache (fake server latency) from a warm one.
func BenchmarkPerFileDownload(b *testing.B) {
	b.Run("cold", func(b *testing.B) { benchDownload(b, false, false, 4) })
	b.Run("cache", func(b *testing.B) { benchDownload(b, false, true, 4) })
}

// BenchmarkBatchedDownload passes the same files in one FetchMany call, so the
// repository is resolved once and hfcache downloads its shards concurrently.
func BenchmarkBatchedDownload(b *testing.B) {
	b.Run("cold", func(b *testing.B) { benchDownload(b, true, false, 4) })
	b.Run("cache", func(b *testing.B) { benchDownload(b, true, true, 4) })
}
