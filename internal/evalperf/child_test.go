package evalperf

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

// TestMain doubles as the child process entry point for spawnChild tests.
// spawnChild re-executes os.Executable() with -eval-child; when the marker
// environment variable is set, write a ready file and flood stdout/stderr
// concurrently so the parent's output capture is exercised under -race.
func TestMain(m *testing.M) {
	if os.Getenv("EVALPERF_TEST_CHILD") == "1" {
		os.Exit(runEvalperfTestChild())
	}
	os.Exit(m.Run())
}

func runEvalperfTestChild() int {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, "evalperf test child: missing config path")
		return 2
	}
	cfgPath := os.Args[len(os.Args)-1]
	data, err := os.ReadFile(cfgPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "evalperf test child: read config: %v\n", err)
		return 2
	}
	var cfg childConfig
	if err := json.Unmarshal(data, &cfg); err != nil {
		fmt.Fprintf(os.Stderr, "evalperf test child: decode config: %v\n", err)
		return 2
	}
	if err := writeJSONFile(cfg.ReadyPath, readyInfo{ReadyUnixNano: time.Now().UnixNano(), OpenMS: 1}); err != nil {
		fmt.Fprintf(os.Stderr, "evalperf test child: write ready: %v\n", err)
		return 2
	}
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		for i := 0; i < 200; i++ {
			fmt.Fprintf(os.Stdout, "child-stdout-%03d\n", i)
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < 200; i++ {
			fmt.Fprintf(os.Stderr, "child-stderr-%03d\n", i)
		}
	}()
	wg.Wait()
	return 0
}

func TestSpawnChildVerboseOutputIsRaceFree(t *testing.T) {
	t.Setenv("EVALPERF_TEST_CHILD", "1")
	dir := t.TempDir()
	cfg := childConfig{Mode: "measure", Options: DefaultOptions(), ReadyPath: filepath.Join(dir, "ready.json")}
	var stderr bytes.Buffer
	ready, orderMS, err := spawnChild(cfg, DefaultOptions(), dir, "test-child", time.Minute, true, &stderr)
	if err != nil {
		t.Fatalf("spawnChild: %v\nstderr: %s", err, stderr.String())
	}
	if ready.ReadyUnixNano == 0 || ready.OpenMS <= 0 {
		t.Fatalf("ready = %+v", ready)
	}
	if orderMS < 0 {
		t.Fatalf("orderMS = %v", orderMS)
	}
	if !strings.Contains(stderr.String(), "child-stderr-") {
		t.Fatalf("verbose stderr did not receive child stderr: %q", stderr.String())
	}
}

func TestLockedBufferConcurrentWriters(t *testing.T) {
	var b lockedBuffer
	var wg sync.WaitGroup
	for w := 0; w < 8; w++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := 0; i < 100; i++ {
				fmt.Fprintf(&b, "%d:%d\n", id, i)
			}
		}(w)
	}
	wg.Wait()
	if got := strings.Count(b.String(), "\n"); got != 800 {
		t.Fatalf("wrote %d lines, want 800", got)
	}
}
