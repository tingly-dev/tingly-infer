package runtime

import (
	"runtime"
	"strings"
	"testing"
)

// TestProcessMetrics verifies the process-wide gauges are present in every
// exposition and that the platform-backed values are populated on Linux
// (procfs) and macOS (proc_pid_rusage).
func TestProcessMetrics(t *testing.T) {
	var b strings.Builder
	if err := writeMetrics(&b, nil, nil); err != nil {
		t.Fatal(err)
	}
	samples := parseMetrics(t, b.String())
	for _, name := range []string{
		"tingly_infer_process_goroutines",
		"tingly_infer_process_heap_alloc_bytes",
		"tingly_infer_process_rss_bytes",
		"tingly_infer_process_open_fds",
	} {
		if !hasMetric(samples, name) {
			t.Fatalf("missing %s", name)
		}
	}
	if v := metricValue(t, samples, "tingly_infer_process_goroutines"); v < 1 {
		t.Fatalf("goroutines = %v", v)
	}
	if v := metricValue(t, samples, "tingly_infer_process_heap_alloc_bytes"); v <= 0 {
		t.Fatalf("heap alloc = %v", v)
	}
	if runtime.GOOS == "linux" || runtime.GOOS == "darwin" {
		if v := metricValue(t, samples, "tingly_infer_process_rss_bytes"); v < 1<<20 {
			t.Fatalf("rss gauge = %v bytes, want at least 1 MiB", v)
		}
		if v := processRSSBytes(); v < 1<<20 {
			t.Fatalf("processRSSBytes() = %d bytes, want at least 1 MiB", v)
		}
		if v := hostRSSBytes(); v < 1<<20 {
			t.Fatalf("hostRSSBytes() = %d bytes, want at least 1 MiB", v)
		}
	}
	if runtime.GOOS == "linux" {
		if v := metricValue(t, samples, "tingly_infer_process_open_fds"); v < 1 {
			t.Fatalf("open fds = %v", v)
		}
	}
}
