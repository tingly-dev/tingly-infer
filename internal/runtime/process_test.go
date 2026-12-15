package runtime

import (
	"runtime"
	"strings"
	"testing"
)

// TestProcessMetrics verifies the process-wide gauges are present in every
// exposition and that the procfs-backed values are populated on Linux.
func TestProcessMetrics(t *testing.T) {
	var b strings.Builder
	if err := writeMetrics(&b, nil); err != nil {
		t.Fatal(err)
	}
	samples := parseMetrics(t, b.String())
	for _, name := range []string{
		"tingly_infer_process_goroutines",
		"tingly_infer_process_heap_alloc_bytes",
		"tingly_infer_process_heap_sys_bytes",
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
	if runtime.GOOS == "linux" {
		if v := metricValue(t, samples, "tingly_infer_process_rss_bytes"); v <= 0 {
			t.Fatalf("rss = %v", v)
		}
		if v := metricValue(t, samples, "tingly_infer_process_open_fds"); v < 1 {
			t.Fatalf("open fds = %v", v)
		}
	}
}
