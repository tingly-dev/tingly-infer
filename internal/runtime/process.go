package runtime

import (
	goruntime "runtime"

	"github.com/tingly-dev/tingly-infer/internal/observe"
)

// addProcessMetrics writes process-wide gauges once per exposition. They let a
// soak or scrape watch goroutines, heap, resident bytes and file descriptors
// without a side channel. RSS and fd counts are zero where the platform does
// not expose them through procfs.
func addProcessMetrics(x *observe.Exposition) {
	var mem goruntime.MemStats
	goruntime.ReadMemStats(&mem)
	x.Gauge("tingly_infer_process_goroutines", "Live goroutines in the worker process.", float64(goruntime.NumGoroutine()))
	x.Gauge("tingly_infer_process_heap_alloc_bytes", "Allocated Go heap bytes, including unreleased spans.", float64(mem.HeapAlloc))
	x.Gauge("tingly_infer_process_heap_sys_bytes", "Go heap bytes obtained from the operating system.", float64(mem.HeapSys))
	x.Gauge("tingly_infer_process_rss_bytes", "Resident set size reported by procfs; zero when unavailable.", float64(processRSSBytes()))
	x.Gauge("tingly_infer_process_open_fds", "Open file descriptors reported by procfs; zero when unavailable.", float64(processOpenFDs()))
}
