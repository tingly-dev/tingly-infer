package runtime

import (
	goruntime "runtime"
	rmetrics "runtime/metrics"

	"github.com/tingly-dev/tingly-infer/internal/observe"
)

// addProcessMetrics writes process-wide gauges once per exposition. They let a
// soak or scrape watch goroutines, live heap, resident bytes and file
// descriptors without a side channel. RSS comes from procfs on Linux and
// proc_pid_rusage on macOS; open fds are procfs-only and zero elsewhere. The
// heap figure comes from runtime/metrics, which does not stop the world the
// way ReadMemStats does.
func addProcessMetrics(x *observe.Exposition) {
	sample := []rmetrics.Sample{{Name: "/memory/classes/heap/objects:bytes"}}
	rmetrics.Read(sample)
	var heap uint64
	if sample[0].Value.Kind() == rmetrics.KindUint64 {
		heap = sample[0].Value.Uint64()
	}
	x.Gauge("tingly_infer_process_goroutines", "Live goroutines in the worker process.", float64(goruntime.NumGoroutine()))
	x.Gauge("tingly_infer_process_heap_alloc_bytes", "Live allocated Go heap objects.", float64(heap))
	x.Gauge("tingly_infer_process_rss_bytes", "Resident set size of the process; zero when unavailable.", float64(processRSSBytes()))
	x.Gauge("tingly_infer_process_open_fds", "Open file descriptors reported by procfs; zero when unavailable.", float64(processOpenFDs()))
}
