package observe

import (
	"bufio"
	"bytes"
	"fmt"
	"io"
	"math"
	"net/http"
	"slices"
	"strconv"
	"strings"
)

// ContentType is the Prometheus text exposition format written by Exposition.
const ContentType = "text/plain; version=0.0.4; charset=utf-8"

// Serve renders write into memory first so that a failure produces a 500
// instead of a truncated exposition that a scraper would accept.
func Serve(w http.ResponseWriter, write func(io.Writer) error) {
	var b bytes.Buffer
	if err := write(&b); err != nil {
		http.Error(w, "metrics unavailable", http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", ContentType)
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Write(b.Bytes())
}

// Histogram has cumulative-ready bucket counts. Counts[i] counts observations
// in (Bounds[i-1], Bounds[i]]; the final element counts values above every
// bound, so len(Counts) == len(Bounds)+1.
type Histogram struct {
	Bounds []float64
	Counts []uint64
	Sum    float64
	Count  uint64
}

func newHistogram(bounds ...float64) Histogram {
	return NewHistogram(bounds...)
}

// NewHistogram creates a histogram with ascending bounds and a +Inf bucket.
func NewHistogram(bounds ...float64) Histogram {
	return Histogram{Bounds: bounds, Counts: make([]uint64, len(bounds)+1)}
}

func (h *Histogram) observe(v float64) { h.Observe(v) }

// Observe records one observation. NaN values are ignored.
func (h *Histogram) Observe(v float64) {
	if math.IsNaN(v) {
		return
	}
	i, _ := slices.BinarySearch(h.Bounds, v)
	h.Counts[i]++
	h.Sum += v
	h.Count++
}

func (h Histogram) clone() Histogram {
	h.Counts = slices.Clone(h.Counts)
	return h
}

// Clone returns a copy that shares no bucket storage with h.
func (h Histogram) Clone() Histogram { return h.clone() }

// Label is one name/value pair. Callers must only pass bounded values such as
// model IDs, replica indexes, device names or fixed enumerations.
type Label struct{ Name, Value string }

type series struct {
	labels []Label
	value  float64
	hist   *Histogram
}

type family struct {
	name, kind, help string
	series           []series
}

// Exposition collects metric families and writes the Prometheus text format
// with families in insertion order. It is not safe for concurrent use.
type Exposition struct {
	families []*family
	index    map[string]*family
}

func (e *Exposition) family(name, kind, help string) *family {
	if e.index == nil {
		e.index = map[string]*family{}
	}
	f := e.index[name]
	if f != nil && f.kind != kind {
		panic(fmt.Sprintf("metric %s registered as %s and %s", name, f.kind, kind))
	}
	if f == nil {
		f = &family{name: name, kind: kind, help: help}
		e.index[name] = f
		e.families = append(e.families, f)
	}
	return f
}

// Gauge adds one gauge sample.
func (e *Exposition) Gauge(name, help string, v float64, labels ...Label) {
	f := e.family(name, "gauge", help)
	f.series = append(f.series, series{labels: labels, value: v})
}

// Counter adds one counter sample. The name must end in _total.
func (e *Exposition) Counter(name, help string, v float64, labels ...Label) {
	f := e.family(name, "counter", help)
	f.series = append(f.series, series{labels: labels, value: v})
}

// Histogram adds one histogram with its _bucket, _sum and _count samples.
func (e *Exposition) Histogram(name, help string, h Histogram, labels ...Label) {
	f := e.family(name, "histogram", help)
	f.series = append(f.series, series{labels: labels, hist: &h})
}

// WriteTo writes every family. Families without samples are omitted.
func (e *Exposition) WriteTo(w io.Writer) (int64, error) {
	cw := &countWriter{w: w}
	b := bufio.NewWriter(cw)
	for _, f := range e.families {
		if len(f.series) == 0 {
			continue
		}
		b.WriteString("# HELP " + f.name + " " + escapeHelp(f.help) + "\n")
		b.WriteString("# TYPE " + f.name + " " + f.kind + "\n")
		for _, s := range f.series {
			if s.hist == nil {
				writeSample(b, f.name, s.labels, s.value)
				continue
			}
			h := s.hist
			var cum uint64
			for i, bound := range h.Bounds {
				cum += h.Counts[i]
				writeSample(b, f.name+"_bucket", append(slices.Clip(s.labels), Label{"le", formatFloat(bound)}), float64(cum))
			}
			writeSample(b, f.name+"_bucket", append(slices.Clip(s.labels), Label{"le", "+Inf"}), float64(h.Count))
			writeSample(b, f.name+"_sum", s.labels, h.Sum)
			writeSample(b, f.name+"_count", s.labels, float64(h.Count))
		}
	}
	err := b.Flush()
	return cw.n, err
}

func writeSample(b *bufio.Writer, name string, labels []Label, v float64) {
	b.WriteString(name)
	if len(labels) > 0 {
		b.WriteByte('{')
		for i, l := range labels {
			if i > 0 {
				b.WriteByte(',')
			}
			b.WriteString(l.Name + `="` + escapeLabel(l.Value) + `"`)
		}
		b.WriteByte('}')
	}
	b.WriteByte(' ')
	b.WriteString(formatFloat(v))
	b.WriteByte('\n')
}

func formatFloat(v float64) string {
	switch {
	case math.IsInf(v, 1):
		return "+Inf"
	case math.IsInf(v, -1):
		return "-Inf"
	case math.IsNaN(v):
		return "NaN"
	}
	return strconv.FormatFloat(v, 'g', -1, 64)
}

var (
	labelEscaper = strings.NewReplacer(`\`, `\\`, `"`, `\"`, "\n", `\n`)
	helpEscaper  = strings.NewReplacer(`\`, `\\`, "\n", `\n`)
)

func escapeLabel(s string) string { return labelEscaper.Replace(s) }
func escapeHelp(s string) string  { return helpEscaper.Replace(s) }

type countWriter struct {
	w io.Writer
	n int64
}

func (c *countWriter) Write(p []byte) (int, error) {
	n, err := c.w.Write(p)
	c.n += int64(n)
	return n, err
}
