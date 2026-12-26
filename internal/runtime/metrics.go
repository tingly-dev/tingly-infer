package runtime

import (
	"cmp"
	"io"
	"maps"
	"slices"
	"strconv"

	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/observe"
)

// metricSource is one model replica. Labels come only from operator-controlled
// values: the model ID, the replica index and GGML device names. Request
// content, credentials, identities, prefix scopes and session keys never reach
// this type.
type metricSource struct {
	model, replica string
	managed        *ManagedStatus // lifecycle, nil outside Manager
	status         *Status        // nil while not loaded
	obs            *observe.Recorder
	image          *imageStatsState     // image counters, survive unloading
	speech         *speechStatsState    // speech counters, survive unloading
	digests        *model.DigestCache   // process-wide cache, emitted once
	budget         *memory.DeviceBudget // shared device ledger, emitted once
}

const bytesPerMiB = 1 << 20

// WriteMetrics writes the Prometheus text exposition for this runtime.
func (r *Runtime) WriteMetrics(w io.Writer) error {
	return writeEndpointMetrics(w, map[string]*endpoint{r.id: r.ep})
}

// WriteMetrics writes the Prometheus text exposition for this model.
func (m *CPU) WriteMetrics(w io.Writer) error {
	return writeEndpointMetrics(w, map[string]*endpoint{m.ID(): m.endpoint})
}

// WriteMetrics writes the Prometheus text exposition for the current model set.
func (d *Directory) WriteMetrics(w io.Writer) error {
	d.mu.Lock()
	var routes map[string]*endpoint
	if d.current != nil {
		routes = d.current.routes
	}
	src := endpointSources(routes)
	d.mu.Unlock()
	return writeMetrics(w, src, nil)
}

// WriteMetrics writes the Prometheus text exposition for every registered
// replica, loaded or not. Request histograms survive idle unloading; runtime
// counters such as admission and KV offload restart with each load.
func (m *Manager) WriteMetrics(w io.Writer) error {
	m.mu.Lock()
	var src []metricSource
	for _, id := range slices.Sorted(maps.Keys(m.models)) {
		for _, e := range m.models[id].replicas {
			s := m.replicaStatus(e)
			src = append(src, metricSource{model: id, replica: strconv.Itoa(e.index), managed: &s, status: s.Runtime, obs: e.obs, image: e.imageStats, speech: e.speechStats, digests: e.options.digestCache, budget: e.options.DeviceBudget})
		}
	}
	m.mu.Unlock()
	pressure := m.MemoryPressureStatus()
	return writeMetrics(w, src, &pressure)
}

func writeEndpointMetrics(w io.Writer, routes map[string]*endpoint) error {
	return writeMetrics(w, endpointSources(routes), nil)
}

func endpointSources(routes map[string]*endpoint) []metricSource {
	src := make([]metricSource, 0, len(routes))
	for _, id := range slices.Sorted(maps.Keys(routes)) {
		e := routes[id]
		s := e.status()
		src = append(src, metricSource{model: id, replica: "0", status: &s, obs: e.observations, image: imageStatsOf(e), speech: speechStatsOf(e), digests: e.digests, budget: e.account.Budget()})
	}
	return src
}

func imageStatsOf(e *endpoint) *imageStatsState {
	if e.image == nil {
		return nil
	}
	return e.image.stats
}

func speechStatsOf(e *endpoint) *speechStatsState {
	if e.speech == nil {
		return nil
	}
	return e.speech.stats
}

func boolGauge(b bool) float64 {
	if b {
		return 1
	}
	return 0
}

// addDigestMetrics writes the process-wide digest cache series once, without
// model labels. The cache is shared by every endpoint, so a labeled series
// would repeat the same counters per replica and break sum() aggregations.
func addDigestMetrics(x *observe.Exposition, c *model.DigestCache) {
	d := c.Stats()
	x.Gauge("tingly_infer_digest_cache_enabled", "1 when whole-file digest reuse is enabled.", boolGauge(d.Enabled))
	x.Gauge("tingly_infer_digest_cache_persistent", "1 when a cross-process digest cache file is enabled.", boolGauge(d.Persistent))
	x.Counter("tingly_infer_digest_cache_persistent_hits_total", "Persistent digest lookups that matched every key field.", float64(d.PersistentHits))
	x.Counter("tingly_infer_digest_cache_persistent_misses_total", "Persistent digest lookups that hashed because no entry matched every key field.", float64(d.PersistentMisses))
	x.Gauge("tingly_infer_digest_cache_entries", "Digests held by the process-local cache.", float64(d.Entries))
	x.Gauge("tingly_infer_digest_cache_persistent_entries", "Digests held by the cross-process cache file.", float64(d.PersistentEntries))
}

func writeMetrics(w io.Writer, sources []metricSource, pressure *MemoryPressureStatus) error {
	var x observe.Exposition
	addProcessMetrics(&x)
	addMemoryPressureMetrics(&x, pressure)
	// The digest cache is process-wide. Emit it once even when several models
	// or replicas share it, so summing counters does not multiply the real rate.
	seen := make(map[*model.DigestCache]bool, len(sources))
	for _, src := range sources {
		if src.digests != nil && !seen[src.digests] {
			seen[src.digests] = true
			addDigestMetrics(&x, src.digests)
		}
	}
	// The device ledger is shared by pointer; emit each ledger once.
	ledgers := make(map[*memory.DeviceBudget]bool)
	for _, src := range sources {
		if src.budget != nil && !ledgers[src.budget] {
			ledgers[src.budget] = true
			addDeviceBudgetMetrics(&x, src.budget)
		}
	}
	for _, src := range sources {
		addSource(&x, src)
	}
	_, err := x.WriteTo(w)
	return err
}

// addDeviceBudgetMetrics writes the shared device ledger, one series per
// stable device ID it has seen. The device label is the engine name when
// known; both labels are operator-controlled hardware identifiers.
func addDeviceBudgetMetrics(x *observe.Exposition, b *memory.DeviceBudget) {
	for _, d := range b.Snapshot() {
		l := deviceLabels(nil, d)
		x.Gauge("tingly_infer_device_budget_limit_bytes", "Device memory admission limit of the shared ledger, per device.", float64(d.Limit*bytesPerMiB), l...)
		x.Gauge("tingly_infer_device_budget_reserved_bytes", "Device memory reserved in the shared ledger by every instance, per device.", float64(d.Reserved*bytesPerMiB), l...)
	}
}

// deviceLabels appends device_id and, when the ledger knows one, the engine
// name as device.
func deviceLabels(base []observe.Label, d memory.DeviceLedger) []observe.Label {
	l := append(slices.Clip(base), observe.Label{Name: "device_id", Value: d.ID})
	if d.Name != "" {
		l = append(l, observe.Label{Name: "device", Value: d.Name})
	}
	return l
}

// addMemoryPressureMetrics writes process-wide OS memory pressure series once
// per exposition. State is a fixed enumeration; unload level and eviction kind
// are bounded labels.
func addMemoryPressureMetrics(x *observe.Exposition, s *MemoryPressureStatus) {
	if s == nil {
		return
	}
	for _, state := range []string{"off", "unknown", "normal", "pressure", "critical"} {
		x.Gauge("tingly_infer_memory_pressure_state", "1 for the current OS memory pressure state, 0 otherwise.",
			boolGauge(s.State == state), observe.Label{Name: "state", Value: state})
	}
	x.Gauge("tingly_infer_memory_pressure_available_bytes", "Host memory available according to the OS probe.", float64(s.AvailableBytes))
	x.Gauge("tingly_infer_memory_pressure_total_bytes", "Total host memory reported by the OS probe.", float64(s.TotalBytes))
	x.Gauge("tingly_infer_memory_pressure_available_ratio", "Available host memory as a fraction of total.", s.AvailablePercent/100)
	x.Counter("tingly_infer_memory_pressure_actions_total", "OS memory pressure relief rounds executed.", float64(s.Actions))
	x.Counter("tingly_infer_memory_pressure_probe_errors_total", "Failed OS memory probe reads.", float64(s.ProbeErrors))
	for _, o := range []struct {
		level string
		n     uint64
	}{{"pressure", s.UnloadsPressure}, {"critical", s.UnloadsCritical}} {
		x.Counter("tingly_infer_memory_pressure_unloads_total", "Idle model replicas unloaded by OS memory pressure, by level.",
			float64(o.n), observe.Label{Name: "level", Value: o.level})
	}
	for _, o := range []struct {
		kind string
		n    uint64
	}{{"prefix", s.PrefixEvictions}, {"offloaded", s.OffloadedEvictions}} {
		x.Counter("tingly_infer_memory_pressure_evictions_total", "Cache entries evicted by OS memory pressure, by kind.",
			float64(o.n), observe.Label{Name: "kind", Value: o.kind})
	}
	x.Counter("tingly_infer_memory_pressure_offloaded_bytes_freed_total", "Offloaded KV host bytes released by OS memory pressure.", float64(s.OffloadedBytesFreed))
}

func addSource(x *observe.Exposition, src metricSource) {
	l := []observe.Label{{Name: "model", Value: src.model}, {Name: "replica", Value: src.replica}}
	with := func(name, value string) []observe.Label {
		return append(slices.Clip(l), observe.Label{Name: name, Value: value})
	}
	g := func(name, help string, v float64) { x.Gauge("tingly_infer_"+name, help, v, l...) }
	c := func(name, help string, v float64) { x.Counter("tingly_infer_"+name+"_total", help, v, l...) }

	// Lifecycle, managed models only.
	placement := (*PlacementStatus)(nil)
	if ms := src.managed; ms != nil {
		for _, state := range stateRank {
			x.Gauge("tingly_infer_model_state", "1 for the current replica lifecycle state, 0 otherwise.", boolGauge(ms.State == state), with("state", state)...)
		}
		g("model_leases", "Requests currently holding the replica loaded.", float64(ms.Leases))
		c("model_loads", "Successful replica loads.", float64(ms.Loads))
		c("model_unloads", "Replica unloads.", float64(ms.Unloads))
		c("model_load_failures", "Failed replica loads.", float64(ms.Failures))
		g("model_last_load_duration_seconds", "Wall time of the most recent load attempt.", float64(ms.LoadMillis)/1000)
		if rt := ms.Route; rt != nil {
			for _, o := range []struct {
				name string
				n    uint64
			}{{string(routeCacheHit), rt.CacheHits}, {string(routeLeastLoaded), rt.LeastLoaded}, {string(routeAffinity), rt.Affinity}} {
				x.Counter("tingly_infer_route_decisions_total", "Successful replica routing decisions by reason.", float64(o.n), with("reason", o.name)...)
			}
			c("route_saved_tokens", "Prompt tokens a cache-hit replica route expected to reuse.", float64(rt.EstimatedSavedTokens))
		}
		placement = ms.Placement
	}

	if st := src.status; st != nil {
		g("model_loaded", "1 while the replica's weights are loaded.", 1)
		g("context_tokens", "Configured context window.", float64(st.Context))
		if kv := st.KV; kv != nil {
			g("kv_cache_bytes", "Estimated KV cache bytes for all configured contexts.", float64(kv.Bytes))
			g("kv_cache_slots", "Contexts included in the KV cache estimate.", float64(kv.Slots))
			// The label value is one of the configured f16/q8_0/q4_0 types.
			x.Gauge("tingly_infer_kv_cache_type", "1 for the configured KV cache element type, 0 otherwise.", 1, with("type", kv.Type)...)
		}
		g("admission_parallel", "Configured concurrent request slots.", float64(st.Parallel))
		g("admission_active", "Requests holding a slot.", float64(st.Active))
		g("admission_queue_capacity", "Configured waiting queue length.", float64(st.Queue))
		g("admission_queued", "Requests waiting for a slot.", float64(st.Waiting))
		if a := st.Admission; a != nil {
			c("admission_rejected", "Requests rejected because the queue was full.", float64(a.Rejected))
			c("admission_displaced", "Queued requests displaced by a higher priority arrival.", float64(a.Displaced))
			c("admission_timed_out", "Requests whose queue wait exceeded the timeout.", float64(a.TimedOut))
		}
		if im := st.Image; im != nil {
			g("image_estimated_bytes", "Admission estimate of the image model's footprint at its largest admitted size.", float64(im.EstimatedMiB*bytesPerMiB))
			g("image_measured_bytes", "Resident memory growth observed after the first successful image generation.", float64(im.MeasuredMiB*bytesPerMiB))
		}
		if t := st.ToolStats; t != nil {
			c("tool_grammar_failures", "Constrained tool requests whose grammar could not be installed and decoded through the parser.", float64(t.GrammarFailures))
			c("tool_parse_failures", "Generated tool calls rejected as malformed, out of schema or naming an undeclared function.", float64(t.ParseFailures))
			c("tool_repaired", "Tool calls recovered by the prompt parser after the grammar was unavailable.", float64(t.Repaired))
		}
		if b := st.BatchStats; b != nil {
			c("batch_calls", "Native batch decode calls.", float64(b.Calls))
			c("batch_combined", "Batch calls that combined several sequences.", float64(b.Combined))
			c("batch_tokens", "Tokens submitted in batch calls.", float64(b.Tokens))
			c("batch_deferred", "Prefill chunks deferred by the step token budget.", float64(b.Deferred))
			c("batch_aborted", "Batched sequences aborted by cancellation or failure.", float64(b.Aborted))
			g("batch_step_tokens", "Configured token budget per batch step.", float64(b.StepTokens))
		}
		if p := st.PrefixCache; p != nil {
			g("prefix_cache_slots", "Configured automatic prefix cache slots.", float64(p.Slots))
			g("prefix_cache_entries", "Automatic prefix cache entries.", float64(p.Entries))
			c("prefix_cache_hits", "Requests that reused a cached prefix.", float64(p.Hits))
			c("prefix_cache_reclaims", "Idle prefixes evicted under device memory pressure.", float64(p.Reclaimed))
			c("prefix_cache_reused_tokens", "Prompt tokens served from cached prefixes.", float64(p.ReusedTokens))
			c("prefix_cache_written_tokens", "Prompt tokens retained in the prefix cache.", float64(p.WrittenTokens))
			g("prefix_cache_pinned_entries", "Prefix entries holding live cache_control breakpoints.", float64(p.PinnedEntries))
			c("prefix_cache_breakpoints", "cache_control breakpoints received by the prefix cache.", float64(p.Breakpoints))
			c("prefix_cache_breakpoint_pins", "Breakpoints pinned after a successful request.", float64(p.BreakpointPins))
			c("prefix_cache_breakpoint_hits", "Requests that reused a pinned breakpoint prefix.", float64(p.BreakpointHits))
			c("prefix_cache_breakpoint_dropped", "Breakpoints or pins the cache budgets could not honour.", float64(p.BreakpointDropped))
			c("prefix_cache_breakpoint_evictions", "Pinned entries evicted for capacity or memory pressure.", float64(p.BreakpointEvictions))
		}
		if a := st.CacheAdmin; a != nil {
			c("cache_flushes", "Operator cache flush operations that reached the cache.", float64(a.Flushes))
			c("cache_flush_entries", "Cached entries an operator flush disposed immediately.", float64(a.FlushedEntries))
			c("cache_flush_inflight", "Leased entries an operator flush marked for disposal at Finish.", float64(a.FlushedInflight))
			c("cache_flush_offloaded", "Offloaded prefix copies an operator flush dropped.", float64(a.FlushedOffloaded))
			c("cache_forgets", "Identity and session forget operations that reached the cache.", float64(a.Forgets))
			c("cache_forget_entries", "Cached entries an identity or session forget removed.", float64(a.ForgottenEntries))
			c("cache_forget_inflight", "Leased entries a forget marked for disposal at Finish.", float64(a.ForgottenInflight))
			c("cache_forget_offloaded", "Offloaded copies a forget dropped.", float64(a.ForgottenOffloaded))
		}
		if wk := st.Worker; wk != nil {
			g("worker_up", "1 while the isolated worker process is ready.", boolGauge(wk.State == "ready"))
			c("worker_crashes", "Isolated worker processes that exited unexpectedly.", float64(wk.Crashes))
			c("worker_hangs", "Isolated worker processes killed by the hang watchdog.", float64(wk.Hangs))
			c("worker_kills", "Isolated worker processes force-terminated; the supervisor also counts the exit as a crash.", float64(wk.Kills))
			c("worker_restarts", "Isolated worker processes restarted after a crash or hang.", float64(wk.Restarts))
			c("worker_restart_failures", "Failed isolated worker restart attempts.", float64(wk.RestartFailures))
		}
		g("sessions", "Explicit KV sessions held.", float64(st.Sessions))
		g("session_limit", "Configured explicit KV session limit.", float64(st.SessionLimit))
		if o := st.KVOffload; o != nil {
			c("kv_offloads", "KV states offloaded from evicted prefixes and sessions.", float64(o.Offloads))
			c("kv_offload_disk_spills", "Offloaded KV states moved from RAM to disk.", float64(o.Spills))
			c("kv_offload_restores", "Offloaded KV states restored into a context.", float64(o.Restores))
			c("kv_offload_restore_failures", "Offloaded KV states that failed to restore.", float64(o.RestoreFailures))
			c("kv_offload_rejected", "KV states not offloaded because they exceed the budget.", float64(o.Rejected))
			c("kv_offload_evictions", "Offloaded KV states dropped by the byte LRU.", float64(o.Evictions))
			g("kv_offload_entries", "Offloaded KV states held.", float64(o.Entries))
			g("kv_offload_ram_bytes", "Offloaded KV bytes held in host memory.", float64(o.HostBytes))
			g("kv_offload_disk_bytes", "Offloaded KV bytes held on disk.", float64(o.DiskBytes))
			g("kv_offload_ram_budget_bytes", "Configured host memory budget for offloaded KV.", float64(o.HostBudget))
			g("kv_offload_disk_budget_bytes", "Configured disk budget for offloaded KV.", float64(o.DiskBudget))
			g("kv_offload_pending_writes", "Offloaded KV disk writes queued or in flight, including removed entries until the write returns.", float64(o.PendingWrites))
			g("kv_offload_writing_bytes", "Offloaded KV bytes held in RAM until their disk write completes.", float64(o.WritingBytes))
			c("kv_offload_write_failures", "Offloaded KV disk writes that failed.", float64(o.WriteFailures))
			c("kv_offload_unlink_failures", "Offloaded KV disk files that could not be unlinked after retries.", float64(o.UnlinkFailures))
		}
		if placement == nil {
			placement = st.Placement
		}
	} else if src.managed != nil {
		g("model_loaded", "1 while the replica's weights are loaded.", 0)
	}

	// Image counters live on the replica, so they survive idle unloading.
	if src.image != nil {
		s := src.image.snapshot()
		for _, o := range []struct {
			name string
			n    uint64
		}{{"ok", s.OK}, {"error", s.Failed}, {"busy", s.Busy}, {"canceled", s.Canceled}} {
			x.Counter("tingly_infer_image_requests_total", "Finished image requests by outcome.", float64(o.n), with("outcome", o.name)...)
		}
		c("image_images", "Images generated by successful requests.", float64(s.Images))
		c("image_steps", "Sampling steps run by successful requests.", float64(s.Steps))
		c("image_megapixels", "Megapixels generated by successful requests.", s.Megapixels)
		x.Histogram("tingly_infer_image_queue_wait_seconds", "Admission queue wait of every image request.", s.QueueWait, l...)
		x.Histogram("tingly_infer_image_load_wait_seconds", "Time image requests waited for a cold model load.", s.LoadWait, l...)
		x.Histogram("tingly_infer_image_context_seconds", "Text conditioning and context preparation before the first sampling step.", s.Context, l...)
		x.Histogram("tingly_infer_image_sampling_seconds", "Aggregated sampling time of image requests.", s.Sampling, l...)
		x.Histogram("tingly_infer_image_vae_seconds", "VAE decode from the last sampling step to the returned images.", s.VAE, l...)
		x.Histogram("tingly_infer_image_step_seconds", "Duration of one sampling step.", s.StepSeconds, l...)
		x.Histogram("tingly_infer_image_duration_seconds", "Wall time of an image request, including encoding and VAE.", s.Duration, l...)
	}

	// Speech counters live on the replica, so they survive idle unloading.
	if src.speech != nil {
		s := src.speech.snapshot()
		for _, o := range []struct {
			name string
			n    uint64
		}{{"ok", s.OK}, {"error", s.Failed}, {"busy", s.Busy}, {"canceled", s.Canceled}} {
			x.Counter("tingly_infer_speech_requests_total", "Finished transcription requests by outcome.", float64(o.n), with("outcome", o.name)...)
		}
		c("speech_audio_seconds", "Decoded audio processed by successful transcriptions.", s.AudioSeconds)
		c("speech_segments", "Segments returned by successful transcriptions.", float64(s.Segments))
		x.Histogram("tingly_infer_speech_queue_wait_seconds", "Admission queue wait of every transcription request.", s.QueueWait, l...)
		x.Histogram("tingly_infer_speech_load_wait_seconds", "Time transcription requests waited for a cold model load.", s.LoadWait, l...)
		x.Histogram("tingly_infer_speech_transcribe_seconds", "Native whisper.cpp time of transcription requests.", s.Transcribe, l...)
		x.Histogram("tingly_infer_speech_duration_seconds", "Wall time of a transcription request, including decoding.", s.Duration, l...)
	}

	if st := src.status; st != nil && st.DeviceBudget != nil {
		for _, d := range st.DeviceBudget.Devices {
			x.Gauge("tingly_infer_device_budget_instance_bytes", "Device memory this replica holds in the shared ledger (weights and leased contexts).",
				float64(d.Instance*bytesPerMiB), deviceLabels(l, d)...)
		}
	}

	if placement != nil {
		for _, d := range placement.Devices {
			dl := with("device", d.Name)
			x.Gauge("tingly_infer_placement_estimated_bytes", "Admission estimate of the replica's footprint on a device at its last GPU load.", float64(d.EstimatedMiB*bytesPerMiB), dl...)
			x.Gauge("tingly_infer_placement_measured_bytes", "Free device memory consumed by the replica's last device load.", float64(d.MeasuredMiB*bytesPerMiB), dl...)
			x.Gauge("tingly_infer_placement_device_total_bytes", "Device memory reported at the replica's last device load.", float64(d.TotalMiB*bytesPerMiB), dl...)
		}
		if len(placement.Devices) > 0 {
			// Level and split mode are small fixed enumerations.
			x.Gauge("tingly_infer_placement_info", "Placement of the replica's last device load: fit level and llama split mode (none, layer, row, tensor).", 1,
				append(with("level", cmp.Or(placement.Level, "manual")), observe.Label{Name: "split_mode", Value: cmp.Or(placement.SplitMode, "none")})...)
			g("placement_host_bytes", "Weights the replica's last device load kept in host memory (partial offload, CPU experts, CPU tensor overrides).", float64(placement.HostMiB*bytesPerMiB))
		}
	}

	// Request metrics. Outcomes are a fixed enumeration.
	m := src.obs.Snapshot()
	ok := m.Requests - m.Failed
	for _, o := range []struct {
		name string
		n    uint64
	}{{"ok", ok}, {"error", m.Failed - m.Busy - m.Canceled}, {"busy", m.Busy}, {"canceled", m.Canceled}} {
		x.Counter("tingly_infer_requests_total", "Finished requests by outcome.", float64(o.n), with("outcome", o.name)...)
	}
	c("prompt_tokens", "Prompt tokens of successful requests.", float64(m.Prompt))
	c("cached_prompt_tokens", "Prompt tokens of successful requests served from KV cache.", float64(m.Cached))
	c("completion_tokens", "Generated tokens of successful requests.", float64(m.Output))
	c("truncated_requests", "Successful requests whose prompt the truncate overflow policy shortened.", float64(m.TruncatedRequests))
	c("truncated_prompt_tokens", "Prompt tokens dropped by the truncate overflow policy.", float64(m.TruncatedTokens))
	if m.EmbeddingRequests > 0 {
		for _, o := range []struct {
			name string
			n    uint64
		}{{"ok", m.EmbeddingRequests - m.EmbeddingFailed - m.EmbeddingBusy - m.EmbeddingCanceled}, {"error", m.EmbeddingFailed}, {"busy", m.EmbeddingBusy}, {"canceled", m.EmbeddingCanceled}} {
			x.Counter("tingly_infer_embedding_requests_total", "Finished embedding requests by outcome.", float64(o.n), with("outcome", o.name)...)
		}
		c("embedding_input_tokens", "Input tokens encoded by successful embedding requests.", float64(m.EmbeddingTokens))
	}
	d := src.obs.Distributions()
	h := func(name, help string, hist observe.Histogram) { x.Histogram("tingly_infer_"+name, help, hist, l...) }
	h("request_queue_wait_seconds", "Admission queue wait of every request.", d.QueueWait)
	h("request_duration_seconds", "Wall time from entry to completion of every request.", d.Duration)
	// New stages get their own histograms rather than a per-request id label
	// or an exemplar, so cardinality stays bounded.
	h("request_http_seconds", "HTTP decode and validation before inference of every request.", d.HTTP)
	h("request_load_wait_seconds", "Time requests waited for a cold model load.", d.LoadWait)
	h("request_time_to_first_token_seconds", "Time to first generated token of successful requests.", d.TTFT)
	h("request_decode_tokens_per_second", "Decode throughput after the first token of successful requests.", d.DecodeRate)
	h("request_prompt_tokens", "Prompt tokens per successful request.", d.PromptTokens)
	h("request_completion_tokens", "Generated tokens per successful request.", d.CompletionTokens)
}
