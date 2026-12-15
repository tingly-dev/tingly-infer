package mlxrt

// Memory exposes the process-wide MLX allocator statistics and limits. All
// sizes are bytes.
type Memory struct{ l *Library }

// Memory returns the allocator view of this library.
func (l *Library) Memory() Memory { return Memory{l: l} }

func (m Memory) stat(op string, fn func(*uintptr) int32) (uint64, error) {
	var n uintptr
	err := m.l.call(op, func() int32 { return fn(&n) })
	return uint64(n), err
}

// Active is the memory held by live arrays.
func (m Memory) Active() (uint64, error) {
	return m.stat("mlx_get_active_memory", m.l.m.getActiveMemory)
}

// Peak is the peak active memory since the last ResetPeak.
func (m Memory) Peak() (uint64, error) {
	return m.stat("mlx_get_peak_memory", m.l.m.getPeakMemory)
}

// Cached is the memory in MLX's allocator cache.
func (m Memory) Cached() (uint64, error) {
	return m.stat("mlx_get_cache_memory", m.l.m.getCacheMemory)
}

// Limit is the current allocation limit.
func (m Memory) Limit() (uint64, error) {
	return m.stat("mlx_get_memory_limit", m.l.m.getMemoryLimit)
}

// SetLimit sets the allocation limit and returns the previous one.
func (m Memory) SetLimit(n uint64) (uint64, error) {
	var old uintptr
	err := m.l.call("mlx_set_memory_limit", func() int32 {
		return m.l.m.setMemoryLimit(&old, uintptr(n))
	})
	return uint64(old), err
}

// SetCacheLimit sets the allocator cache limit and returns the previous one.
func (m Memory) SetCacheLimit(n uint64) (uint64, error) {
	var old uintptr
	err := m.l.call("mlx_set_cache_limit", func() int32 {
		return m.l.m.setCacheLimit(&old, uintptr(n))
	})
	return uint64(old), err
}

// ClearCache releases cached buffers to the OS.
func (m Memory) ClearCache() error {
	return m.l.call("mlx_clear_cache", func() int32 { return m.l.m.clearCache() })
}

// ResetPeak resets the peak counter.
func (m Memory) ResetPeak() error {
	return m.l.call("mlx_reset_peak_memory", func() int32 { return m.l.m.resetPeakMemory() })
}
