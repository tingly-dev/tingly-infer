//go:build windows

package setup

// hostMemory is unknown without an extra kernel32 binding; plans report RAM
// guidance as unknown on Windows.
func hostMemory() (total, available uint64, ok bool) { return 0, 0, false }
