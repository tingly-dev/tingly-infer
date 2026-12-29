//go:build darwin

package runtime

import "testing"

// TestDarwinRSS exercises the real proc_pid_rusage probe through libSystem.
func TestDarwinRSS(t *testing.T) {
	rss := processRSSBytes()
	if rss < 1<<20 {
		t.Fatalf("processRSSBytes() = %d bytes on darwin, want at least 1 MiB from proc_pid_rusage", rss)
	}
	host := hostRSSBytes()
	if host < 1<<20 {
		t.Fatalf("hostRSSBytes() = %d bytes on darwin, want at least 1 MiB for the image measured-memory probe", host)
	}
	t.Logf("proc_pid_rusage resident size: %d bytes (%d MiB)", rss, rss>>20)
}
