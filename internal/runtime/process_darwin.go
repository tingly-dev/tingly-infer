//go:build darwin

package runtime

import (
	"os"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

// procPidRusage is proc_pid_rusage from libSystem, resolved lazily through
// purego so Darwin builds need no cgo. A nil function means the probe is
// unavailable and the callers report 0.
var (
	procPidRusageOnce sync.Once
	procPidRusage     func(pid, flavor int32, buf unsafe.Pointer) int32
)

func loadProcPidRusage() {
	// libSystem is already resident; keep the handle for the process lifetime
	// so the resolved function stays mapped. RTLD_LOCAL avoids exporting its
	// symbols to later loads.
	lib, err := purego.Dlopen("/usr/lib/libSystem.B.dylib", purego.RTLD_NOW|purego.RTLD_LOCAL)
	if err != nil {
		return
	}
	sym, err := purego.Dlsym(lib, "proc_pid_rusage")
	if err != nil {
		return
	}
	purego.RegisterFunc(&procPidRusage, sym)
}

// darwinRSSBytes reads ri_resident_size for the current process with
// proc_pid_rusage(RUSAGE_INFO_V2). It returns 0 when the call fails.
func darwinRSSBytes() uint64 {
	procPidRusageOnce.Do(loadProcPidRusage)
	if procPidRusage == nil {
		return 0
	}
	// rusage_info_v2 fields are uint64; the array keeps the buffer 8-byte
	// aligned like the C struct.
	var info [rusageInfoV2Size / 8]uint64
	if procPidRusage(int32(os.Getpid()), rusageInfoV2, unsafe.Pointer(&info[0])) != 0 {
		return 0
	}
	return parseRusageResidentSize(unsafe.Slice((*byte)(unsafe.Pointer(&info[0])), rusageInfoV2Size))
}

// processRSSBytes reports the current resident set size on macOS.
func processRSSBytes() uint64 { return darwinRSSBytes() }

// hostRSSBytes reports the process resident set size on macOS. The image
// measured-memory probe uses the same process-wide value as the metrics.
func hostRSSBytes() uint64 { return processRSSBytes() }

// processOpenFDs is procfs-only and reports 0 on macOS.
func processOpenFDs() int { return 0 }
