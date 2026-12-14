package metal

import "golang.org/x/sys/unix"

func PhysicalBytes() (uint64, error) { return unix.SysctlUint64("hw.memsize") }
