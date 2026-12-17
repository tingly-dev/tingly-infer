//go:build unix

package main

import (
	"os"
	"syscall"
)

// gracefulStopSupported reports that signalStop requests a clean shutdown
// (SIGTERM), so the worker_exit code-0 assertion is meaningful here.
const gracefulStopSupported = true

func signalStop(p *os.Process) error { return p.Signal(syscall.SIGTERM) }
