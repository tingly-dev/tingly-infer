//go:build !unix

package main

import (
	"os"
)

// signalStop hard-kills the worker on platforms without a portable SIGTERM
// (for example Windows). The process cannot run its graceful shutdown path,
// so its exit code is not a clean-exit signal.
func signalStop(p *os.Process) error { return p.Process.Kill() }

// gracefulStopSupported is false here: the worker_exit check is reported as
// skipped-with-reason on these platforms instead of asserting exit code 0.
const gracefulStopSupported = false
