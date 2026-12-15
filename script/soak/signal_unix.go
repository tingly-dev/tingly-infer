//go:build unix

package main

import (
	"os"
	"syscall"
)

func signalReload(p *os.Process) error { return p.Signal(syscall.SIGHUP) }
func signalStop(p *os.Process) error   { return p.Signal(syscall.SIGTERM) }
