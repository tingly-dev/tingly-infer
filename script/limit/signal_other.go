//go:build !unix

package main

import (
	"os"
)

func signalStop(p *os.Process) error { return p.Process.Kill() }
