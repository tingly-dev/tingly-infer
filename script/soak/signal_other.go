//go:build !unix

package main

import (
	"errors"
	"os"
)

func signalReload(*os.Process) error { return errors.New("config hot reload requires SIGHUP (unix)") }
func signalStop(p *os.Process) error { return p.Signal(os.Interrupt) }
