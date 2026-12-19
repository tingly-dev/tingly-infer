//go:build windows

package main

import (
	"os"

	"golang.org/x/sys/windows"
)

// isTerminalFile reports whether f is attached to a Windows console.
func isTerminalFile(f *os.File) bool {
	var mode uint32
	return windows.GetConsoleMode(windows.Handle(f.Fd()), &mode) == nil
}
