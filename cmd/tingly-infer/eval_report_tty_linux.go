//go:build linux

package main

import (
	"os"

	"golang.org/x/sys/unix"
)

// isTerminalFile reports whether f is attached to a terminal using a termios
// ioctl; non-terminal character devices such as /dev/null fail with ENOTTY.
func isTerminalFile(f *os.File) bool {
	_, err := unix.IoctlGetTermios(int(f.Fd()), unix.TCGETS)
	return err == nil
}
