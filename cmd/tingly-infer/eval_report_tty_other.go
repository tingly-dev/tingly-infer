//go:build !linux && !darwin && !dragonfly && !freebsd && !netbsd && !openbsd && !windows

package main

// isTerminalFile conservatively reports false on platforms without a termios
// or console ioctl implementation here, so auto falls back to Markdown rather
// than mistaking a non-TTY character device such as /dev/null for a terminal.
func isTerminalFile(f *os.File) bool {
	return false
}
