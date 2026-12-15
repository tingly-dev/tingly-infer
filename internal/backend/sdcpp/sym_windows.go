//go:build windows

package sdcpp

import "golang.org/x/sys/windows"

// lookup resolves name exported by module h.
func lookup(h uintptr, name string) (uintptr, error) {
	return windows.GetProcAddress(windows.Handle(h), name)
}
