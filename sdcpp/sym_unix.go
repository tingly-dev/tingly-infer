//go:build darwin || freebsd || linux || netbsd

package sdcpp

import "github.com/ebitengine/purego"

// lookup resolves name in h or, for a dlopen handle, its dependencies.
func lookup(h uintptr, name string) (uintptr, error) { return purego.Dlsym(h, name) }
