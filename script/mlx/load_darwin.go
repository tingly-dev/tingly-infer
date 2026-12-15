//go:build darwin

package main

import (
	"fmt"
	"path/filepath"

	"github.com/ebitengine/purego"
	"github.com/tingly-dev/tingly-infer/internal/backend/mlxrt"
)

// loadPair loads libmlx first, then lets mlxrt open libmlxc, which resolves
// every mlx-c symbol the binding uses and reads mlx_version.
func loadPair(dir string) (string, error) {
	if _, err := purego.Dlopen(filepath.Join(dir, "libmlx.dylib"), purego.RTLD_NOW|purego.RTLD_LOCAL); err != nil {
		return "", fmt.Errorf("load libmlx.dylib: %w", err)
	}
	lib, err := mlxrt.Open(dir)
	if err != nil {
		return "", fmt.Errorf("load libmlxc.dylib: %w", err)
	}
	return lib.Version(), nil
}
