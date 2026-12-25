//go:build darwin

package mlxgo

import (
	"os"
	"path/filepath"

	"github.com/ebitengine/purego"
)

// preloadCore loads libmlx.dylib from the runtime directory before libmlxc,
// matching how mlxpack verifies the installed pair. A missing sibling is left
// to the dynamic loader.
func preloadCore(dir string) error {
	core := filepath.Join(dir, "libmlx.dylib")
	if _, err := os.Stat(core); err != nil {
		return nil
	}
	_, err := purego.Dlopen(core, purego.RTLD_NOW|purego.RTLD_GLOBAL)
	return err
}
