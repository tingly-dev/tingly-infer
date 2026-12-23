// Package atomicfile writes report and baseline files without following a
// destination symlink or leaving a partially written file. The data goes to a
// temporary file in the destination directory and is renamed into place, so
// an attacker who placed a symlink at the predictable output path cannot make
// the writer clobber the link's target.
package atomicfile

import (
	"io"
	"os"
	"path/filepath"
)

// Write creates a temporary file beside path, calls write with it, sets perm
// and renames it over path. Parent directories are created as needed.
func Write(path string, perm os.FileMode, write func(io.Writer) error) error {
	dir := filepath.Dir(path)
	if dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
	}
	tmp, err := os.CreateTemp(dir, ".tmp-*")
	if err != nil {
		return err
	}
	name := tmp.Name()
	remove := true
	defer func() {
		if remove {
			os.Remove(name)
		}
	}()
	if err := write(tmp); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Chmod(perm); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Rename(name, path); err != nil {
		return err
	}
	remove = false
	return nil
}

// WriteFile writes data with Write.
func WriteFile(path string, data []byte, perm os.FileMode) error {
	return Write(path, perm, func(w io.Writer) error {
		_, err := w.Write(data)
		return err
	})
}
