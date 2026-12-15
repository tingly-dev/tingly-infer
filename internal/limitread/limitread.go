// Package limitread reads untrusted files with a byte ceiling so a corrupted
// or hostile file cannot make the process allocate without bound.
package limitread

import (
	"fmt"
	"io"
	"os"
)

// File reads path and returns its contents, failing once the file is larger
// than max bytes. It allocates at most max+1 bytes regardless of the file's
// actual size.
func File(path string, max int64) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	b, err := io.ReadAll(io.LimitReader(f, max+1))
	if err != nil {
		return nil, err
	}
	if int64(len(b)) > max {
		return nil, fmt.Errorf("%s is larger than %d bytes", path, max)
	}
	return b, nil
}
