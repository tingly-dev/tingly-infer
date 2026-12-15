// Package limitread reads untrusted files with a byte ceiling so a corrupted
// or hostile file cannot make the process allocate without bound.
package limitread

import (
	"fmt"
	"io"
	"math"
	"os"
)

// File reads path and returns its contents, failing once the file is larger
// than max bytes. It reads at most max+1 bytes, so the allocation follows the
// limit rather than the file's actual size.
func File(path string, max int64) ([]byte, error) {
	if max < 0 {
		return nil, fmt.Errorf("%s: invalid read limit %d", path, max)
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	limit := max + 1 // avoid overflowing int64 when max is math.MaxInt64
	if max == math.MaxInt64 {
		limit = max
	}
	b, err := io.ReadAll(io.LimitReader(f, limit))
	if err != nil {
		return nil, err
	}
	if int64(len(b)) > max {
		return nil, fmt.Errorf("%s is larger than %d bytes", path, max)
	}
	return b, nil
}
