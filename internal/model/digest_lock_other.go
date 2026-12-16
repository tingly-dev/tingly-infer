//go:build !unix && !windows

package model

import (
	"os"
	"time"
)

// lockDigestFile has no advisory lock on this platform. Returning ok=false
// makes the persistent cache degrade to in-process reuse and hashing instead of
// writing a shared file without concurrency protection.
func lockDigestFile(string, time.Duration) (func(), bool) { return nil, false }

func openDigestCacheFile(path string) (*os.File, error) { return os.Open(path) }
