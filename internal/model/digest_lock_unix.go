//go:build unix

package model

import (
	"errors"
	"os"
	"syscall"
	"time"

	"golang.org/x/sys/unix"
)

// lockDigestFile takes an exclusive advisory lock on path, creating the lock
// file with mode 0600 when needed. It polls a nonblocking flock until timeout.
// ok is false when another process holds the lock or locking is unavailable;
// callers then skip the persistent file rather than delaying the model open.
func lockDigestFile(path string, timeout time.Duration) (func(), bool) {
	if st, err := os.Lstat(path); err == nil && (st.Mode()&os.ModeSymlink != 0 || !st.Mode().IsRegular()) {
		return nil, false
	} else if err != nil && !errors.Is(err, os.ErrNotExist) {
		return nil, false
	}
	f, err := os.OpenFile(path, os.O_RDWR|os.O_CREATE|syscall.O_NOFOLLOW, 0600)
	if err != nil {
		return nil, false
	}
	if st, err := f.Stat(); err != nil || !st.Mode().IsRegular() {
		f.Close()
		return nil, false
	}
	deadline := time.Now().Add(timeout)
	for {
		err = unix.Flock(int(f.Fd()), unix.LOCK_EX|unix.LOCK_NB)
		if err == nil {
			break
		}
		if !errors.Is(err, unix.EWOULDBLOCK) && !errors.Is(err, unix.EAGAIN) {
			f.Close()
			return nil, false
		}
		if time.Now().After(deadline) {
			f.Close()
			return nil, false
		}
		time.Sleep(5 * time.Millisecond)
	}
	return func() {
		_ = unix.Flock(int(f.Fd()), unix.LOCK_UN)
		_ = f.Close()
	}, true
}

// openDigestCacheFile opens the cache file without following a symlink. The
// Lstat check in newPersistentDigestCache already rejects one at startup; this
// closes the window between that check and the read.
func openDigestCacheFile(path string) (*os.File, error) {
	return os.OpenFile(path, os.O_RDONLY|syscall.O_NOFOLLOW, 0)
}
