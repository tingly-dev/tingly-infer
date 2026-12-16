//go:build windows

package model

import (
	"errors"
	"os"
	"time"

	"golang.org/x/sys/windows"
)

// lockDigestFile takes an exclusive advisory lock with LockFileEx, creating
// the lock file with mode 0600 when needed. It polls a nonblocking lock until
// timeout. ok is false when another process holds the lock or locking is
// unavailable; callers then skip the persistent file.
func lockDigestFile(path string, timeout time.Duration) (func(), bool) {
	if st, err := os.Lstat(path); err == nil && (st.Mode()&os.ModeSymlink != 0 || !st.Mode().IsRegular()) {
		return nil, false
	} else if err != nil && !errors.Is(err, os.ErrNotExist) {
		return nil, false
	}
	f, err := os.OpenFile(path, os.O_RDWR|os.O_CREATE, 0600)
	if err != nil {
		return nil, false
	}
	h := windows.Handle(f.Fd())
	var ol windows.Overlapped
	deadline := time.Now().Add(timeout)
	for {
		err = windows.LockFileEx(h, windows.LOCKFILE_EXCLUSIVE_LOCK|windows.LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &ol)
		if err == nil {
			break
		}
		if !errors.Is(err, windows.ERROR_LOCK_VIOLATION) {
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
		_ = windows.UnlockFileEx(h, 0, 1, 0, &ol)
		_ = f.Close()
	}, true
}

// openDigestCacheFile opens the cache file. Windows has no O_NOFOLLOW; the
// Lstat check in newPersistentDigestCache is the symlink guard.
func openDigestCacheFile(path string) (*os.File, error) {
	return os.Open(path)
}
