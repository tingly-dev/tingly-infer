// Package installpack holds the filesystem steps shared by the native runtime
// installers. A damaged installation is rotated aside instead of destroyed, so
// the operator can inspect it after a successful reinstall.
package installpack

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
)

// KeepInvalid is how many damaged installations the installers retain next to
// the active directory, counting the backup a repair just created. At least
// one backup is always kept.
const KeepInvalid = 2

// stampLayout is the UTC suffix of a backup directory. Fixed width keeps
// lexicographic order equal to chronological order.
const stampLayout = "20060102T150405Z"

// EnvTrue reports whether the named environment variable is set to a true
// boolean value. An unset or empty variable is false; anything else must parse
// as a boolean so a typo cannot silently change the install policy.
func EnvTrue(name string) (bool, error) {
	value := os.Getenv(name)
	if value == "" {
		return false, nil
	}
	on, err := strconv.ParseBool(value)
	if err != nil {
		return false, fmt.Errorf("%s=%q: %w", name, value, err)
	}
	return on, nil
}

// RepairEnabled combines the -no-repair flag with its environment equivalent.
// Repair stays enabled unless either requests strict refusal. A malformed
// environment value is an error even when the flag already disables repair.
func RepairEnabled(noRepair bool, env string) (bool, error) {
	off, err := EnvTrue(env)
	if err != nil {
		return false, err
	}
	return !noRepair && !off, nil
}

// MoveAside atomically renames dir to "<dir>.invalid-<UTC timestamp>" on the
// same filesystem and deletes the oldest such siblings until at most
// KeepInvalid remain, counting the new backup. It returns the backup path
// (empty when the rename failed) and the paths it deleted so the caller can
// log them. A successful rename is not undone when pruning fails; err then
// reports the cleanup problem and the backup path is still returned.
func MoveAside(dir string, now time.Time) (backup string, removed []string, err error) {
	parent := filepath.Dir(dir)
	prefix := filepath.Base(dir) + ".invalid-"
	stamp := now.UTC().Format(stampLayout)
	backup = filepath.Join(parent, prefix+stamp)
	// A second repair within the same second must not overwrite the first
	// backup; append a counter until the name is free.
	for n := 2; ; n++ {
		if _, err := os.Lstat(backup); os.IsNotExist(err) {
			break
		} else if err != nil {
			return "", nil, err
		}
		backup = filepath.Join(parent, fmt.Sprintf("%s%s-%02d", prefix, stamp, n))
	}
	if err := os.Rename(dir, backup); err != nil {
		return "", nil, fmt.Errorf("move invalid installation %s aside: %w", dir, err)
	}
	removed, err = prune(parent, prefix, filepath.Base(backup))
	return backup, removed, err
}

// prune deletes the oldest backups in parent whose names start with prefix,
// keeping the newest KeepInvalid. The backup named keep is never a candidate:
// a clock that moved backwards must not make the fresh backup look oldest.
func prune(parent, prefix, keep string) ([]string, error) {
	entries, err := os.ReadDir(parent)
	if err != nil {
		return nil, err
	}
	var names []string
	for _, entry := range entries {
		name := entry.Name()
		if strings.HasPrefix(name, prefix) && name != keep {
			names = append(names, name)
		}
	}
	sort.Strings(names)
	keepOld := KeepInvalid - 1
	if keepOld < 0 {
		keepOld = 0
	}
	var removed []string
	var errs []error
	for len(names) > keepOld {
		path := filepath.Join(parent, names[0])
		names = names[1:]
		if err := os.RemoveAll(path); err != nil {
			// Keep deleting the remaining candidates; one locked backup must
			// not stop the rotation from shrinking the rest.
			errs = append(errs, fmt.Errorf("remove old invalid installation %s: %w", path, err))
			continue
		}
		removed = append(removed, path)
	}
	return removed, errors.Join(errs...)
}
