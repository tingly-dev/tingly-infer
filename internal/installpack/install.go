package installpack

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"time"
)

// Install states reported by Install.
const (
	StatePresent   = "present"
	StateInstalled = "installed"
)

// Event reports one installation step. Status is one of present, install and
// installed. Name is the archive or runtime name and Path the local file or
// directory; Done and Total carry bytes while an archive downloads.
type Event struct {
	Status string
	Name   string
	Path   string
	Done   int64
	Total  int64
}

// InstallOptions configures one staged native runtime installation.
type InstallOptions struct {
	// Dir is the final runtime directory, for example lib/<version>/<target>.
	Dir string
	// NoRepair leaves a damaged installation in place and returns the
	// verification error instead of moving it aside and reinstalling.
	NoRepair bool
	// Logf receives human progress lines. Nil is silent.
	Logf func(format string, args ...any)
	// Progress receives installation steps. Nil is silent.
	Progress func(Event)
	// Verify checks an existing installation. Nil treats any existing path
	// as invalid.
	Verify func(dir string) error
	// Stage populates an empty directory with the runtime files.
	Stage func(ctx context.Context, stage string) error
	// Seal records the staged files' digests in stage.
	Seal func(stage string) error
	// Check runs after Seal and before publishing the staged directory. Nil
	// skips it.
	Check func(stage string) error
}

// Install stages, seals and atomically publishes a runtime directory. A clean
// existing installation is returned untouched, which makes the call
// idempotent. A damaged installation is rotated aside only after a verified
// replacement has been staged, so a failed download leaves it in place.
func Install(ctx context.Context, opt InstallOptions) (state string, err error) {
	if opt.Dir == "" || opt.Stage == nil || opt.Seal == nil {
		return "", errors.New("installpack: Dir, Stage and Seal are required")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	logf := opt.Logf
	if logf == nil {
		logf = func(string, ...any) {}
	}
	emit := func(e Event) {
		if opt.Progress != nil {
			opt.Progress(e)
		}
	}
	parent := filepath.Dir(opt.Dir)
	if err := os.MkdirAll(parent, 0o755); err != nil {
		return "", err
	}
	release, err := acquireLock(ctx, filepath.Join(parent, "."+filepath.Base(opt.Dir)+".lock"))
	if err != nil {
		return "", err
	}
	defer release()
	replace := false
	if _, err := os.Lstat(opt.Dir); err == nil {
		verifyErr := error(errors.New("already exists"))
		if opt.Verify != nil {
			verifyErr = opt.Verify(opt.Dir)
		}
		if verifyErr == nil {
			emit(Event{Status: StatePresent, Path: opt.Dir})
			return StatePresent, nil
		}
		if opt.NoRepair {
			return "", verifyErr
		}
		logf("Verification failed (%v); reinstalling", verifyErr)
		replace = true
	} else if !os.IsNotExist(err) {
		return "", err
	}

	tmp, err := os.MkdirTemp(parent, ".install-")
	if err != nil {
		return "", err
	}
	removeTmp := true
	defer func() {
		if removeTmp {
			os.RemoveAll(tmp)
		}
	}()
	stage := filepath.Join(tmp, "runtime")
	if err := os.Mkdir(stage, 0o755); err != nil {
		return "", err
	}
	emit(Event{Status: "install", Path: opt.Dir})
	if err := opt.Stage(ctx, stage); err != nil {
		return "", err
	}
	if err := opt.Seal(stage); err != nil {
		return "", err
	}
	if opt.Check != nil {
		if err := opt.Check(stage); err != nil {
			return "", err
		}
	}
	if err := ctx.Err(); err != nil {
		return "", err
	}

	// Only move the old directory once a verified replacement is staged, so a
	// failed download leaves the existing installation in place.
	var backup string
	if replace {
		var removed []string
		backup, removed, err = MoveAside(opt.Dir, time.Now())
		if backup != "" {
			logf("Moved invalid installation to: %s", backup)
		}
		for _, path := range removed {
			logf("Removed old invalid installation: %s", path)
		}
		if err != nil {
			if backup == "" {
				return "", err
			}
			// The damaged directory is preserved; a cleanup failure must not
			// block the reinstall.
			logf("warning: %v", err)
		}
	}
	if err := os.Rename(stage, opt.Dir); err != nil {
		if backup == "" {
			return "", err
		}
		if rollbackErr := os.Rename(backup, opt.Dir); rollbackErr != nil {
			// Keep the verified stage: the next run should not start from zero.
			removeTmp = false
			return "", fmt.Errorf("move verified runtime into %s: %w; restore failed (%v), damaged copy at %s, verified copy at %s", opt.Dir, err, rollbackErr, backup, stage)
		}
		return "", fmt.Errorf("move verified runtime into %s: %w; old installation restored", opt.Dir, err)
	}
	emit(Event{Status: StateInstalled, Path: opt.Dir})
	return StateInstalled, nil
}
