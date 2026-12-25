package sdcpppack

import (
	"context"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/installpack"
)

// ReleaseURL is the location the installer downloads a pinned asset from. It
// is a variable so tests can prove the archive cache needs no network.
var ReleaseURL = func(name string) string {
	return "https://github.com/leejet/stable-diffusion.cpp/releases/download/" + Version + "/" + name
}

// InstallOptions controls one stable-diffusion.cpp runtime install. The zero
// value installs into lib/sdcpp/<version>/<target> under the current directory
// and repairs a damaged runtime.
type InstallOptions struct {
	// LibDir is the directory holding versioned runtime directories, so target
	// lands in LibDir/sdcpp/<Version>/<target>. Empty means "lib".
	LibDir string
	// NoRepair leaves a damaged installation in place and reports the
	// verification error instead of moving it aside and reinstalling.
	NoRepair bool
	// Offline forbids network access: only a verified archive already in the
	// archive cache may be used.
	Offline bool
	// Client is used for archive downloads. Nil gets a 30 minute timeout.
	Client *http.Client
	// Logf receives human progress lines. Nil is silent.
	Logf func(format string, args ...any)
	// Progress receives install steps. Nil is silent.
	Progress func(installpack.Event)
}

// InstallResult reports where a runtime was installed and whether this call
// reused an existing one.
type InstallResult struct {
	Dir   string
	State string // installpack.StatePresent or installpack.StateInstalled
}

// Install downloads, verifies and atomically installs the pinned archive for
// target. A clean existing installation is returned untouched.
func Install(ctx context.Context, target string, opts InstallOptions) (InstallResult, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	libDir := opts.LibDir
	if libDir == "" {
		libDir = "lib"
	}
	assets, ok := Packages[target]
	if !ok {
		return InstallResult{}, &UnsupportedTargetError{Target: target}
	}
	dir := DirAt(libDir, target)
	cache := filepath.Join(filepath.Dir(dir), ".archives")
	client := opts.Client
	if client == nil {
		client = &http.Client{Timeout: 30 * time.Minute}
	}
	release := ReleaseURL
	if release == nil {
		release = func(string) string { return "" }
	}
	emit := func(e installpack.Event) {
		if opts.Progress != nil {
			opts.Progress(e)
		}
	}
	state, err := installpack.Install(ctx, installpack.InstallOptions{
		Dir: dir, NoRepair: opts.NoRepair, Logf: opts.Logf, Progress: opts.Progress,
		Verify: func(dir string) error { return Verify(dir, target) },
		Seal:   func(stage string) error { return Seal(stage, target) },
		Stage: func(ctx context.Context, stage string) error {
			if err := os.MkdirAll(cache, 0o755); err != nil {
				return err
			}
			for _, a := range assets {
				if err := ctx.Err(); err != nil {
					return err
				}
				archive := filepath.Join(cache, a.Name)
				emit(installpack.Event{Status: "start", Name: a.Name, Path: archive, Total: a.Size})
				fromCache, err := installpack.Download(ctx, client, release(a.Name), archive, a.Name, a.Size, a.SHA256, opts.Offline, func(done, total int64) {
					emit(installpack.Event{Status: "progress", Name: a.Name, Path: archive, Done: done, Total: total})
				})
				if err != nil {
					return err
				}
				if fromCache {
					emit(installpack.Event{Status: "cached", Name: a.Name, Path: archive, Done: a.Size, Total: a.Size})
				} else {
					emit(installpack.Event{Status: "downloaded", Name: a.Name, Path: archive, Done: a.Size, Total: a.Size})
				}
				emit(installpack.Event{Status: "extract", Name: a.Name, Path: stage, Total: a.Size})
				if err := extract(archive, stage); err != nil {
					return fmt.Errorf("%s: %w", a.Name, err)
				}
			}
			return nil
		},
	})
	if err != nil {
		return InstallResult{}, err
	}
	return InstallResult{Dir: dir, State: state}, nil
}

// CheckAt verifies an installed runtime under libDir without downloading.
func CheckAt(libDir, target string) error {
	if !SupportsTarget(target) {
		return &UnsupportedTargetError{Target: target}
	}
	return Verify(DirAt(libDir, target), target)
}

// UnsupportedTargetError reports a platform with no pinned sd.cpp runtime.
type UnsupportedTargetError struct{ Target string }

func (e *UnsupportedTargetError) Error() string {
	return "no pinned stable-diffusion.cpp runtime for " + e.Target
}
