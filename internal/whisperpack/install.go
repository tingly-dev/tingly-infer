package whisperpack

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
	return "https://github.com/ggml-org/whisper.cpp/releases/download/" + Version + "/" + name
}

// SourceCommit is the commit the b5907 tag points at.
const SourceCommit = "5eaee0cc9024eb9e9a99469199920c8b7f5cb9ec"

// InstallOptions controls one whisper.cpp runtime install. The zero value
// installs into lib/whisper/<version>/<target> under the current directory and
// repairs a damaged runtime.
type InstallOptions struct {
	// LibDir is the directory holding versioned runtime directories, so target
	// lands in LibDir/whisper/<Version>/<target>. Empty means "lib".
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
				if err := extract(archive, stage, target); err != nil {
					return err
				}
			}
			return ensureLicense(stage)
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

// UnsupportedTargetError reports a platform with no pinned whisper.cpp runtime.
type UnsupportedTargetError struct{ Target string }

func (e *UnsupportedTargetError) Error() string {
	return "no pinned whisper.cpp runtime for " + e.Target
}

// DarwinRecipe explains how to build the pinned source on macOS, which has no
// published shared library archive.
const darwinRecipe = `whisper.cpp publishes no macOS shared library for ` + Version + `.
Build the pinned source and point the runtime path at the result:

  git clone https://github.com/ggml-org/whisper.cpp
  cd whisper.cpp && git checkout ` + SourceCommit + `
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DWHISPER_BUILD_SHARED=ON \
        -DWHISPER_BUILD_EXAMPLES=OFF -DGGML_METAL=ON
  cmake --build build -j
  mkdir -p ../lib/whisper/` + Version + `/%[1]s
  cp build/src/libwhisper*.dylib build/ggml/src/libggml*.dylib ../lib/whisper/` + Version + `/%[1]s/
  for f in ../lib/whisper/` + Version + `/%[1]s/*.dylib; do
      install_name_tool -add_rpath @loader_path "$f"
  done

Then run: WHISPER_LIB=lib/whisper/` + Version + `/%[1]s task whisper:transcribe MODEL=... AUDIO=...`

// DarwinMessage renders DarwinRecipe for target.
func DarwinMessage(target string) string { return fmt.Sprintf(darwinRecipe, target) }
