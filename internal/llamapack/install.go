package llamapack

// Installer for the pinned llama.cpp runtime. Archive download and staged
// install live in installpack, and extraction in extract.go; this file owns the
// release metadata, so a CLI, setup, a script or a test installs the same
// bytes without shelling out.

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/installpack"
)

// releaseMetadataURL lists every asset with its size and digest, so the
// manifest can be checked without downloading the archives.
const releaseMetadataURL = "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/" + Version

// InstallOptions controls one runtime install. The zero value installs into
// lib/<version>/<target> under the current directory and repairs a damaged
// runtime.
type InstallOptions struct {
	// LibDir is the directory holding versioned runtime directories, so target
	// lands in LibDir/<Version>/<target>. Empty means "lib".
	LibDir string
	// NoRepair leaves a damaged installed runtime in place and reports the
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

// DirAt is the install directory for target under libDir.
func DirAt(libDir, target string) string {
	return filepath.Join(libDir, Version, target)
}

// DirIn is the install directory for target under an install root (the
// directory containing lib/). It is kept for callers that use the setup root
// layout; DirAt takes the lib directory itself.
func DirIn(root, target string) string {
	return DirAt(filepath.Join(root, "lib"), target)
}

// Install downloads, verifies and atomically installs the pinned archives for
// target. A clean existing installation is returned untouched, which makes the
// call idempotent. It reports the installed directory and whether it installed
// or reused the runtime.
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
		return InstallResult{}, fmt.Errorf("no pinned library for %q", target)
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
				if err := Extract(archive, stage); err != nil {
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

// Check verifies an installed runtime under an install root without
// downloading. It returns nil when target is supported and the receipt matches.
func Check(root, target string) error {
	return CheckAt(filepath.Join(root, "lib"), target)
}

// CheckAt verifies an installed runtime under libDir without downloading.
func CheckAt(libDir, target string) error {
	if _, ok := Packages[target]; !ok {
		return fmt.Errorf("no pinned library for %q", target)
	}
	return Verify(DirAt(libDir, target), target)
}

// fetchReleaseAssets reads the published asset names, sizes and digests from
// the GitHub release metadata. It is one small JSON request, not an archive
// download.
func fetchReleaseAssets(client *http.Client) (map[string]Asset, error) {
	req, err := http.NewRequest(http.MethodGet, releaseMetadataURL, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Accept", "application/vnd.github+json")
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("release metadata: %s", resp.Status)
	}
	var body struct {
		Assets []struct {
			Name   string `json:"name"`
			Size   int64  `json:"size"`
			Digest string `json:"digest"`
		} `json:"assets"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 8<<20)).Decode(&body); err != nil {
		return nil, fmt.Errorf("release metadata: %w", err)
	}
	published := make(map[string]Asset, len(body.Assets))
	for _, a := range body.Assets {
		published[a.Name] = Asset{a.Name, a.Size, strings.TrimPrefix(a.Digest, "sha256:")}
	}
	return published, nil
}

// VerifyManifest checks the pinned manifest against the published release
// without downloading archives. The release metadata supplies each asset's
// size and SHA-256; a HEAD request then confirms the download URL resolves to
// an asset of the same size. It is opt-in because it needs network access, and
// it fails when the metadata is unavailable rather than silently dropping the
// checksum comparison.
func VerifyManifest(client *http.Client, logf func(string, ...any)) error {
	if logf == nil {
		logf = func(string, ...any) {}
	}
	if client == nil {
		client = &http.Client{Timeout: 2 * time.Minute}
	}
	if err := ValidateManifest(Packages); err != nil {
		return err
	}
	published, err := fetchReleaseAssets(client)
	if err != nil {
		return fmt.Errorf("cannot verify checksums: %w", err)
	}
	var checked, failed int
	for _, target := range SupportedTargets {
		for _, a := range Packages[target] {
			checked++
			var problems []string
			p, ok := published[a.Name]
			if !ok {
				problems = append(problems, "not published by the release")
			} else {
				if p.Size != a.Size {
					problems = append(problems, fmt.Sprintf("release size %d, manifest %d", p.Size, a.Size))
				}
				switch {
				case p.SHA256 == "":
					logf("WARN %-22s %-50s release publishes no digest", target, a.Name)
				case p.SHA256 != a.SHA256:
					problems = append(problems, fmt.Sprintf("release SHA-256 %s, manifest %s", p.SHA256, a.SHA256))
				}
			}
			req, err := http.NewRequest(http.MethodHead, ReleaseURL(a.Name), nil)
			if err != nil {
				problems = append(problems, err.Error())
			} else if resp, err := client.Do(req); err != nil {
				problems = append(problems, err.Error())
			} else {
				resp.Body.Close()
				switch {
				case resp.StatusCode != http.StatusOK:
					problems = append(problems, "HEAD "+resp.Status)
				case resp.ContentLength < 0:
					logf("WARN %-22s %-50s size unknown", target, a.Name)
				case resp.ContentLength != a.Size:
					problems = append(problems, fmt.Sprintf("HEAD size %d, manifest %d", resp.ContentLength, a.Size))
				}
			}
			if len(problems) > 0 {
				failed++
				logf("FAIL %-22s %-50s %s", target, a.Name, strings.Join(problems, "; "))
			} else {
				logf("OK   %-22s %-50s %d bytes", target, a.Name, a.Size)
			}
		}
	}
	if failed > 0 {
		return fmt.Errorf("%d of %d assets failed verification", failed, checked)
	}
	logf("Verified %d assets across %d targets at %s (HEAD size, release size and SHA-256)", checked, len(SupportedTargets), Version)
	return nil
}
