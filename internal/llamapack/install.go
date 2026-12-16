package llamapack

// Installer for the pinned llama.cpp runtime. The filesystem rotation and the
// archive extraction live in installpack and extract.go; this file owns the
// release metadata, download and staged install, so a CLI, setup or a test can
// install the same bytes without shelling out to script/llama.

import (
	"crypto/sha256"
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
// the current directory and repairs a damaged runtime.
type InstallOptions struct {
	// Root is the parent of the "lib" tree. Empty means the current directory.
	Root string
	// NoRepair leaves a damaged installed runtime in place and reports the
	// verification error instead of moving it aside and reinstalling.
	NoRepair bool
	// Client is used for archive downloads. Nil gets a 30 minute timeout.
	Client *http.Client
	// Logf receives human progress lines. Nil is silent.
	Logf func(format string, args ...any)
}

// DirIn is the install directory for target under root. An empty root is the
// current directory, which keeps the Taskfile-managed layout.
func DirIn(root, target string) string {
	return filepath.Join(root, "lib", Version, target)
}

// Install downloads, verifies and atomically installs the pinned archives for
// target. A clean existing installation is returned untouched, which makes the
// call idempotent. It returns the installed directory.
func Install(target string, opts InstallOptions) (string, error) {
	logf := opts.Logf
	if logf == nil {
		logf = func(string, ...any) {}
	}
	client := opts.Client
	if client == nil {
		client = &http.Client{Timeout: 30 * time.Minute}
	}
	release := ReleaseURL
	if release == nil {
		release = func(string) string { return "" }
	}
	assets, ok := Packages[target]
	if !ok {
		return "", fmt.Errorf("no pinned library for %q", target)
	}
	dir := DirIn(opts.Root, target)
	replace := false
	if _, err := os.Lstat(dir); err == nil {
		verifyErr := Verify(dir, target)
		if verifyErr == nil {
			return dir, nil
		}
		if opts.NoRepair {
			return "", verifyErr
		}
		logf("Verification failed (%v); reinstalling", verifyErr)
		replace = true
	} else if !os.IsNotExist(err) {
		return "", err
	}
	parent := filepath.Dir(dir)
	cache := filepath.Join(parent, ".archives")
	if err := os.MkdirAll(cache, 0755); err != nil {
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
	if err := os.Mkdir(stage, 0755); err != nil {
		return "", err
	}
	for _, a := range assets {
		archive := filepath.Join(cache, a.Name)
		if err := download(client, release(a.Name), archive, a, logf); err != nil {
			return "", err
		}
		if err := Extract(archive, stage); err != nil {
			return "", fmt.Errorf("%s: %w", a.Name, err)
		}
	}
	if err := Seal(stage, target); err != nil {
		return "", err
	}
	// Only move the old directory once a verified replacement is staged, so a
	// failed download leaves the existing installation in place.
	var backup string
	if replace {
		var removed []string
		backup, removed, err = installpack.MoveAside(dir, time.Now())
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
	if err := os.Rename(stage, dir); err != nil {
		if backup == "" {
			return "", err
		}
		if rollbackErr := os.Rename(backup, dir); rollbackErr != nil {
			// Keep the verified stage: the next run should not start from zero.
			removeTmp = false
			return "", fmt.Errorf("move verified runtime into %s: %w; restore failed (%v), damaged copy at %s, verified copy at %s", dir, err, rollbackErr, backup, stage)
		}
		return "", fmt.Errorf("move verified runtime into %s: %w; old installation restored", dir, err)
	}
	return dir, nil
}

// Check verifies an installed runtime without downloading. It returns nil when
// target is supported and the receipt matches the current files.
func Check(root, target string) error {
	if _, ok := Packages[target]; !ok {
		return fmt.Errorf("no pinned library for %q", target)
	}
	return Verify(DirIn(root, target), target)
}

func cached(path string, a Asset) (bool, error) {
	info, err := os.Lstat(path)
	if os.IsNotExist(err) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	if !info.Mode().IsRegular() {
		return false, fmt.Errorf("expected regular archive: %s", path)
	}
	if info.Size() != a.Size {
		return false, nil
	}
	f, err := os.Open(path)
	if err != nil {
		return false, err
	}
	defer f.Close()
	h := sha256.New()
	n, err := io.Copy(h, io.LimitReader(f, a.Size+1))
	return n == a.Size && fmt.Sprintf("%x", h.Sum(nil)) == a.SHA256, err
}

func download(client *http.Client, url, path string, a Asset, logf func(string, ...any)) error {
	if hit, err := cached(path, a); err != nil {
		return err
	} else if hit {
		logf("Using verified archive: %s", path)
		return nil
	}
	logf("Downloading %s (%d MiB)", a.Name, a.Size>>20)
	resp, err := client.Get(url)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("%s: %s", a.Name, resp.Status)
	}
	f, err := os.CreateTemp(filepath.Dir(path), ".download-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	h := sha256.New()
	n, err := io.Copy(io.MultiWriter(f, h), io.LimitReader(resp.Body, a.Size+1))
	closeErr := f.Close()
	if err != nil {
		return err
	}
	if n != a.Size || fmt.Sprintf("%x", h.Sum(nil)) != a.SHA256 {
		return fmt.Errorf("%s: size or SHA-256 mismatch", a.Name)
	}
	if closeErr != nil {
		return closeErr
	}
	return os.Rename(f.Name(), path)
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
