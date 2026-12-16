// Install the pinned llama.cpp release without executing target binaries.
package main

import (
	"crypto/sha256"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/installpack"
	"github.com/tingly-dev/tingly-infer/internal/llamapack"
)

// releaseMetadataURL lists every asset with its size and digest, so the
// manifest can be checked without downloading the archives.
const releaseMetadataURL = "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/" + llamapack.Version

func main() {
	check := flag.Bool("check", false, "verify the installed runtime without downloading")
	noRepair := flag.Bool("no-repair", false, "leave a damaged installed runtime in place instead of moving it aside and reinstalling")
	verify := flag.Bool("verify-manifest", false, "HEAD every pinned release asset and compare it with the published metadata")
	flag.Parse()
	if *verify {
		if *check || flag.NArg() != 0 {
			log.Fatal("-verify-manifest takes no target and cannot be combined with -check")
		}
		if err := verifyManifest(&http.Client{Timeout: 2 * time.Minute}); err != nil {
			log.Fatal(err)
		}
		return
	}
	if flag.NArg() != 1 {
		log.Fatal("use task llama:fetch")
	}
	target := flag.Arg(0)
	if *check {
		if _, ok := packages[target]; !ok || llamapack.Verify(llamapack.Dir(target), target) != nil {
			os.Exit(1)
		}
		return
	}
	repair, err := installpack.RepairEnabled(*noRepair, "LLAMA_NO_REPAIR")
	if err != nil {
		log.Fatal(err)
	}
	if err := install(target, repair); err != nil {
		log.Fatal(err)
	}
	fmt.Println("llama.cpp ready:", llamapack.Dir(target))
}

func install(target string, repair bool) error {
	assets, ok := packages[target]
	if !ok {
		return fmt.Errorf("no pinned library for %q", target)
	}
	dir := llamapack.Dir(target)
	replace := false
	if _, err := os.Lstat(dir); err == nil {
		verifyErr := llamapack.Verify(dir, target)
		if verifyErr == nil {
			return nil
		}
		if !repair {
			return verifyErr
		}
		fmt.Printf("Verification failed (%v); reinstalling\n", verifyErr)
		replace = true
	} else if !os.IsNotExist(err) {
		return err
	}
	parent := filepath.Dir(dir)
	cache := filepath.Join(parent, ".archives")
	if err := os.MkdirAll(cache, 0755); err != nil {
		return err
	}
	tmp, err := os.MkdirTemp(parent, ".install-")
	if err != nil {
		return err
	}
	removeTmp := true
	defer func() {
		if removeTmp {
			os.RemoveAll(tmp)
		}
	}()
	stage := filepath.Join(tmp, "runtime")
	if err := os.Mkdir(stage, 0755); err != nil {
		return err
	}
	for _, a := range assets {
		archive := filepath.Join(cache, a.name)
		if err := download(releaseURL(a.name), archive, a); err != nil {
			return err
		}
		if err := llamapack.Extract(archive, stage); err != nil {
			return fmt.Errorf("%s: %w", a.name, err)
		}
	}
	if err := llamapack.Seal(stage, target); err != nil {
		return err
	}
	// Only move the old directory once a verified replacement is staged, so a
	// failed download leaves the existing installation in place.
	var backup string
	if replace {
		var removed []string
		backup, removed, err = installpack.MoveAside(dir, time.Now())
		if backup != "" {
			fmt.Println("Moved invalid installation to:", backup)
		}
		for _, path := range removed {
			fmt.Println("Removed old invalid installation:", path)
		}
		if err != nil {
			if backup == "" {
				return err
			}
			// The damaged directory is preserved; a cleanup failure must not
			// block the reinstall.
			fmt.Fprintf(os.Stderr, "warning: %v\n", err)
		}
	}
	if err := os.Rename(stage, dir); err != nil {
		if backup == "" {
			return err
		}
		if rollbackErr := os.Rename(backup, dir); rollbackErr != nil {
			// Keep the verified stage: the next run should not start from zero.
			removeTmp = false
			return fmt.Errorf("move verified runtime into %s: %w; restore failed (%v), damaged copy at %s, verified copy at %s", dir, err, rollbackErr, backup, stage)
		}
		return fmt.Errorf("move verified runtime into %s: %w; old installation restored", dir, err)
	}
	return nil
}

func cached(path string, a asset) (bool, error) {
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
	if info.Size() != a.size {
		return false, nil
	}
	f, err := os.Open(path)
	if err != nil {
		return false, err
	}
	defer f.Close()
	h := sha256.New()
	n, err := io.Copy(h, io.LimitReader(f, a.size+1))
	return n == a.size && fmt.Sprintf("%x", h.Sum(nil)) == a.sha256, err
}

func download(url, path string, a asset) error {
	if hit, err := cached(path, a); err != nil {
		return err
	} else if hit {
		fmt.Println("Using verified archive:", path)
		return nil
	}
	fmt.Printf("Downloading %s (%d MiB)\n", a.name, a.size>>20)
	client := http.Client{Timeout: 30 * time.Minute}
	resp, err := client.Get(url)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("%s: %s", a.name, resp.Status)
	}
	f, err := os.CreateTemp(filepath.Dir(path), ".download-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	h := sha256.New()
	n, err := io.Copy(io.MultiWriter(f, h), io.LimitReader(resp.Body, a.size+1))
	closeErr := f.Close()
	if err != nil {
		return err
	}
	if n != a.size || fmt.Sprintf("%x", h.Sum(nil)) != a.sha256 {
		return fmt.Errorf("%s: size or SHA-256 mismatch", a.name)
	}
	if closeErr != nil {
		return closeErr
	}
	return os.Rename(f.Name(), path)
}

// fetchReleaseAssets reads the published asset names, sizes and digests from
// the GitHub release metadata. It is one small JSON request, not an archive
// download.
func fetchReleaseAssets(client *http.Client) (map[string]asset, error) {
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
	published := make(map[string]asset, len(body.Assets))
	for _, a := range body.Assets {
		published[a.Name] = asset{a.Name, a.Size, strings.TrimPrefix(a.Digest, "sha256:")}
	}
	return published, nil
}

// verifyManifest checks the pinned manifest against the published release
// without downloading archives. The release metadata supplies each asset's
// size and SHA-256; a HEAD request then confirms the download URL resolves to
// an asset of the same size. It is opt-in because it needs network access, and
// it fails when the metadata is unavailable rather than silently dropping the
// checksum comparison.
func verifyManifest(client *http.Client) error {
	if err := validateManifest(packages); err != nil {
		return err
	}
	published, err := fetchReleaseAssets(client)
	if err != nil {
		return fmt.Errorf("cannot verify checksums: %w", err)
	}
	var checked, failed int
	for _, target := range supportedTargets {
		for _, a := range packages[target] {
			checked++
			var problems []string
			p, ok := published[a.name]
			if !ok {
				problems = append(problems, "not published by the release")
			} else {
				if p.size != a.size {
					problems = append(problems, fmt.Sprintf("release size %d, manifest %d", p.size, a.size))
				}
				switch {
				case p.sha256 == "":
					fmt.Printf("WARN %-22s %-50s release publishes no digest\n", target, a.name)
				case p.sha256 != a.sha256:
					problems = append(problems, fmt.Sprintf("release SHA-256 %s, manifest %s", p.sha256, a.sha256))
				}
			}
			req, err := http.NewRequest(http.MethodHead, releaseURL(a.name), nil)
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
					fmt.Printf("WARN %-22s %-50s size unknown\n", target, a.name)
				case resp.ContentLength != a.size:
					problems = append(problems, fmt.Sprintf("HEAD size %d, manifest %d", resp.ContentLength, a.size))
				}
			}
			if len(problems) > 0 {
				failed++
				fmt.Printf("FAIL %-22s %-50s %s\n", target, a.name, strings.Join(problems, "; "))
			} else {
				fmt.Printf("OK   %-22s %-50s %d bytes\n", target, a.name, a.size)
			}
		}
	}
	if failed > 0 {
		return fmt.Errorf("%d of %d assets failed verification", failed, checked)
	}
	fmt.Printf("Verified %d assets across %d targets at %s (HEAD size, release size and SHA-256)\n", checked, len(supportedTargets), llamapack.Version)
	return nil
}
