// Package main implements llama:upgrade-check, a dev-only tool that decides
// whether a candidate llama.cpp release can replace the pinned runtime
// without moving the pin.
package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"time"
)

// releaseAPI is the GitHub releases endpoint. LLAMA_RELEASE_API exists for
// tests and mirrors; operators normally leave it unset.
func releaseAPI(version string) string {
	if base := os.Getenv("LLAMA_RELEASE_API"); base != "" {
		return strings.TrimRight(base, "/") + "/tags/" + url.PathEscape(version)
	}
	return "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/" + url.PathEscape(version)
}

type releaseAsset struct {
	Name   string `json:"name"`
	Size   int64  `json:"size"`
	Digest string `json:"digest"`
	URL    string `json:"browser_download_url"`
}

type release struct {
	Tag    string         `json:"tag_name"`
	Assets []releaseAsset `json:"assets"`
}

// assetTemplates mirrors internal/llamapack/assets.go. The upgrade check reports a
// missing template as a manifest follow-up instead of silently picking a
// differently named archive.
var assetTemplates = map[string][]string{
	"linux-amd64-cpu":    {"llama-%s-bin-ubuntu-x64.tar.gz"},
	"linux-amd64-amd":    {"llama-%s-bin-ubuntu-vulkan-x64.tar.gz"},
	"linux-amd64-cuda":   {"llama-%s-bin-ubuntu-cuda-12.8-x64.tar.gz", "cudart-llama-%s-bin-ubuntu-cuda-12.8-x64.tar.gz"},
	"linux-arm64-cpu":    {"llama-%s-bin-ubuntu-arm64.tar.gz"},
	"linux-arm64-amd":    {"llama-%s-bin-ubuntu-vulkan-arm64.tar.gz"},
	"linux-arm64-cuda":   {"llama-%s-bin-ubuntu-cuda-13.5-arm64.tar.gz", "cudart-llama-%s-bin-ubuntu-cuda-13.5-arm64.tar.gz"},
	"windows-amd64-cpu":  {"llama-%s-bin-win-cpu-x64.zip"},
	"windows-amd64-amd":  {"llama-%s-bin-win-vulkan-x64.zip"},
	"windows-amd64-cuda": {"llama-%s-bin-win-cuda-12.4-x64.zip", "cudart-llama-bin-win-cuda-12.4-x64.zip"},
	"windows-arm64-cpu":  {"llama-%s-bin-win-cpu-arm64.zip"},
	"windows-arm64-amd":  {"llama-%s-bin-win-vulkan-arm64.zip"},
	"windows-arm64-cuda": {"llama-%s-bin-win-cuda-13.5-arm64.zip", "cudart-llama-bin-win-cuda-13.5-arm64.zip"},
	"darwin-amd64-cpu":   {"llama-%s-bin-macos-x64.tar.gz"},
	"darwin-amd64-metal": {"llama-%s-bin-macos-x64.tar.gz"},
	"darwin-arm64-cpu":   {"llama-%s-bin-macos-arm64.tar.gz"},
	"darwin-arm64-metal": {"llama-%s-bin-macos-arm64.tar.gz"},
}

func hostTarget() string {
	return fmt.Sprintf("%s-%s-cpu", runtime.GOOS, runtime.GOARCH)
}

func fetchRelease(ctx context.Context, version string) (*release, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, releaseAPI(version), nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Accept", "application/vnd.github+json")
	if token := os.Getenv("GITHUB_TOKEN"); token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	client := &http.Client{Timeout: 60 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("release %s: %w", version, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return nil, fmt.Errorf("release %s: %s: %s", version, resp.Status, strings.TrimSpace(string(body)))
	}
	var rel release
	if err := json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&rel); err != nil {
		return nil, fmt.Errorf("release %s: %w", version, err)
	}
	if rel.Tag == "" {
		rel.Tag = version
	}
	return &rel, nil
}

// resolveAssets finds the archives the installer would need for a target.
// A renamed or split asset is a real upgrade blocker, so report the available
// filenames instead of guessing.
func resolveAssets(rel *release, target, version string) ([]releaseAsset, error) {
	templates, ok := assetTemplates[target]
	if !ok {
		return nil, fmt.Errorf("unknown target %q", target)
	}
	byName := map[string]releaseAsset{}
	for _, a := range rel.Assets {
		byName[a.Name] = a
	}
	var out []releaseAsset
	var missing []string
	for _, tmpl := range templates {
		// Windows cudart names carry no build number; only templates with %s
		// take the version.
		name := tmpl
		if strings.Contains(tmpl, "%s") {
			name = fmt.Sprintf(tmpl, version)
		}
		a, ok := byName[name]
		if !ok {
			missing = append(missing, name)
			continue
		}
		out = append(out, a)
	}
	if len(missing) > 0 {
		var names []string
		for _, a := range rel.Assets {
			names = append(names, a.Name)
		}
		sort.Strings(names)
		return nil, fmt.Errorf("release %s does not publish %s; available assets: %s",
			rel.Tag, strings.Join(missing, ", "), strings.Join(names, ", "))
	}
	return out, nil
}

// publishedDigest returns the release-published SHA-256, accepting the
// `sha256:` prefix GitHub uses on asset digests. Empty means the release page
// has no digest and the caller must pass --sha256.
func publishedDigest(a releaseAsset) string {
	d := strings.TrimSpace(a.Digest)
	d = strings.TrimPrefix(d, "sha256:")
	if len(d) != 64 {
		return ""
	}
	if _, err := hex.DecodeString(d); err != nil {
		return ""
	}
	return strings.ToLower(d)
}

func checkExplicitDigest(explicit, published string) (string, error) {
	explicit = strings.ToLower(strings.TrimSpace(strings.TrimPrefix(explicit, "sha256:")))
	if explicit == "" {
		return published, nil
	}
	if len(explicit) != 64 {
		return "", errors.New("--sha256 must be 64 hex characters")
	}
	if _, err := hex.DecodeString(explicit); err != nil {
		return "", fmt.Errorf("--sha256: %w", err)
	}
	if published != "" && explicit != published {
		return "", fmt.Errorf("--sha256 %s does not match the release digest %s", explicit, published)
	}
	return explicit, nil
}

// fetchArchive downloads one asset into dir, verifying the exact length and
// SHA-256 before publishing the file under its release name.
func fetchArchive(ctx context.Context, a releaseAsset, digest, dir string) (string, error) {
	if digest == "" {
		return "", fmt.Errorf("%s: the release publishes no SHA-256; pass --sha256", a.Name)
	}
	path := filepath.Join(dir, a.Name)
	if match, err := fileDigest(path, a.Size, digest); err != nil {
		return "", err
	} else if match {
		return path, nil
	}
	if a.URL == "" {
		return "", fmt.Errorf("%s: release asset has no download URL", a.Name)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, a.URL, nil)
	if err != nil {
		return "", err
	}
	client := &http.Client{Timeout: 30 * time.Minute}
	resp, err := client.Do(req)
	if err != nil {
		return "", fmt.Errorf("%s: %w", a.Name, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("%s: %s", a.Name, resp.Status)
	}
	tmp, err := os.CreateTemp(dir, ".download-*")
	if err != nil {
		return "", err
	}
	defer os.Remove(tmp.Name())
	h := sha256.New()
	n, err := io.Copy(io.MultiWriter(tmp, h), io.LimitReader(resp.Body, a.Size+1))
	closeErr := tmp.Close()
	if err != nil {
		return "", fmt.Errorf("%s: %w", a.Name, err)
	}
	got := hex.EncodeToString(h.Sum(nil))
	if n != a.Size || got != digest {
		return "", fmt.Errorf("%s: size or SHA-256 mismatch (size %d, want %d; sha256 %s, want %s)", a.Name, n, a.Size, got, digest)
	}
	if closeErr != nil {
		return "", closeErr
	}
	return path, os.Rename(tmp.Name(), path)
}

func fileDigest(path string, size int64, digest string) (bool, error) {
	info, err := os.Stat(path)
	if os.IsNotExist(err) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	if !info.Mode().IsRegular() || info.Size() != size {
		return false, nil
	}
	f, err := os.Open(path)
	if err != nil {
		return false, err
	}
	defer f.Close()
	h := sha256.New()
	n, err := io.Copy(h, io.LimitReader(f, size+1))
	return n == size && hex.EncodeToString(h.Sum(nil)) == digest, err
}
