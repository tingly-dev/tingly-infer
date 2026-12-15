package weights

import (
	"crypto/sha256"
	"fmt"
	"io"
	"net/url"
	"os"
	"path/filepath"
	"strings"
)

// HubCache returns the Hugging Face hub cache directory, following the
// huggingface_hub resolution order: HF_HUB_CACHE, HF_HOME/hub,
// XDG_CACHE_HOME/huggingface/hub, then ~/.cache/huggingface/hub.
func HubCache() string {
	if dir := os.Getenv("HF_HUB_CACHE"); dir != "" {
		return dir
	}
	if dir := os.Getenv("HF_HOME"); dir != "" {
		return filepath.Join(dir, "hub")
	}
	if dir := os.Getenv("XDG_CACHE_HOME"); dir != "" {
		return filepath.Join(dir, "huggingface", "hub")
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return ""
	}
	return filepath.Join(home, ".cache", "huggingface", "hub")
}

// cachedCandidates lists where a huggingface.co resolve URL may already sit
// in the hub cache: the content-addressed LFS blob named by its SHA-256, and
// the snapshot entry for the URL's revision (a commit or a ref such as main).
func cachedCandidates(cache, rawURL, want string) []string {
	u, err := url.Parse(rawURL)
	if err != nil || cache == "" || u.Host != "huggingface.co" {
		return nil
	}
	// /{org}/{name}/resolve/{revision}/{file...}
	parts := strings.Split(strings.TrimPrefix(u.Path, "/"), "/")
	if len(parts) < 5 || parts[2] != "resolve" {
		return nil
	}
	for _, p := range parts {
		if p == "" || p == "." || p == ".." {
			return nil
		}
	}
	repo := filepath.Join(cache, "models--"+parts[0]+"--"+parts[1])
	out := []string{filepath.Join(repo, "blobs", want)}
	rev := parts[3]
	if ref, err := os.ReadFile(filepath.Join(repo, "refs", rev)); err == nil {
		rev = strings.TrimSpace(string(ref))
	}
	if rev != "" && !strings.ContainsAny(rev, `/\`) {
		out = append(out, filepath.Join(append([]string{repo, "snapshots", rev}, parts[4:]...)...))
	}
	return out
}

// fromCache publishes a verified copy of a hub-cache file at path. It hard
// links when the cache shares the filesystem and copies otherwise. It reports
// false when no cached file matches the expected digest and size limit.
func fromCache(path, rawURL, want string, limit int64) (bool, error) {
	for _, src := range cachedCandidates(HubCache(), rawURL, want) {
		info, err := os.Stat(src)
		if err != nil || !info.Mode().IsRegular() || info.Size() > limit {
			continue
		}
		if ok, err := matches(src, want, limit); err != nil || !ok {
			continue
		}
		fmt.Fprintln(os.Stderr, "Using Hugging Face cache", src)
		if real, err := filepath.EvalSymlinks(src); err == nil && os.Link(real, path) == nil {
			return true, nil
		}
		f, err := os.Open(src)
		if err != nil {
			return false, err
		}
		defer f.Close()
		return true, publish(path, f, want, limit)
	}
	return false, nil
}

func matches(path, want string, limit int64) (bool, error) {
	f, err := os.Open(path)
	if err != nil {
		return false, err
	}
	defer f.Close()
	digest := sha256.New()
	if _, err := io.Copy(digest, io.LimitReader(f, limit+1)); err != nil {
		return false, err
	}
	return fmt.Sprintf("%x", digest.Sum(nil)) == want, nil
}
