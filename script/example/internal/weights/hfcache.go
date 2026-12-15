package weights

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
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

// segment matches one path element of a Hub repo, revision or file name.
var segment = regexp.MustCompile(`^[A-Za-z0-9._-]+$`)

// cachedCandidates lists where a huggingface.co resolve URL may already sit
// in the hub cache: the content-addressed LFS blob named by its SHA-256, and
// the snapshot entry for the URL's revision (a commit or a ref such as main).
func cachedCandidates(cache, rawURL, want string) []string {
	u, err := url.Parse(rawURL)
	if err != nil || cache == "" || u.Host != "huggingface.co" || !segment.MatchString(want) {
		return nil
	}
	// /{org}/{name}/resolve/{revision}/{file...}; EscapedPath keeps %2F
	// from shifting segments.
	parts := strings.Split(strings.TrimPrefix(u.EscapedPath(), "/"), "/")
	if len(parts) < 5 || parts[2] != "resolve" {
		return nil
	}
	for _, p := range parts {
		if !segment.MatchString(p) || p == "." || p == ".." {
			return nil
		}
	}
	repo := filepath.Join(cache, "models--"+parts[0]+"--"+parts[1])
	out := []string{filepath.Join(repo, "blobs", want)}
	rev := parts[3]
	if ref, err := os.ReadFile(filepath.Join(repo, "refs", rev)); err == nil {
		rev = strings.TrimSpace(string(ref))
	}
	if segment.MatchString(rev) && rev != "." && rev != ".." {
		out = append(out, filepath.Join(append([]string{repo, "snapshots", rev}, parts[4:]...)...))
	}
	return out
}

// fromCache publishes a verified hub-cache file at path and reports false
// when none matches. Each distinct file is read once: it is hard linked to a
// temporary name beside path and verified through that link, so the bytes
// checked are the bytes published, then linked into place. Across
// filesystems it is copied and verified instead.
func fromCache(path, rawURL, want string, limit int64) (bool, error) {
	seen := map[string]bool{}
	for _, src := range cachedCandidates(HubCache(), rawURL, want) {
		real, err := filepath.EvalSymlinks(src)
		if err != nil || seen[real] {
			continue
		}
		seen[real] = true
		info, err := os.Stat(real)
		if err != nil || !info.Mode().IsRegular() || info.Size() > limit {
			continue
		}
		linked, err := linkVerified(real, path, want, limit)
		if errors.Is(err, errDigest) {
			continue
		}
		if err == nil && !linked {
			// Different filesystem: copy, then hash the copy.
			var f *os.File
			if f, err = os.Open(real); err != nil {
				continue
			}
			err = publish(path, f, want, limit)
			f.Close()
			if errors.Is(err, errDigest) || errors.Is(err, errSize) {
				continue
			}
		}
		if err != nil {
			return false, err
		}
		fmt.Fprintln(os.Stderr, "Using Hugging Face cache", src)
		return true, nil
	}
	return false, nil
}

// linkVerified hard links src to a temporary name beside path, checks the
// digest through the link and publishes it. It reports false when src cannot
// be linked (for example across filesystems) and errDigest on a mismatch.
func linkVerified(src, path, want string, limit int64) (bool, error) {
	tmp, err := os.CreateTemp(filepath.Dir(path), "weights-*.link")
	if err != nil {
		return false, err
	}
	name := tmp.Name()
	tmp.Close()
	os.Remove(name)
	if os.Link(src, name) != nil {
		return false, nil
	}
	defer os.Remove(name)
	ok, err := matches(name, want, limit)
	if err != nil {
		return true, err
	}
	if !ok {
		return true, errDigest
	}
	return true, os.Link(name, path)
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
