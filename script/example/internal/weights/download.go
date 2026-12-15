// Package weights verifies example checkpoints before publishing them locally.
package weights

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"time"
)

var (
	errDigest = errors.New("unexpected checkpoint SHA-256")
	errSize   = errors.New("checkpoint too large")
)

// Download publishes the checkpoint at url to path after checking its
// SHA-256. A matching file in the local Hugging Face hub cache is reused
// (hard linked or copied) instead of downloading again. Existing files at
// path are never overwritten.
func Download(path, url, want string, limit int64) error {
	if _, err := os.Stat(path); err == nil {
		return fmt.Errorf("refusing to overwrite %s", path)
	} else if !os.IsNotExist(err) {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		return err
	}
	if ok, err := fromCache(path, url, want, limit); ok || err != nil {
		return err
	}
	fmt.Fprintln(os.Stderr, "Downloading", url)
	client := &http.Client{Timeout: 30 * time.Minute}
	resp, err := client.Get(url)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("download: %s", resp.Status)
	}
	return publish(path, resp.Body, want, limit)
}

// publish writes r to a temporary file beside path, checks size and digest,
// then hard links it into place so path only ever holds verified bytes.
func publish(path string, r io.Reader, want string, limit int64) error {
	tmp, err := os.CreateTemp(filepath.Dir(path), "weights-*.part")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	defer tmp.Close()
	digest := sha256.New()
	n, err := io.Copy(io.MultiWriter(tmp, digest), io.LimitReader(r, limit+1))
	if err != nil {
		return err
	}
	if n > limit {
		return fmt.Errorf("%w: over %d bytes", errSize, limit)
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if fmt.Sprintf("%x", digest.Sum(nil)) != want {
		return errDigest
	}
	return os.Link(tmp.Name(), path)
}
