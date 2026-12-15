// Package modelfetch publishes a single Hugging Face file at a local path,
// resolving and downloading it through the public hfcache package.
//
// It keeps the two guarantees the example and serve tasks relied on: when a
// pinned SHA-256 is supplied it is checked before the bytes are published, and
// an existing destination is never overwritten. Publishing uses a hard link, so
// a file on the same filesystem as the HF cache costs no extra space; across
// filesystems it is copied and verified instead.
//
// Every download therefore shares hfcache's behavior: mirror support through
// HF_ENDPOINT, tokens, Range-resumed downloads, offline mode, and the standard
// huggingface-cli cache layout.
package modelfetch

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/tingly-dev/tingly-infer/hfcache"
)

var (
	// ErrDigestMismatch means the resolved file did not match the pinned
	// SHA-256, so nothing was published.
	ErrDigestMismatch = errors.New("modelfetch: SHA-256 mismatch")
	// ErrTooLarge means the resolved file exceeded Request.MaxBytes, so nothing
	// was published.
	ErrTooLarge = errors.New("modelfetch: file exceeds the size limit")
)

// Request identifies one file in a Hugging Face repository and where to
// publish it.
type Request struct {
	Repo     string // org/name
	Revision string // branch, tag or commit; empty means main
	File     string // file path inside the repository
	Dest     string // local path to create
	SHA256   string // optional pinned SHA-256; empty accepts the HF LFS digest
	MaxBytes int64  // optional size limit; 0 means no limit
	Offline  bool   // forbid downloads (HF_HUB_OFFLINE=1 does the same)
	// Endpoint overrides HF_ENDPOINT (and the canonical site), for callers
	// that take a mirror from their own configuration.
	Endpoint string
}

// Result describes where the file came from and where it was published.
type Result struct {
	Dest     string
	Repo     string
	Revision string // requested revision, "main" when empty
	File     string
	CacheDir string         // hub cache root that served or received the file
	Snapshot string         // resolved snapshot commit
	Endpoint string         // mirror or upstream that was used
	Source   hfcache.Source // cache hit or fresh download
	Bytes    int64          // bytes downloaded by this call
	Verified int            // files whose LFS SHA-256 matched
	SizeOnly int            // files checked by size alone
	Offline  bool
}

// Describe renders one line naming the endpoint and cache root, so the fetch
// tasks show which mirror and cache they used.
func (r Result) Describe() string {
	origin := "downloaded"
	switch r.Source {
	case hfcache.FromCache:
		origin = "cache hit"
	case hfcache.FromDirectory:
		origin = "local directory"
	}
	var b strings.Builder
	fmt.Fprintf(&b, "%s/%s@%s: %s", r.Repo, r.File, r.Revision, origin)
	if r.Bytes > 0 {
		fmt.Fprintf(&b, " (%s)", hfcache.HumanBytes(r.Bytes))
	}
	fmt.Fprintf(&b, " via %s (cache %s) -> %s", r.Endpoint, r.CacheDir, r.Dest)
	if r.Offline {
		b.WriteString(" [offline]")
	}
	return b.String()
}

// Endpoint reports the Hugging Face base URL in effect: HF_ENDPOINT, else the
// canonical site. It mirrors the precedence hfcache uses when Options.Endpoint
// is empty.
func Endpoint() string {
	if v := strings.TrimSpace(os.Getenv("HF_ENDPOINT")); v != "" {
		return strings.TrimSuffix(v, "/")
	}
	return "https://huggingface.co"
}

// Fetch resolves req through hfcache, verifies the pinned digest and size
// limit, and publishes the bytes at req.Dest. A file already present at Dest is
// never replaced.
func Fetch(ctx context.Context, req Request) (Result, error) {
	if req.Repo == "" || req.File == "" || req.Dest == "" {
		return Result{}, errors.New("modelfetch: repo, file and dest are required")
	}
	if _, err := os.Stat(req.Dest); err == nil {
		return Result{}, fmt.Errorf("refusing to overwrite %s", req.Dest)
	} else if !os.IsNotExist(err) {
		return Result{}, err
	}
	if err := os.MkdirAll(filepath.Dir(req.Dest), 0o755); err != nil {
		return Result{}, err
	}
	revision := req.Revision
	if revision == "" {
		revision = "main"
	}

	r, err := hfcache.New(hfcache.Options{Offline: req.Offline, MaxFileBytes: req.MaxBytes, Endpoint: req.Endpoint})
	if err != nil {
		return Result{}, err
	}
	// Download is cache-first, so an already cached file needs no network and
	// works offline; otherwise it is fetched from the configured endpoint.
	res, file, real, err := resolve(ctx, r, req)
	if err != nil {
		return Result{}, err
	}
	err = publish(real, req.Dest, req.SHA256, req.MaxBytes)
	if errors.Is(err, ErrDigestMismatch) && res.Source == hfcache.FromCache && !req.Offline && !offlineEnv() {
		// The cache holds bytes that do not match the pinned manifest (a
		// corrupted blob or a stale snapshot for a moving ref). Drop the
		// snapshot entry and let hfcache fetch the file again. A blob named for
		// the pinned digest but holding other bytes is corrupt, so remove it
		// too; a blob named for a different digest is valid and stays.
		if rmErr := os.Remove(file); rmErr == nil {
			if req.SHA256 != "" && filepath.Base(real) == req.SHA256 {
				os.Remove(real)
			}
			if res2, _, real2, err2 := resolve(ctx, r, req); err2 == nil {
				if err3 := publish(real2, req.Dest, req.SHA256, req.MaxBytes); err3 == nil {
					res, err = res2, nil
				} else {
					err = err3
				}
			} else {
				err = err2
			}
		}
	}
	if err != nil {
		return Result{}, err
	}
	endpoint := req.Endpoint
	if endpoint == "" {
		endpoint = Endpoint()
	} else {
		endpoint = strings.TrimSuffix(endpoint, "/")
	}
	return Result{
		Dest: req.Dest, Repo: req.Repo, Revision: revision, File: req.File,
		CacheDir: res.Root, Snapshot: res.Revision, Endpoint: endpoint,
		Source: res.Source, Bytes: res.Bytes, Verified: res.Verified,
		SizeOnly: res.SizeOnly, Offline: req.Offline || offlineEnv(),
	}, nil
}

// resolve returns the hfcache result and the snapshot entry (and its real
// target, so a hard link does not point back into the cache layout).
func resolve(ctx context.Context, r *hfcache.Resolver, req Request) (hfcache.Result, string, string, error) {
	res, err := r.Download(ctx, req.Repo, req.Revision, []string{req.File})
	if err != nil {
		return hfcache.Result{}, "", "", err
	}
	file := filepath.Join(res.Dir, req.File)
	real, err := filepath.EvalSymlinks(file)
	if err != nil {
		return hfcache.Result{}, "", "", err
	}
	return res, file, real, nil
}

// publish links or copies src to dest after checking the size limit and, when
// want is set, the SHA-256. Verification happens through the same inode that is
// published, so dest never holds bytes that were not checked.
func publish(src, dest, want string, limit int64) error {
	info, err := os.Stat(src)
	if err != nil {
		return err
	}
	if limit > 0 && info.Size() > limit {
		return fmt.Errorf("%w: %s is %d bytes, limit %d", ErrTooLarge, src, info.Size(), limit)
	}
	dir := filepath.Dir(dest)
	// Hard link beside dest first: no copy and the checked bytes are the
	// published bytes. This fails across filesystems.
	tmp, err := os.CreateTemp(dir, "weights-*.link")
	if err != nil {
		return err
	}
	name := tmp.Name()
	tmp.Close()
	os.Remove(name)
	if err := os.Link(src, name); err == nil {
		defer os.Remove(name)
		if err := verify(name, want); err != nil {
			return err
		}
		return os.Link(name, dest)
	}
	// Different filesystem: copy, verify, then rename into place.
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	out, err := os.CreateTemp(dir, "weights-*.part")
	if err != nil {
		return err
	}
	tmpName := out.Name()
	defer os.Remove(tmpName)
	h := sha256.New()
	n, err := io.Copy(io.MultiWriter(out, h), in)
	if cerr := out.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		return err
	}
	if limit > 0 && n > limit {
		return fmt.Errorf("%w: %s is %d bytes, limit %d", ErrTooLarge, src, n, limit)
	}
	if want != "" {
		if got := hex.EncodeToString(h.Sum(nil)); got != want {
			return fmt.Errorf("%w: %s has sha256 %s, pinned %s", ErrDigestMismatch, src, got, want)
		}
	}
	return os.Rename(tmpName, dest)
}

// VerifyFile checks that path already holds the pinned bytes: the exact size
// when size is positive and the SHA-256 when want is non-empty. It returns the
// content SHA-256 so callers can compare other pins against the same read. It
// never downloads or rewrites anything, so operator checks can verify a
// deployment in place.
func VerifyFile(path, want string, size int64) (string, error) {
	info, err := os.Stat(path)
	if err != nil {
		return "", err
	}
	if !info.Mode().IsRegular() {
		return "", fmt.Errorf("%s is not a regular file", path)
	}
	if size > 0 && info.Size() != size {
		return "", fmt.Errorf("%s has size %d, pinned %d", path, info.Size(), size)
	}
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	got := hex.EncodeToString(h.Sum(nil))
	if want != "" && got != strings.ToLower(want) {
		return got, fmt.Errorf("%w: %s has sha256 %s, pinned %s", ErrDigestMismatch, path, got, want)
	}
	return got, nil
}

// verify reads path and compares its SHA-256 with want. An empty want accepts
// the file as-is; hfcache has already checked the LFS digest it downloaded.
func verify(path, want string) error {
	if want == "" {
		return nil
	}
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return err
	}
	if got := hex.EncodeToString(h.Sum(nil)); got != want {
		return fmt.Errorf("%w: %s has sha256 %s, pinned %s", ErrDigestMismatch, path, got, want)
	}
	return nil
}

func offlineEnv() bool {
	switch strings.ToLower(os.Getenv("HF_HUB_OFFLINE")) {
	case "1", "true", "yes":
		return true
	}
	return false
}
