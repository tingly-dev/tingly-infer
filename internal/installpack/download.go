package installpack

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

// Errors reported by Download. Test them with errors.Is.
var (
	// ErrOffline means the archive is not cached and downloads are disabled.
	ErrOffline = errors.New("installpack: offline")
	// ErrDigestMismatch means the downloaded bytes did not match the pinned SHA-256.
	ErrDigestMismatch = errors.New("installpack: digest mismatch")
	// ErrSizeMismatch means the downloaded bytes did not match the pinned size.
	ErrSizeMismatch = errors.New("installpack: size mismatch")
)

const (
	maxDownloadAttempts = 3
	progressThreshold   = 1 << 20
	progressInterval    = 100 * time.Millisecond
)

// Download fetches url into path unless a verified copy already exists there.
//
// It reuses a verified archive without touching the network. A partial
// path+".part" is resumed with a Range request, and a response that ends early
// is retried up to three times, continuing from the bytes already on disk. The
// file is published only after its exact size and SHA-256 match, so path never
// holds unverified bytes. offline forbids network access: a missing archive
// returns an error wrapping ErrOffline.
//
// onProgress, when set, receives the cumulative bytes for this archive,
// throttled to about one update per MiB or 100 ms, plus a final update. It must
// not block.
func Download(ctx context.Context, client *http.Client, url, path, name string, size int64, sum string, offline bool, onProgress func(done, total int64)) (fromCache bool, err error) {
	if url == "" || path == "" || name == "" || size <= 0 || len(sum) != 64 {
		return false, fmt.Errorf("installpack: invalid download for %q", name)
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if hit, err := cachedArchive(path, size, sum); err != nil {
		return false, err
	} else if hit {
		if onProgress != nil {
			onProgress(size, size)
		}
		return true, nil
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return false, err
	}
	release, err := acquireLock(ctx, path+".lock")
	if err != nil {
		return false, err
	}
	defer release()
	// Another caller may have finished while this one waited for the lock.
	if hit, err := cachedArchive(path, size, sum); err != nil {
		return false, err
	} else if hit {
		if onProgress != nil {
			onProgress(size, size)
		}
		return true, nil
	}
	if offline {
		return false, fmt.Errorf("%w: %s is not cached in %s", ErrOffline, name, path)
	}
	if client == nil {
		client = &http.Client{Timeout: 30 * time.Minute}
	}
	part := path + ".part"
	var lastErr error
	for attempt := 1; attempt <= maxDownloadAttempts; attempt++ {
		if err := ctx.Err(); err != nil {
			return false, err
		}
		have := fileSize(part)
		if have < 0 {
			have = 0
		}
		if have > size {
			os.Remove(part)
			have = 0
		}
		if have == size {
			// A previous attempt received every byte but stopped before the
			// rename. Verify and publish it instead of asking again.
			if err := finalizePart(part, path, name, size, sum, onProgress); err == nil {
				return false, nil
			}
			os.Remove(part)
			have = 0
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
		if err != nil {
			return false, err
		}
		req.Header.Set("Accept-Encoding", "identity")
		if have > 0 {
			req.Header.Set("Range", fmt.Sprintf("bytes=%d-", have))
		}
		resp, err := client.Do(req)
		if err != nil {
			if ctx.Err() != nil {
				return false, ctx.Err()
			}
			lastErr = fmt.Errorf("%s: %w", name, err)
			if attempt == maxDownloadAttempts {
				return false, lastErr
			}
			if err := sleepCtx(ctx, backoff(attempt)); err != nil {
				return false, err
			}
			continue
		}
		switch resp.StatusCode {
		case http.StatusOK:
			// The server ignored Range (or none was sent): restart from zero.
			have = 0
		case http.StatusPartialContent:
			start, ok := contentRangeStart(resp.Header.Get("Content-Range"))
			if !ok || start != have {
				resp.Body.Close()
				os.Remove(part)
				lastErr = fmt.Errorf("%s: server resumed at an unexpected offset (want %d)", name, have)
				continue
			}
		case http.StatusRequestedRangeNotSatisfiable:
			resp.Body.Close()
			os.Remove(part)
			lastErr = fmt.Errorf("%s: range %d not satisfiable", name, have)
			continue
		default:
			resp.Body.Close()
			return false, fmt.Errorf("%s: %s", name, resp.Status)
		}
		n, copyErr := writePart(resp.Body, part, have, size, sum, name, onProgress)
		resp.Body.Close()
		if copyErr != nil {
			if ctx.Err() != nil {
				return false, ctx.Err()
			}
			if errors.Is(copyErr, ErrDigestMismatch) {
				return false, copyErr
			}
			lastErr = copyErr
			if attempt == maxDownloadAttempts {
				return false, lastErr
			}
			if err := sleepCtx(ctx, backoff(attempt)); err != nil {
				return false, err
			}
			// The partial file (if any) is kept and resumed on the next attempt.
			continue
		}
		total := have + n
		if err := publishPart(part, path, name, total, size, sum); err != nil {
			lastErr = err
			if errors.Is(err, ErrSizeMismatch) && attempt < maxDownloadAttempts {
				continue
			}
			return false, err
		}
		return false, nil
	}
	return false, lastErr
}

// writePart appends body to part. A body shorter than expected is reported so
// the caller can resume; the partial bytes stay on disk.
func writePart(body io.Reader, part string, have, size int64, sum, name string, onProgress func(done, total int64)) (int64, error) {
	flags := os.O_CREATE | os.O_WRONLY
	if have == 0 {
		flags |= os.O_TRUNC
	} else {
		flags |= os.O_APPEND
	}
	out, err := os.OpenFile(part, flags, 0o644)
	if err != nil {
		return 0, err
	}
	var prefixHash = sha256.New()
	if have > 0 {
		prev, err := os.Open(part)
		if err != nil {
			out.Close()
			return 0, err
		}
		_, err = io.Copy(prefixHash, prev)
		prev.Close()
		if err != nil {
			out.Close()
			return 0, err
		}
	}
	pr := &progressReader{body: body, onProgress: onProgress, done: have, total: size, last: time.Now()}
	n, copyErr := io.Copy(io.MultiWriter(out, prefixHash), io.LimitReader(pr, size-have+1))
	pr.finish()
	closeErr := out.Close()
	if copyErr != nil {
		return n, copyErr
	}
	if closeErr != nil {
		return n, closeErr
	}
	// Verify the full stream here so the caller can distinguish a short body
	// (resumable) from wrong bytes (discard and fail). The hash is not kept
	// beyond this call, so publishPart hashes the complete small archive again.
	got := prefixHash.Sum(nil)
	if have+n != size {
		return n, fmt.Errorf("%w: %s: got %d of %d bytes", ErrSizeMismatch, name, have+n, size)
	}
	if hex.EncodeToString(got) != sum {
		os.Remove(part)
		return n, fmt.Errorf("%w: %s: sha256 %x, pinned %s", ErrDigestMismatch, name, got, sum)
	}
	return n, nil
}

func publishPart(part, path, name string, total, size int64, sum string) error {
	if total != size {
		return fmt.Errorf("%w: %s: got %d of %d bytes", ErrSizeMismatch, name, total, size)
	}
	if err := verifyArchive(part, size, sum); err != nil {
		os.Remove(part)
		return err
	}
	return os.Rename(part, path)
}

// finalizePart publishes an already complete .part file after verification.
func finalizePart(part, path, name string, size int64, sum string, onProgress func(done, total int64)) error {
	if err := verifyArchive(part, size, sum); err != nil {
		return err
	}
	if err := os.Rename(part, path); err != nil {
		return err
	}
	if onProgress != nil {
		onProgress(size, size)
	}
	return nil
}

// cachedArchive reports whether path is a regular file matching size and sum.
func cachedArchive(path string, size int64, sum string) (bool, error) {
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
	if info.Size() != size {
		return false, nil
	}
	if err := verifyArchive(path, size, sum); err != nil {
		if errors.Is(err, ErrDigestMismatch) || errors.Is(err, ErrSizeMismatch) {
			return false, nil
		}
		return false, err
	}
	return true, nil
}

func verifyArchive(path string, size int64, sum string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	h := sha256.New()
	n, err := io.Copy(h, io.LimitReader(f, size+1))
	if err != nil {
		return err
	}
	if n != size {
		return fmt.Errorf("%w: %s: got %d of %d bytes", ErrSizeMismatch, path, n, size)
	}
	if got := hex.EncodeToString(h.Sum(nil)); got != sum {
		return fmt.Errorf("%w: %s: sha256 %s, pinned %s", ErrDigestMismatch, path, got, sum)
	}
	return nil
}

func fileSize(path string) int64 {
	info, err := os.Stat(path)
	if err != nil {
		return -1
	}
	return info.Size()
}

func contentRangeStart(v string) (int64, bool) {
	v = strings.TrimSpace(v)
	if !strings.HasPrefix(v, "bytes ") {
		return 0, false
	}
	rest := strings.TrimPrefix(v, "bytes ")
	startPart, _, ok := strings.Cut(rest, "-")
	if !ok {
		return 0, false
	}
	n, err := strconv.ParseInt(strings.TrimSpace(startPart), 10, 64)
	if err != nil || n < 0 {
		return 0, false
	}
	return n, true
}

func backoff(attempt int) time.Duration {
	return time.Duration(200<<uint(attempt-1)) * time.Millisecond
}

func sleepCtx(ctx context.Context, d time.Duration) error {
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-time.After(d):
		return nil
	}
}

// acquireLock serializes downloads of one archive across goroutines and
// processes. A lock left behind by a dead process is reclaimed after ten
// minutes so a crash does not wedge future installs.
func acquireLock(ctx context.Context, path string) (release func(), err error) {
	for {
		f, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o644)
		if err == nil {
			fmt.Fprintf(f, "%d\n", os.Getpid())
			f.Close()
			return func() { os.Remove(path) }, nil
		}
		if !os.IsExist(err) {
			return nil, err
		}
		if info, serr := os.Stat(path); serr == nil && time.Since(info.ModTime()) > 10*time.Minute {
			os.Remove(path)
			continue
		}
		if serr := sleepCtx(ctx, 25*time.Millisecond); serr != nil {
			return nil, serr
		}
	}
}

// progressReader reports cumulative bytes while a response is copied.
type progressReader struct {
	body       io.Reader
	onProgress func(done, total int64)
	done       int64
	total      int64
	sent       int64
	last       time.Time
}

func (p *progressReader) Read(b []byte) (int, error) {
	n, err := p.body.Read(b)
	if n > 0 {
		p.done += int64(n)
		now := time.Now()
		if p.onProgress != nil && (p.done-p.sent >= progressThreshold || now.Sub(p.last) >= progressInterval) {
			p.sent = p.done
			p.last = now
			p.onProgress(p.done, p.total)
		}
	}
	return n, err
}

func (p *progressReader) finish() {
	if p.onProgress != nil && p.sent != p.done {
		p.sent = p.done
		p.onProgress(p.done, p.total)
	}
}
