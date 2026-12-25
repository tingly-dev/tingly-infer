package modelfetch

import (
	"context"
	"errors"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"github.com/tingly-dev/tingly-infer/hfcache"
)

// Progress reports one file after the whole batch has been downloaded and
// published. Callbacks are delivered on the calling goroutine in request order,
// so a terminal writer needs no extra locking and lines never interleave.
type Progress struct {
	Index, Total int    // position in the request list (1-based) and batch size
	Repo         string // org/name shared by the batch
	File         string // repository path
	Dest         string // where the file was published
	Bytes        int64  // bytes downloaded for this file by this call
	TotalBytes   int64  // aggregate downloaded by the files reported so far
	Verified     bool   // a pinned SHA-256 was checked for this file
	Source       hfcache.Source
}

// OnBytes reports bytes received while one file downloads. Have includes a
// resumed prefix; Total is the expected size, or 0 when the tree did not
// publish one.
type OnBytes struct {
	File  string // repository path
	Have  int64
	Total int64
}

// BatchOptions controls one FetchManyWith call.
type BatchOptions struct {
	// Progress is called once per file in request order after the batch is
	// complete. May be nil.
	Progress func(Progress)
	// CacheDir overrides the Hugging Face hub cache root. Empty uses the
	// standard HF_HUB_CACHE / HF_HOME search order.
	CacheDir string
	// Concurrency caps how many files download at once; zero or negative uses
	// hfcache's default.
	Concurrency int
	// OnBytes is called periodically while response bodies are copied to disk.
	// Calls are serialized by hfcache. May be nil.
	OnBytes func(OnBytes)
}

// FileError ties a batch failure to the request it came from, so a command can
// name the file it failed on. It unwraps to the original error, which keeps
// errors.Is checks such as hfcache.ErrOffline working.
type FileError struct {
	File string // repository path
	Dest string // destination that was not published
	Err  error
}

func (e *FileError) Error() string {
	if e.Dest != "" {
		return fmt.Sprintf("modelfetch: %s -> %s: %v", e.File, e.Dest, e.Err)
	}
	return fmt.Sprintf("modelfetch: %s: %v", e.File, e.Err)
}

func (e *FileError) Unwrap() error { return e.Err }

// batch is the validated, shared part of a FetchMany call.
type batch struct {
	repo, revision, endpoint string
	offline                  bool
	maxBytes                 int64
	files                    []string // unique repository paths in request order
}

// FetchMany downloads several files of one repository and revision through a
// single hfcache.Download call, then publishes each at its destination.
//
// The batch shares repo, revision, endpoint and offline mode; per-file SHA-256
// and MaxBytes stay per request. hfcache takes one batch-wide early size bound,
// used only when every request declares a limit (the largest one); a request
// with no limit disables it, and every file is always checked against its own
// limit while it is staged. A destination that already exists aborts the batch
// before any download. All files are downloaded and verified into the shared
// cache, staged beside their destination, and only then linked into place; if
// any file fails, every staged file is removed and destinations that this call
// created are rolled back, so a partial batch never looks complete.
//
// progress may be nil. When set, it is called once per file in request order
// after the batch is complete.
func FetchMany(ctx context.Context, reqs []Request, progress func(Progress)) ([]Result, error) {
	return FetchManyWith(ctx, reqs, BatchOptions{Progress: progress})
}

// FetchManyWith is FetchMany with byte progress and a concurrency cap. The
// guarantees are otherwise identical.
func FetchManyWith(ctx context.Context, reqs []Request, opt BatchOptions) ([]Result, error) {
	if len(reqs) == 0 {
		return nil, errors.New("modelfetch: no files to fetch")
	}
	b, err := prepare(reqs)
	if err != nil {
		return nil, err
	}

	// Record what hfcache downloaded per file. Its callbacks may run
	// concurrently; calls are serialized by hfcache, but keep the maps safe if
	// a future version relaxes that.
	var mu sync.Mutex
	downloaded := make(map[string]int64, len(b.files))
	lfsChecked := make(map[string]bool, len(b.files))
	transferred := make(map[string]bool, len(b.files))
	var onBytes func(hfcache.ByteProgress)
	if opt.OnBytes != nil {
		onBytes = func(p hfcache.ByteProgress) {
			opt.OnBytes(OnBytes{File: p.Path, Have: p.Have, Total: p.Total})
		}
	}
	r, err := hfcache.New(hfcache.Options{
		CacheDir:     opt.CacheDir,
		Offline:      b.offline,
		MaxFileBytes: b.maxBytes,
		Endpoint:     b.endpoint,
		Concurrency:  opt.Concurrency,
		OnBytes:      onBytes,
		Progress: func(p hfcache.Progress) {
			mu.Lock()
			downloaded[p.Path] += p.Bytes
			if p.Bytes > 0 {
				transferred[p.Path] = true
			}
			if p.SHA256 {
				lfsChecked[p.Path] = true
			}
			mu.Unlock()
		},
	})
	if err != nil {
		return nil, err
	}

	res, err := r.Download(ctx, b.repo, b.revision, b.files)
	if err != nil {
		return nil, b.attribute(reqs, err)
	}

	// Stage every file beside its destination first. Staging links into the
	// cache when possible (no extra space) or copies across filesystems, and
	// verifies the pinned digest through the very inode that will be published.
	// Nothing is visible at a destination until every file has been staged.
	ready, retry, err := stageAll(reqs, res.Dir, true)
	if err != nil {
		return nil, err
	}
	if len(retry) > 0 {
		// A stale or corrupt cache entry can be dropped and fetched again. A
		// file whose bytes came over the wire in this call must not be retried:
		// the endpoint itself served the wrong bytes.
		for _, s := range retry {
			file := reqs[s.req].File
			if b.offline || offlineEnv() || (downloaded[file] > 0 || lfsChecked[file]) {
				for _, staged := range ready {
					os.Remove(staged.tmp)
				}
				return nil, s.err
			}
		}
		// The cache served bytes that do not match a pinned manifest (a stale
		// snapshot for a moving ref, or a corrupted blob). Drop those snapshot
		// entries and fetch again, exactly as Fetch does for one file.
		for _, s := range ready {
			os.Remove(s.tmp)
		}
		for _, s := range retry {
			dropSnapshotFile(res.Dir, reqs[s.req])
		}
		res, err = r.Download(ctx, b.repo, b.revision, b.files)
		if err != nil {
			return nil, b.attribute(reqs, err)
		}
		ready, _, err = stageAll(reqs, res.Dir, false)
		if err != nil {
			return nil, err
		}
	}

	// Commit in request order. A failure rolls back the destinations this call
	// created (the preflight proved they were absent), leaving none behind.
	var committed []string
	for _, s := range ready {
		req := reqs[s.req]
		if err := commit(s.tmp, req.Dest); err != nil {
			for _, rest := range ready {
				os.Remove(rest.tmp)
			}
			for _, dest := range committed {
				os.Remove(dest)
			}
			return nil, &FileError{File: req.File, Dest: req.Dest, Err: err}
		}
		committed = append(committed, req.Dest)
	}

	endpoint := b.endpoint
	if endpoint == "" {
		endpoint = Endpoint()
	}
	results := make([]Result, len(reqs))
	seen := make(map[string]bool, len(b.files))
	for i, req := range reqs {
		// A file requested for several destinations was downloaded once; count
		// its bytes on the first request so the results add up to res.Bytes.
		var n int64
		if !seen[req.File] {
			n = downloaded[req.File]
			seen[req.File] = true
		}
		verified, sizeOnly := 0, 0
		if lfsChecked[req.File] {
			verified = 1
		} else if n > 0 {
			sizeOnly = 1
		}
		if req.SHA256 != "" {
			// stage checked the pinned digest through the published bytes.
			verified, sizeOnly = 1, 0
		}
		// hfcache reports one Source for the whole call. Within a download call a
		// file with no transferred bytes was linked from an existing blob, so
		// describe it per file instead of calling every sibling "downloaded".
		// transferred is per repository file, so a second destination for a file
		// downloaded once in this batch is still reported as a download.
		source := res.Source
		if source == hfcache.FromDownload && !transferred[req.File] && !lfsChecked[req.File] {
			source = hfcache.FromCache
		}
		results[i] = Result{
			Dest: req.Dest, Repo: b.repo, Revision: b.revision, File: req.File,
			CacheDir: res.Root, Snapshot: res.Revision, Endpoint: RedactEndpoint(endpoint),
			Source: source, Bytes: n, Verified: verified, SizeOnly: sizeOnly,
			Offline: b.offline || offlineEnv(),
		}
	}
	if opt.Progress != nil {
		var sum int64
		for i := range results {
			sum += results[i].Bytes
			opt.Progress(Progress{
				Index: i + 1, Total: len(results), Repo: results[i].Repo,
				File: results[i].File, Dest: results[i].Dest,
				Bytes: results[i].Bytes, TotalBytes: sum,
				Verified: results[i].Verified > 0, Source: results[i].Source,
			})
		}
	}
	return results, nil
}

// stagedFile is a verified temporary file ready to be committed at a request's
// destination. req is the request index.
type stagedFile struct {
	req int
	tmp string
}

// staleFile is a request whose staged bytes failed the pinned digest, kept so
// the caller can drop the cache entry and retry.
type staleFile struct {
	req int
	err *FileError
}

// stageAll stages every request from the snapshot directory. When retryStale is
// set, a pinned digest mismatch is collected in retry instead of failing the
// batch, so the caller can drop stale cache entries once and try again. Staged
// temporaries are removed on error.
func stageAll(reqs []Request, dir string, retryStale bool) (ready []stagedFile, retry []staleFile, err error) {
	ready = make([]stagedFile, 0, len(reqs))
	cleanup := func() {
		for _, s := range ready {
			os.Remove(s.tmp)
		}
	}
	for i, req := range reqs {
		real, err := filepath.EvalSymlinks(filepath.Join(dir, req.File))
		if err != nil {
			cleanup()
			return nil, nil, &FileError{File: req.File, Dest: req.Dest, Err: err}
		}
		tmp, err := stage(real, req.Dest, req.SHA256, req.MaxBytes)
		if err != nil {
			fe := &FileError{File: req.File, Dest: req.Dest, Err: err}
			if retryStale && errors.Is(err, ErrDigestMismatch) {
				retry = append(retry, staleFile{req: i, err: fe})
				continue
			}
			cleanup()
			return nil, nil, fe
		}
		ready = append(ready, stagedFile{req: i, tmp: tmp})
	}
	return ready, retry, nil
}

// dropSnapshotFile removes a snapshot entry whose cached bytes failed the
// pinned digest. A blob named for the pinned digest also holding other bytes is
// corrupt, so it is removed too; a blob named for a different digest is valid
// and stays. This mirrors the single-file recovery in Fetch.
func dropSnapshotFile(dir string, req Request) {
	path := filepath.Join(dir, req.File)
	real, err := filepath.EvalSymlinks(path)
	if err != nil {
		return
	}
	if err := os.Remove(path); err != nil {
		return
	}
	if req.SHA256 != "" && strings.ToLower(filepath.Base(real)) == strings.ToLower(req.SHA256) {
		os.Remove(real)
	}
}

// prepare validates a batch and rejects existing destinations before any
// network or cache work. Errors that identify a request are *FileError.
func prepare(reqs []Request) (*batch, error) {
	b := &batch{}
	seenDest := make(map[string]bool, len(reqs))
	seenFile := make(map[string]bool, len(reqs))
	unlimited := false
	for i, req := range reqs {
		if req.Repo == "" || req.File == "" || req.Dest == "" {
			return nil, &FileError{File: req.File, Dest: req.Dest, Err: errors.New("repo, file and dest are required")}
		}
		revision := req.Revision
		if revision == "" {
			revision = "main"
		}
		endpoint := strings.TrimSuffix(req.Endpoint, "/")
		if i == 0 {
			b.repo, b.revision, b.endpoint, b.offline = req.Repo, revision, endpoint, req.Offline
		} else if req.Repo != b.repo || revision != b.revision || endpoint != b.endpoint || req.Offline != b.offline {
			return nil, fmt.Errorf("modelfetch: a batch must share repo, revision, endpoint and offline mode: %s@%s vs %s@%s",
				b.repo, b.revision, req.Repo, revision)
		}
		if seenDest[req.Dest] {
			return nil, &FileError{File: req.File, Dest: req.Dest, Err: errors.New("duplicate destination in batch")}
		}
		seenDest[req.Dest] = true
		if !seenFile[req.File] {
			seenFile[req.File] = true
			b.files = append(b.files, req.File)
		}
		if req.MaxBytes > b.maxBytes {
			b.maxBytes = req.MaxBytes
		}
		if req.MaxBytes <= 0 {
			unlimited = true
		}
	}
	// hfcache has one batch-wide early bound. Apply a bound only when every
	// request declares one; otherwise a file with no limit would be rejected by
	// a sibling's limit. A file's own MaxBytes is enforced when it is staged
	// either way.
	if unlimited {
		b.maxBytes = 0
	}
	for _, req := range reqs {
		if _, err := os.Stat(req.Dest); err == nil {
			return nil, &FileError{File: req.File, Dest: req.Dest, Err: fmt.Errorf("refusing to overwrite %s", req.Dest)}
		} else if !os.IsNotExist(err) {
			return nil, &FileError{File: req.File, Dest: req.Dest, Err: err}
		}
	}
	return b, nil
}

// attribute names the file an hfcache error came from when the error text
// carries its path. hfcache reports HTTP failures with the resolve URL, where
// each path segment is percent-encoded. When no file can be identified the
// error is wrapped with the repository and revision instead.
func (b *batch) attribute(reqs []Request, err error) error {
	msg := err.Error()
	best := -1
	for i, req := range reqs {
		if !strings.Contains(msg, req.File) && !strings.Contains(msg, escapePath(req.File)) {
			continue
		}
		if best < 0 || len(req.File) > len(reqs[best].File) {
			best = i
		}
	}
	if best >= 0 {
		return &FileError{File: reqs[best].File, Dest: reqs[best].Dest, Err: err}
	}
	return fmt.Errorf("modelfetch: %s@%s: %w", b.repo, b.revision, err)
}

// escapePath mirrors how hfcache escapes a repository path in a resolve URL:
// each segment is escaped, the separators are kept.
func escapePath(file string) string {
	parts := strings.Split(file, "/")
	for i := range parts {
		parts[i] = url.PathEscape(parts[i])
	}
	return strings.Join(parts, "/")
}
