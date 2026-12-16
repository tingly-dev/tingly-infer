// Package hfcache resolves Hugging Face models into a local directory, using
// the standard hub cache first and downloading missing files into that same
// layout.
//
// It is a dependency-free reimplementation of the observable behavior of the
// official Python huggingface_hub client: the models--org--name/{blobs,
// snapshots/<sha>, refs/<revision>} layout, per-file locks under .locks/,
// Range-resumed .incomplete blobs, LFS SHA-256 verification, token handling,
// and the official request headers. A cache written by huggingface-cli can be
// read by this package and vice versa; no Python is involved at runtime.
//
// # Basic use
//
//	r, err := hfcache.New(hfcache.Options{})
//	if err != nil {
//		return err
//	}
//	snap, err := r.Resolve(ctx, "mlx-community/Qwen2.5-0.5B-Instruct-4bit", "main")
//	if err != nil {
//		return err
//	}
//	// snap.Dir holds config.json, tokenizer files and model*.safetensors.
//
// Resolve also accepts a local directory, in which case it is returned as-is
// after checking for config.json and weights. Download and DownloadFile fetch
// an explicit file list or one file; a file name may contain subdirectories
// ("vae/model.safetensors"), which the snapshot keeps relative to its root.
//
// # Mirrors
//
// The endpoint is Options.Endpoint, else HF_ENDPOINT, else
// https://huggingface.co. It may include a path prefix:
//
//	HF_ENDPOINT=https://hf-mirror.com
//	HF_ENDPOINT=https://mirror.example/huggingface
//
// Metadata, tree pagination, resolve/ URLs and blob redirects all use the
// endpoint. A redirect or pagination link back to huggingface.co is rewritten
// onto the endpoint (and logged through Options.Logger), unless that would
// return to the URL that issued the redirect: a mirror forwarding upstream at
// the same path is followed to huggingface.co instead of looping. CDN hosts
// are left alone so their bytes are fetched directly. Missing LFS metadata is
// recovered from X-Linked-Size/X-Linked-Etag, ETag or Content-Length, servers
// without Range support are restarted from zero, and Retry-After is honored.
//
// # Tokens and offline use
//
// The token comes from Options.Token, Options.TokenPath, HF_TOKEN,
// HF_TOKEN_PATH, then ~/.huggingface/token. It is sent only to the endpoint
// host and is never logged. Options.Offline or HF_HUB_OFFLINE=1 forbids
// downloads and reports the cache roots that were searched.
//
// # Cache roots
//
// Options.CacheDir alone is used when set. Otherwise the roots are searched in
// order: HF_HUB_CACHE, HF_HOME/hub, XDG_CACHE_HOME/huggingface/hub, then
// ~/.cache/huggingface/hub. A cached copy in any root is reused; a new
// download is written into the first.
//
// # Size limits
//
// Options.MaxFileBytes rejects an oversized file before its bytes are written,
// using the tree-published size or the response headers. It bounds the disk a
// hostile or misconfigured mirror can use.
//
// # Parallel downloads
//
// A multi-shard model downloads its files concurrently: Options.Concurrency
// defaults to 4 and is clamped to 16. Concurrency is per file, never within a
// file, so Range resume, the per-file lock, the .incomplete part, digest
// verification and the atomic snapshot rename are unchanged; two processes
// still fetch each shard once, and two paths whose LFS content is identical
// share one blob, one .incomplete part and one digest lock. A failed file
// cancels its siblings and no snapshot is installed; completed blobs and
// resumable parts stay in the cache. Each file is streamed to disk, so memory
// use does not grow with the number or size of files. Progress and Logger
// callbacks are serialized, so a callback may write to a terminal without
// interleaving; a Progress callback still runs on a download worker.
//
// # Errors
//
// ErrOffline, ErrNotFound, ErrDigestMismatch and ErrSizeMismatch can be tested
// with errors.Is. HTTP failures are *HTTPError values (errors.As) carrying the
// URL, host, status, body prefix, elapsed time, endpoint and redacted proxy.
package hfcache
