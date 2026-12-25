package hfcache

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
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// MaxTreeBytes bounds one tree API page, so a hostile or broken server cannot
// make the resolver allocate without limit.
const MaxTreeBytes = 32 << 20

const (
	maxFiles     = 512
	maxFileBytes = int64(64) << 30
)

const (
	// DefaultConcurrency is the number of files Options.Concurrency downloads
	// at once when it is zero or negative.
	DefaultConcurrency = 4
	// MaxConcurrency caps Options.Concurrency. A larger value is clamped, so a
	// caller cannot open an unbounded number of connections to a mirror.
	MaxConcurrency = 16
)

// concurrency normalizes Options.Concurrency: zero or negative means the
// default, and anything above the cap is clamped.
func concurrency(n int) int {
	if n <= 0 {
		return DefaultConcurrency
	}
	if n > MaxConcurrency {
		return MaxConcurrency
	}
	return n
}

// Errors reported by the package. They are wrapped, so test them with
// errors.Is and inspect HTTPError with errors.As.
var (
	// ErrOffline means the model was not cached and downloads are disabled.
	ErrOffline = errors.New("hfcache: offline")
	// ErrNotFound means the repository, revision or a requested file does not
	// exist (including HTTP 404).
	ErrNotFound = errors.New("hfcache: not found")
	// ErrDigestMismatch means the content SHA-256 did not match the LFS oid.
	ErrDigestMismatch = errors.New("hfcache: digest mismatch")
	// ErrSizeMismatch means a file was larger or smaller than advertised.
	ErrSizeMismatch = errors.New("hfcache: size mismatch")
)

// Logger receives low-volume diagnostics such as mirror redirect rewrites and
// retries. It must never be given the access token. Calls are serialized, so
// it does not need its own locking even when files download concurrently.
type Logger interface {
	Printf(format string, args ...any)
}

// Source says where Resolve found the model.
type Source string

const (
	FromDirectory Source = "directory"
	FromCache     Source = "cache"
	FromDownload  Source = "download"
)

// Result is the resolved model directory and how it was obtained.
type Result struct {
	Dir      string // directory holding config.json and weights
	Root     string // hub cache root, empty for a direct directory
	Revision string // resolved snapshot SHA, empty for a direct directory
	Source   Source
	// Bytes is the number of bytes downloaded by this call (0 for a cache or
	// directory hit). Verified counts files whose SHA-256 matched the LFS oid;
	// SizeOnly counts files checked by size alone.
	Bytes    int64
	Verified int
	SizeOnly int
}

// Progress reports one downloaded file. It is called after the file is written
// and verified. Index counts completed files in completion order (1-based), not
// the file's position in the requested list, because files finish concurrently;
// Total is the number of files. TotalBytes is cumulative over completed files.
type Progress struct {
	Index, Total int
	Path         string
	Bytes        int64
	TotalBytes   int64
	SHA256       bool
}

// ByteProgress reports bytes received while one file is being written. Have
// counts bytes on disk for that file, including a resumed prefix, and Total is
// the expected size, or 0 when the repository tree did not publish one. Calls
// are throttled to roughly one per MiB or every 100 ms, plus one final call
// when the response body ends.
type ByteProgress struct {
	Path  string
	Have  int64
	Total int64
}

// Options configures a Resolver.
type Options struct {
	// CacheDir overrides the hub cache. Empty searches DefaultCacheDirs and
	// downloads into the first one. The layout is the official
	// models--org--name/{blobs,snapshots,refs} layout, so huggingface-cli and
	// this package share a cache.
	CacheDir string
	// Endpoint is the Hugging Face base URL, including an optional path prefix
	// for mirrors such as https://mirror.example/hf. Empty uses HF_ENDPOINT,
	// then https://huggingface.co.
	Endpoint string
	// Token is a Hugging Face access token. Empty falls back to TokenPath,
	// HF_TOKEN, HF_TOKEN_PATH and ~/.huggingface/token, in that order. It is
	// sent only to the configured endpoint host and never logged.
	Token string
	// TokenPath reads a token from a file when Token is empty. Empty falls
	// back to HF_TOKEN_PATH and then ~/.huggingface/token.
	TokenPath string
	// Offline forbids downloads. HF_HUB_OFFLINE=1 also sets it.
	Offline bool
	// MaxFileBytes rejects any file larger than this before its bytes are
	// written, including when a mirror advertises the size only in response
	// headers. Zero means no per-file limit; the package-wide MaxFileBytes bound
	// still applies. A cached file is not re-checked.
	MaxFileBytes int64
	// Progress is called for each file after it is written. It may be nil.
	// Calls are serialized even when files download concurrently, so a
	// callback may print or update a terminal without interleaving. Index is
	// the 1-based count of completed files in completion order, and TotalBytes
	// is cumulative over completed files. A callback must not block (it holds
	// up the download workers) or call back into the Resolver.
	Progress func(Progress)
	// OnBytes is called periodically while a response body is copied to disk,
	// so a caller can show byte-level progress for a large single file. Calls
	// are serialized even when files download concurrently. Like Progress, it
	// must not block or call back into the Resolver. May be nil.
	OnBytes func(ByteProgress)
	// Concurrency caps how many files are downloaded at once. Zero or negative
	// uses DefaultConcurrency; values above MaxConcurrency are clamped. A file
	// is never split into ranges, so the gain comes from independent shards
	// and components; a single-file model downloads on one connection.
	Concurrency int
	// Logger receives debug lines (mirror rewrites, retries). It may be nil.
	Logger Logger
	// Revision is the revision used by the package-level Resolve function.
	// Resolver.Resolve takes the revision explicitly.
	Revision string
}

// Resolver resolves and downloads models with a fixed set of options. It is
// safe for concurrent use.
type Resolver struct {
	opt Options
}

// New returns a Resolver. The endpoint and token are resolved lazily when a
// remote request is made, so a malformed endpoint does not prevent resolving a
// local directory or an offline cache hit. The error return is reserved for
// future validation.
func New(opt Options) (*Resolver, error) {
	if opt.CacheDir != "" {
		opt.CacheDir = filepath.Clean(opt.CacheDir)
	}
	return &Resolver{opt: opt}, nil
}

// Resolve returns a model directory for spec: an existing directory, a cached
// repository, or a repository downloaded now.
func Resolve(ctx context.Context, spec string, opt Options) (Result, error) {
	r, err := New(opt)
	if err != nil {
		return Result{}, err
	}
	return r.Resolve(ctx, spec, opt.Revision)
}

// Resolve returns a model directory for spec, which may be a local directory or
// an org/name repository. revision is a branch, tag or commit; empty means
// main. A cached snapshot is preferred; otherwise the model is downloaded into
// the cache.
func (r *Resolver) Resolve(ctx context.Context, spec, revision string) (Result, error) {
	return resolve(ctx, spec, revision, r.opt)
}

// Download fetches the named files from repo at revision into the hub cache and
// returns the snapshot directory. An empty files list means the model files
// Resolve would download. A partial snapshot is usable for the files it holds
// and is not an error; Resolve only accepts a complete model.
func (r *Resolver) Download(ctx context.Context, repo, revision string, files []string) (Result, error) {
	return r.download(ctx, repo, revision, files, false)
}

// DownloadFile fetches one file and returns its path in the snapshot. The file
// may be nested (for example "stories260K/stories260K.bin"), but it must stay
// inside the snapshot directory.
func (r *Resolver) DownloadFile(ctx context.Context, repo, revision, file string) (string, error) {
	if !safeRelName(file) {
		return "", fmt.Errorf("%w: invalid file %q", ErrNotFound, file)
	}
	res, err := r.download(ctx, repo, revision, []string{file}, false)
	if err != nil {
		return "", err
	}
	return filepath.Join(res.Dir, file), nil
}

// DefaultCacheDirs returns the hub cache roots in search order: HF_HUB_CACHE,
// HF_HOME/hub, XDG_CACHE_HOME/huggingface/hub, then ~/.cache/huggingface/hub.
// The first root is also where a new download is written.
func DefaultCacheDirs() []string {
	var out []string
	if v := os.Getenv("HF_HUB_CACHE"); v != "" {
		out = append(out, v)
	}
	if v := os.Getenv("HF_HOME"); v != "" {
		out = append(out, filepath.Join(v, "hub"))
	}
	if v := os.Getenv("XDG_CACHE_HOME"); v != "" {
		out = append(out, filepath.Join(v, "huggingface", "hub"))
	}
	if home, err := os.UserHomeDir(); err == nil {
		out = append(out, filepath.Join(home, ".cache", "huggingface", "hub"))
	}
	return dedupe(out)
}

func dedupe(in []string) []string {
	seen := map[string]bool{}
	out := make([]string, 0, len(in))
	for _, v := range in {
		if v == "" || seen[v] {
			continue
		}
		seen[v] = true
		out = append(out, v)
	}
	return out
}

func resolve(ctx context.Context, spec, revision string, opt Options) (Result, error) {
	if spec == "" {
		return Result{}, errors.New("hfcache: empty model")
	}
	if fi, err := os.Stat(spec); err == nil {
		if !fi.IsDir() {
			return Result{}, fmt.Errorf("hfcache: %s is not a directory", spec)
		}
		if !usable(spec) {
			return Result{}, fmt.Errorf("%w: %s has no config.json and model*.safetensors", ErrNotFound, spec)
		}
		return Result{Dir: spec, Source: FromDirectory}, nil
	} else if looksLikePath(spec) {
		return Result{}, fmt.Errorf("%w: model directory %s does not exist", ErrNotFound, spec)
	}
	if err := validRepo(spec); err != nil {
		return Result{}, err
	}

	roots := cacheDirs(opt)
	if len(roots) == 0 {
		return Result{}, errors.New("hfcache: no model directory and no HF cache root")
	}
	if revision == "" {
		revision = "main"
	}
	if err := validRevision(revision); err != nil {
		return Result{}, err
	}

	for _, root := range roots {
		if dir, sha, ok := findCached(root, spec, revision); ok {
			return Result{Dir: dir, Root: root, Revision: sha, Source: FromCache}, nil
		}
	}

	offline := opt.Offline || offlineEnv()
	if offline {
		return Result{}, fmt.Errorf("%w: %s is not cached under %s and downloads are disabled (offline; HF_HUB_OFFLINE=1)", ErrOffline, spec, strings.Join(roots, ", "))
	}
	return downloadModel(ctx, spec, revision, roots[0], opt)
}

func cacheDirs(opt Options) []string {
	if opt.CacheDir != "" {
		return []string{opt.CacheDir}
	}
	return dedupe(DefaultCacheDirs())
}

func looksLikePath(spec string) bool {
	return filepath.IsAbs(spec) || strings.HasPrefix(spec, ".") || strings.HasPrefix(spec, "~")
}

// validRevision keeps the revision safe to use as a refs/ file name.
func validRevision(rev string) error {
	if rev == "" || len(rev) > 200 || rev == "." || rev == ".." || strings.ContainsAny(rev, `/\`) {
		return fmt.Errorf("hfcache: invalid revision %q", rev)
	}
	for _, r := range rev {
		if r < 0x20 || r == 0x7f {
			return fmt.Errorf("hfcache: invalid revision %q", rev)
		}
	}
	return nil
}

// validRepo accepts exactly org/name with safe characters.
func validRepo(spec string) error {
	parts := strings.Split(spec, "/")
	if len(parts) != 2 || parts[0] == "" || parts[1] == "" {
		return fmt.Errorf("hfcache: %q is neither a model directory nor an org/name repository", spec)
	}
	for _, p := range parts {
		for _, r := range p {
			if !(r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' || r == '.' || r == '_' || r == '-') {
				return fmt.Errorf("hfcache: repository %q has an invalid character %q", spec, r)
			}
		}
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

func repoBase(root, repo string) string {
	return filepath.Join(root, "models--"+strings.ReplaceAll(repo, "/", "--"))
}

// findCached looks for a complete snapshot under one root for the requested
// revision. "main" may resolve through refs/main or any complete snapshot; a
// named branch or commit must resolve to that revision, never to an unrelated
// snapshot that happens to be cached.
func findCached(root, repo, revision string) (dir, sha string, ok bool) {
	return findSnapshot(root, repo, revision, usable)
}

// findSnapshot finds a snapshot for revision whose directory satisfies ok.
func findSnapshot(root, repo, revision string, ok func(string) bool) (dir, sha string, ok2 bool) {
	base := repoBase(root, repo)
	var candidates []string
	if v, err := os.ReadFile(filepath.Join(base, "refs", revision)); err == nil {
		candidates = append(candidates, strings.TrimSpace(string(v)))
	}
	if revision == "main" {
		if entries, err := os.ReadDir(filepath.Join(base, "snapshots")); err == nil {
			names := make([]string, 0, len(entries))
			for _, e := range entries {
				if e.IsDir() {
					names = append(names, e.Name())
				}
			}
			sort.Sort(sort.Reverse(sort.StringSlice(names)))
			candidates = append(candidates, names...)
		}
	} else {
		candidates = append(candidates, revision)
	}
	seen := map[string]bool{}
	for _, sha := range candidates {
		if sha == "" || seen[sha] || !validSHA(sha) {
			continue
		}
		seen[sha] = true
		d := filepath.Join(base, "snapshots", sha)
		if ok(d) {
			return d, sha, true
		}
	}
	return "", "", false
}

func validSHA(s string) bool {
	if len(s) < 7 || len(s) > 64 {
		return false
	}
	for _, r := range s {
		if !(r >= '0' && r <= '9' || r >= 'a' && r <= 'f' || r >= 'A' && r <= 'F') {
			return false
		}
	}
	return true
}

// usable reports whether dir has a config and a complete set of weights.
func usable(dir string) bool {
	if _, err := os.Stat(filepath.Join(dir, "config.json")); err != nil {
		return false
	}
	index := filepath.Join(dir, "model.safetensors.index.json")
	if b, err := readLimited(index, 8<<20); err == nil {
		var idx struct {
			WeightMap map[string]string `json:"weight_map"`
		}
		if json.Unmarshal(b, &idx) != nil || len(idx.WeightMap) == 0 {
			return false
		}
		for _, shard := range idx.WeightMap {
			if !safeName(shard) {
				return false
			}
			if _, err := os.Stat(filepath.Join(dir, shard)); err != nil {
				return false
			}
		}
		return true
	}
	m, _ := filepath.Glob(filepath.Join(dir, "model*.safetensors"))
	return len(m) > 0
}

// readLimited reads at most max bytes, so a hostile file cannot make the
// resolver allocate without bound. It lives here rather than in internal/ so
// the package has no non-standard imports.
func readLimited(path string, max int64) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	b, err := io.ReadAll(io.LimitReader(f, max+1))
	if err != nil {
		return nil, err
	}
	if int64(len(b)) > max {
		return nil, fmt.Errorf("%s is larger than %d bytes", path, max)
	}
	return b, nil
}

func allPresent(dir string, files []string) bool {
	for _, name := range files {
		if _, err := os.Stat(filepath.Join(dir, name)); err != nil {
			return false
		}
	}
	return true
}

// ------------------------------------------------------------------ remote --

type apiFile struct {
	Path string
	Size int64  // -1 when no size was published
	SHA  string // sha256 from the LFS oid; empty when HF does not publish one
}

type treeEntry struct {
	Type string `json:"type"`
	Path string `json:"path"`
	Size int64  `json:"size"`
	LFS  *struct {
		OID  string `json:"oid"`
		Size int64  `json:"size"`
	} `json:"lfs"`
}

type client struct {
	http     *http.Client
	endpoint string
	ep       *url.URL
	user     *url.Userinfo // endpoint basic auth, never printed
	token    string
	proxy    string // redacted or "none"
	proxySet bool
	maxFile  int64
	workers  int // bounded file concurrency
	progress func(Progress)
	onBytes  func(ByteProgress)
	logger   Logger
	logMu    sync.Mutex // serializes Logger.Printf across download workers
	bytesMu  sync.Mutex // serializes OnBytes across download workers
}

// emitBytes delivers one OnBytes update. Callers must not hold a file or
// snapshot lock that another download worker needs to finish a callback.
func (c *client) emitBytes(p ByteProgress) {
	if c.onBytes == nil {
		return
	}
	c.bytesMu.Lock()
	c.onBytes(p)
	c.bytesMu.Unlock()
}

func (c *client) logf(format string, args ...any) {
	if c.logger == nil {
		return
	}
	c.logMu.Lock()
	defer c.logMu.Unlock()
	c.logger.Printf(format, args...)
}

// HTTPError is one failed HTTP exchange with enough context to diagnose a
// proxy, a mirror or an outage: the full URL, host, status, response body
// prefix, elapsed time and the endpoint/proxy in effect. Credentials are never
// included. errors.Is(err, ErrNotFound) is true for HTTP 404.
type HTTPError struct {
	URL      string
	Host     string
	Endpoint string
	Proxy    string
	Status   string // e.g. "502 Bad Gateway"; empty for a transport error
	Code     int
	Body     string
	Elapsed  time.Duration
	Attempts int
	Cause    error
	hint     bool
}

func (e *HTTPError) Unwrap() error { return e.Cause }

func (e *HTTPError) Is(target error) bool {
	return target == ErrNotFound && e.Code == http.StatusNotFound
}

func (e *HTTPError) Error() string {
	var b strings.Builder
	fmt.Fprintf(&b, "hfcache: GET %s (host=%s) failed after %s", e.URL, e.Host, roundDur(e.Elapsed))
	if e.Attempts > 1 {
		fmt.Fprintf(&b, " (%d attempts)", e.Attempts)
	}
	switch {
	case e.Status != "":
		fmt.Fprintf(&b, ": HTTP %s", e.Status)
		if e.Cause != nil {
			fmt.Fprintf(&b, ": %v", e.Cause)
		}
		fmt.Fprintf(&b, ": body=%q", e.Body)
	case e.Cause != nil:
		fmt.Fprintf(&b, ": %v", e.Cause)
	}
	fmt.Fprintf(&b, "\n  endpoint=%s proxy=%s", e.Endpoint, e.Proxy)
	if e.hint {
		b.WriteString("\n  hint: if huggingface.co is unreachable, set HF_ENDPOINT=https://hf-mirror.com " +
			"(optionally with a path prefix); " +
			"if a proxy is configured, check HTTPS_PROXY/HTTP_PROXY; " +
			"or pre-download with `huggingface-cli download <repo>` and rerun")
	}
	return b.String()
}

func roundDur(d time.Duration) time.Duration {
	if d < time.Millisecond {
		return d.Round(time.Microsecond)
	}
	return d.Round(time.Millisecond)
}

// clientInfo is the compatibility string sent to Hugging Face and mirrors.
// There is no official Go client; this mirrors huggingface_hub's headers while
// the rest of the request behavior (token, cache layout, resume, locking)
// follows its documented behavior. It is not a claim that Python is involved.
const clientInfo = "huggingface_hub/0.34.0"

// resolveToken follows the official client: Options.Token, Options.TokenPath,
// HF_TOKEN, HF_TOKEN_PATH, then ~/.huggingface/token. The value is never
// logged.
func resolveToken(opt Options) string {
	if opt.Token != "" {
		return strings.TrimSpace(opt.Token)
	}
	if opt.TokenPath != "" {
		return readTokenFile(opt.TokenPath)
	}
	if v := strings.TrimSpace(os.Getenv("HF_TOKEN")); v != "" {
		return v
	}
	path := os.Getenv("HF_TOKEN_PATH")
	if path == "" {
		if home, err := os.UserHomeDir(); err == nil {
			path = filepath.Join(home, ".huggingface", "token")
		}
	}
	return readTokenFile(path)
}

func readTokenFile(path string) string {
	if path == "" {
		return ""
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(b))
}

// endpointFrom resolves Options.Endpoint, then HF_ENDPOINT, then the canonical
// host. A mirror may live under a path prefix (https://mirror.example/hf), which
// is preserved for every metadata and file URL.
func endpointFrom(opt Options) (*url.URL, error) {
	endpoint := opt.Endpoint
	if endpoint == "" {
		endpoint = os.Getenv("HF_ENDPOINT")
	}
	if endpoint == "" {
		endpoint = "https://huggingface.co"
	}
	endpoint = strings.TrimSpace(endpoint)
	endpoint = strings.TrimSuffix(endpoint, "/")
	u, err := url.Parse(endpoint)
	if err != nil || (u.Scheme != "https" && u.Scheme != "http") || u.Host == "" {
		return nil, fmt.Errorf("hfcache: invalid endpoint %q", redactedEndpoint(endpoint))
	}
	if u.RawQuery != "" || u.Fragment != "" {
		return nil, fmt.Errorf("hfcache: endpoint %q must not have a query or fragment", redactedEndpoint(endpoint))
	}
	u.Path = strings.TrimSuffix(u.Path, "/")
	return u, nil
}

// isCanonicalHF reports the upstream host. Mirror redirects and pagination
// links that point at it are rewritten onto the configured endpoint.
func redactedEndpoint(raw string) string {
	u, err := url.Parse(raw)
	if err == nil {
		if u.User == nil {
			return raw
		}
		u.User = nil
		return u.String()
	}
	if at := strings.LastIndex(raw, "@"); at > 0 {
		return "<redacted>@" + raw[at+1:]
	}
	return raw
}

func isCanonicalHF(host string) bool {
	h := strings.ToLower(host)
	return h == "huggingface.co" || h == "www.huggingface.co"
}

// rewriteURL moves a canonical huggingface.co URL (or a same-host URL missing
// the mirror's path prefix) onto the configured endpoint. CDN hosts are
// deliberately not rewritten: they serve the bytes and must keep their own
// host. It reports whether anything changed.
func rewriteURL(u *url.URL, ep *url.URL) (*url.URL, bool) {
	if u == nil || ep == nil {
		return u, false
	}
	upstream := isCanonicalHF(u.Host) && !strings.EqualFold(u.Host, ep.Host)
	same := strings.EqualFold(u.Host, ep.Host)
	if !upstream && !same {
		return u, false
	}
	epPath := strings.TrimSuffix(ep.Path, "/")
	out := *u
	if upstream {
		out.Scheme, out.Host = ep.Scheme, ep.Host
	}
	if epPath != "" && !pathHasPrefix(out.Path, epPath) {
		out.Path = epPath + "/" + strings.TrimPrefix(out.Path, "/")
	}
	return &out, upstream || out.Path != u.Path
}

func pathHasPrefix(path, prefix string) bool {
	return path == prefix || strings.HasPrefix(path, prefix+"/")
}

// redirectTo decides where a redirect from prev to next should go. Canonical
// Hugging Face URLs are moved onto the configured endpoint unless that would
// return to prev, which means the mirror forwards to upstream: then the
// upstream target is followed as-is. A same-host redirect that only drops the
// mirror's path prefix is rewritten (to prev) so the caller's self-redirect
// check fails fast instead of looping. It reports whether the URL changed.
func redirectTo(next, prev, ep *url.URL) (*url.URL, bool) {
	after, rewritten := rewriteURL(next, ep)
	if !rewritten {
		return next, false
	}
	if prev != nil && after.String() == prev.String() && isCanonicalHF(next.Host) {
		return next, false
	}
	return after, true
}

// proxyFromEnv reports the proxy settings that Go's transport consults, with
// userinfo redacted. Go does not read ALL_PROXY, so neither do we.
func proxyFromEnv() (string, bool) {
	var parts []string
	for _, k := range []string{"HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"} {
		if v := os.Getenv(k); v != "" {
			parts = append(parts, k+"="+redactProxy(v))
		}
	}
	if len(parts) == 0 {
		return "none", false
	}
	return strings.Join(parts, ","), true
}

func redactProxy(raw string) string {
	if !strings.Contains(raw, "://") {
		raw = "http://" + raw
	}
	u, err := url.Parse(raw)
	if err != nil || u.Host == "" {
		return "<unparseable proxy>"
	}
	u.User = nil
	return u.String()
}

// newClient builds the HTTP client. There is no cookie jar, so mirrors never
// see or set cookies; Accept-Encoding: identity is added to blob requests so
// Content-Length and Range stay meaningful.
func newClient(opt Options) (*client, error) {
	ep, err := endpointFrom(opt)
	if err != nil {
		return nil, err
	}
	user := ep.User
	ep.User = nil
	c := &client{
		endpoint: strings.TrimSuffix(ep.String(), "/"), ep: ep, user: user,
		token: resolveToken(opt), progress: opt.Progress, onBytes: opt.OnBytes,
		logger: opt.Logger, maxFile: opt.MaxFileBytes, workers: concurrency(opt.Concurrency),
	}
	c.proxy, c.proxySet = proxyFromEnv()
	// No overall timeout: shards can be many gigabytes. Response header and
	// TLS timeouts still bound the metadata calls and a stalled connection
	// before the body starts.
	hc := &http.Client{Transport: &http.Transport{
		Proxy:                 http.ProxyFromEnvironment,
		ResponseHeaderTimeout: 60 * time.Second,
		TLSHandshakeTimeout:   15 * time.Second,
		IdleConnTimeout:       90 * time.Second,
		// Shards download concurrently; keep that many connections warm rather
		// than the transport default of two.
		MaxIdleConns:        concurrency(opt.Concurrency) * 2,
		MaxIdleConnsPerHost: concurrency(opt.Concurrency),
	}}
	hc.CheckRedirect = func(req *http.Request, via []*http.Request) error {
		if len(via) >= 10 {
			return fmt.Errorf("%w: stopped after 10 redirects", errRedirectLoop)
		}
		before := req.URL
		// Some mirrors redirect to huggingface.co with the same path. Rewriting
		// that back onto the mirror would send us to the URL that just
		// redirected us, so follow the upstream target instead. A genuine
		// redirect to the current URL is still rejected below.
		var prev *url.URL
		if len(via) > 0 {
			prev = via[len(via)-1].URL
		}
		if after, rewritten := redirectTo(req.URL, prev, c.ep); rewritten {
			c.logf("hfcache: redirect %s -> %s (mirror rewrite)", before, after)
			req.URL = after
		}
		// Go drops Authorization on a host change; a rewritten mirror request
		// is still going to the configured endpoint, so restore it.
		c.authorize(req)
		if prev != nil && req.URL.String() == prev.String() {
			return fmt.Errorf("%w: %s redirects to itself", errRedirectLoop, req.URL)
		}
		return nil
	}
	c.http = hc
	return c, nil
}

func downloadModel(ctx context.Context, repo, revision, root string, opt Options) (Result, error) {
	return download(ctx, repo, revision, root, opt, nil, true)
}

func (r *Resolver) download(ctx context.Context, repo, revision string, files []string, requireModel bool) (Result, error) {
	if err := validRepo(repo); err != nil {
		return Result{}, err
	}
	if revision == "" {
		revision = "main"
	}
	if err := validRevision(revision); err != nil {
		return Result{}, err
	}
	for _, f := range files {
		if !safeRelName(f) {
			return Result{}, fmt.Errorf("%w: invalid file %q", ErrNotFound, f)
		}
	}
	roots := cacheDirs(r.opt)
	if len(roots) == 0 {
		return Result{}, errors.New("hfcache: no HF cache root")
	}
	// Download is cache-first too: an already cached file or model needs no
	// network, and works offline.
	complete := func(dir string) bool {
		if len(files) == 0 {
			return usable(dir)
		}
		return allPresent(dir, files)
	}
	for _, root := range roots {
		if dir, sha, ok := findSnapshot(root, repo, revision, complete); ok {
			return Result{Dir: dir, Root: root, Revision: sha, Source: FromCache}, nil
		}
	}
	if r.opt.Offline || offlineEnv() {
		return Result{}, fmt.Errorf("%w: downloads are disabled (offline; HF_HUB_OFFLINE=1)", ErrOffline)
	}
	return download(ctx, repo, revision, roots[0], r.opt, files, requireModel)
}

func download(ctx context.Context, repo, revision, root string, opt Options, filter []string, requireModel bool) (Result, error) {
	c, err := newClient(opt)
	if err != nil {
		return Result{}, err
	}
	sha, err := c.revision(ctx, repo, revision)
	if err != nil {
		return Result{}, err
	}
	extra := map[string]bool{}
	for _, f := range filter {
		if !safeRelName(f) {
			return Result{}, fmt.Errorf("%w: invalid file %q", ErrNotFound, f)
		}
		extra[f] = true
	}
	all, err := c.tree(ctx, repo, sha, func(p string) bool {
		return wanted(p) || extra[p]
	})
	if err != nil {
		return Result{}, err
	}
	files, err := selectFiles(all, filter)
	if err != nil {
		return Result{}, err
	}
	if opt.MaxFileBytes > 0 {
		for _, f := range files {
			if f.Size > opt.MaxFileBytes {
				return Result{}, fmt.Errorf("%w: %s is %d bytes, limit %d", ErrSizeMismatch, f.Path, f.Size, opt.MaxFileBytes)
			}
		}
	}
	if requireModel && !modelComplete(all) {
		return Result{}, fmt.Errorf("%w: %s tree has no config.json or model*.safetensors weights", ErrNotFound, repo)
	}
	// An empty file list (Download with no filter on a repository that has no
	// model files) must not be mistaken for "everything is present": allPresent
	// is vacuously true for an empty list and would return a snapshot directory
	// that does not exist.
	if !requireModel && len(files) == 0 {
		return Result{}, fmt.Errorf("%w: %s tree has no files to download", ErrNotFound, repo)
	}

	baseDir := repoBase(root, repo)
	blobsDir := filepath.Join(baseDir, "blobs")
	lockDir := filepath.Join(root, ".locks", "models--"+strings.ReplaceAll(repo, "/", "--"))
	if err := os.MkdirAll(blobsDir, 0o755); err != nil {
		return Result{}, err
	}
	if err := os.MkdirAll(lockDir, 0o755); err != nil {
		return Result{}, err
	}
	dir := filepath.Join(baseDir, "snapshots", sha)
	if err := os.MkdirAll(filepath.Dir(dir), 0o755); err != nil {
		return Result{}, err
	}
	cleanupStaleTemps(dir)
	if requireModel && usable(dir) {
		return Result{Dir: dir, Root: root, Revision: sha, Source: FromCache}, nil
	}
	if !requireModel && allPresent(dir, fileNames(files)) {
		return Result{Dir: dir, Root: root, Revision: sha, Source: FromCache}, nil
	}
	var result Result
	result.Dir, result.Root, result.Revision, result.Source = dir, root, sha, FromDownload
	links, downloaded, verified, sizeOnly, err := c.fetchAll(ctx, repo, sha, files, blobsDir, lockDir)
	if err != nil {
		return Result{}, err
	}
	result.Bytes, result.Verified, result.SizeOnly = downloaded, verified, sizeOnly
	if !requireModel {
		// A file-list download is allowed to leave a partial snapshot; add
		// links in place without deleting files another resolver fetched.
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return Result{}, err
		}
		for _, l := range links {
			if err := linkOnce(dir, l.name, filepath.Join(blobsDir, l.blob)); err != nil {
				return Result{}, err
			}
		}
		if err := writeRef(root, repo, revision, sha); err != nil {
			return Result{}, err
		}
		return result, nil
	}

	tmp, err := os.MkdirTemp(filepath.Dir(dir), filepath.Base(dir)+".tmp-")
	if err != nil {
		return Result{}, err
	}
	defer os.RemoveAll(tmp)
	for _, l := range links {
		if err := linkBlob(tmp, l.name, filepath.Join(blobsDir, l.blob)); err != nil {
			return Result{}, err
		}
	}
	if !usable(tmp) {
		return Result{}, fmt.Errorf("hfcache: downloaded %s but the snapshot is incomplete", repo)
	}
	// Another resolver may have installed the same snapshot while this one was
	// downloading; identical content, so keep it.
	if usable(dir) {
		return result, nil
	}
	if err := os.RemoveAll(dir); err != nil {
		return Result{}, err
	}
	if err := os.Rename(tmp, dir); err != nil {
		if usable(dir) {
			return result, nil
		}
		return Result{}, err
	}
	if err := writeRef(root, repo, revision, sha); err != nil {
		return Result{}, err
	}
	return result, nil
}

func modelComplete(files []apiFile) bool {
	hasConfig, hasWeights := false, false
	for _, f := range files {
		hasConfig = hasConfig || f.Path == "config.json"
		hasWeights = hasWeights || strings.HasPrefix(f.Path, "model") && strings.HasSuffix(f.Path, ".safetensors")
	}
	return hasConfig && hasWeights
}

func fileNames(files []apiFile) []string {
	names := make([]string, 0, len(files))
	for _, f := range files {
		names = append(names, f.Path)
	}
	return names
}

func selectFiles(files []apiFile, filter []string) ([]apiFile, error) {
	if len(filter) == 0 {
		return files, nil
	}
	want := map[string]bool{}
	for _, name := range filter {
		want[name] = true
	}
	var out []apiFile
	for _, f := range files {
		if want[f.Path] {
			out = append(out, f)
			delete(want, f.Path)
		}
	}
	if len(want) > 0 {
		names := make([]string, 0, len(want))
		for name := range want {
			names = append(names, name)
		}
		sort.Strings(names)
		return nil, fmt.Errorf("%w: %s not in repository tree", ErrNotFound, strings.Join(names, ", "))
	}
	return out, nil
}

// cleanupStaleTemps removes temporary snapshots left behind by a killed
// process. Staleness is based on the newest modification inside the directory,
// because writing one large shard does not touch the directory mtime; a live
// download is never removed. The final snapshot is installed by renaming a
// complete temporary directory, never by writing into it.
func cleanupStaleTemps(dir string) {
	parent := filepath.Dir(dir)
	prefix := filepath.Base(dir) + ".tmp-"
	entries, err := os.ReadDir(parent)
	if err != nil {
		return
	}
	for _, e := range entries {
		if !e.IsDir() || !strings.HasPrefix(e.Name(), prefix) {
			continue
		}
		path := filepath.Join(parent, e.Name())
		if tempStale(path) {
			os.RemoveAll(path)
		}
	}
}

func tempStale(path string) bool {
	newest := time.Time{}
	filepath.Walk(path, func(_ string, info os.FileInfo, err error) error {
		if err == nil && info != nil && info.ModTime().After(newest) {
			newest = info.ModTime()
		}
		return nil
	})
	return !newest.IsZero() && time.Since(newest) > time.Hour
}

const maxAttempts = 3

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

func retryableStatus(code int) bool {
	return code == http.StatusRequestTimeout || code == http.StatusTooManyRequests || code >= 500
}

func hostOf(raw string) string {
	u, err := url.Parse(raw)
	if err != nil {
		return ""
	}
	return u.Host
}

// errorFor builds an HTTPError with the endpoint, proxy and elapsed context.
func (c *client) errorFor(u string, start time.Time, attempt, code int, status string, body []byte, cause error) *HTTPError {
	e := &HTTPError{
		URL: u, Host: hostOf(u), Endpoint: c.endpoint, Proxy: c.proxy,
		Status: status, Code: code, Body: snippet(body), Elapsed: time.Since(start),
		Attempts: attempt, Cause: cause,
	}
	e.hint = cause != nil || c.proxySet || code == http.StatusTooManyRequests || code >= 500
	return e
}

// errRedirectLoop is returned by CheckRedirect. It is never retried: another
// attempt would follow the same loop.
var errRedirectLoop = errors.New("redirect loop")

// do performs one GET with retries for transport errors and 429/5xx. It
// returns a response whose body the caller must close. Non-retryable statuses
// and exhausted retries produce an HTTPError carrying the full exchange.
func (c *client) do(ctx context.Context, u string) (*http.Response, error) {
	return c.doReq(ctx, u, nil)
}

// doReq is do with a hook to add request headers (Range, for example).
func (c *client) doReq(ctx context.Context, u string, prep func(*http.Request)) (*http.Response, error) {
	start := time.Now()
	var last *HTTPError
	for attempt := 1; attempt <= maxAttempts; attempt++ {
		req, err := c.request(ctx, u)
		if err != nil {
			return nil, err
		}
		if prep != nil {
			prep(req)
		}
		resp, err := c.http.Do(req)
		if err != nil {
			if ctx.Err() != nil {
				return nil, fmt.Errorf("hfcache: GET %s: %w", u, ctx.Err())
			}
			last = c.errorFor(u, start, attempt, 0, "", nil, err)
			if errors.Is(err, errRedirectLoop) {
				return nil, last
			}
		} else if resp.StatusCode == http.StatusOK || resp.StatusCode == http.StatusPartialContent {
			return resp, nil
		} else {
			body, _ := io.ReadAll(io.LimitReader(resp.Body, 201))
			resp.Body.Close()
			last = c.errorFor(u, start, attempt, resp.StatusCode, resp.Status, body, nil)
			if !retryableStatus(resp.StatusCode) {
				return nil, last
			}
			if attempt == maxAttempts {
				break
			}
			delay := backoff(attempt)
			if d, ok := retryAfter(resp); ok {
				delay = d
			}
			c.logf("hfcache: %s: HTTP %s; retrying in %s", u, resp.Status, delay)
			if err := sleepCtx(ctx, delay); err != nil {
				return nil, fmt.Errorf("hfcache: GET %s: %w", u, err)
			}
			continue
		}
		if attempt == maxAttempts {
			break
		}
		c.logf("hfcache: %s: %v; retrying", u, err)
		if err := sleepCtx(ctx, backoff(attempt)); err != nil {
			return nil, fmt.Errorf("hfcache: GET %s: %w", u, err)
		}
	}
	return nil, last
}

// retryAfter reads Retry-After (seconds or HTTP date), capped at a minute.
func retryAfter(resp *http.Response) (time.Duration, bool) {
	v := strings.TrimSpace(resp.Header.Get("Retry-After"))
	if v == "" {
		return 0, false
	}
	if secs, err := strconv.Atoi(v); err == nil && secs >= 0 {
		d := time.Duration(secs) * time.Second
		if d > time.Minute {
			d = time.Minute
		}
		return d, true
	}
	if t, err := http.ParseTime(v); err == nil {
		d := time.Until(t)
		if d < 0 {
			d = 0
		}
		if d > time.Minute {
			d = time.Minute
		}
		return d, true
	}
	return 0, false
}

func (c *client) revision(ctx context.Context, repo, revision string) (string, error) {
	var out struct {
		SHA string `json:"sha"`
	}
	u := c.endpoint + "/api/models/" + escapeRepo(repo) + "/revision/" + url.PathEscape(revision)
	if err := c.getJSON(ctx, u, &out); err != nil {
		return "", err
	}
	if !validSHA(out.SHA) {
		return "", fmt.Errorf("hfcache: %s revision %s returned sha %q", repo, revision, out.SHA)
	}
	return out.SHA, nil
}

func (c *client) tree(ctx context.Context, repo, sha string, accept func(string) bool) ([]apiFile, error) {
	next := c.endpoint + "/api/models/" + escapeRepo(repo) + "/tree/" + url.PathEscape(sha) + "?recursive=true"
	var out []apiFile
	seen := 0
	// A broken or hostile server can return a next link that points at a page
	// already fetched (including itself with an empty page, which would not
	// advance the entry counter), so track visited pages instead of trusting
	// pagination to terminate.
	visited := map[string]bool{}
	for next != "" {
		if visited[next] {
			return nil, fmt.Errorf("hfcache: GET %s: pagination repeats a page", next)
		}
		visited[next] = true
		body, header, err := c.fetchBody(ctx, next, MaxTreeBytes)
		if err != nil {
			return nil, err
		}
		if len(body) > MaxTreeBytes {
			return nil, fmt.Errorf("hfcache: GET %s: tree response exceeds %d bytes", next, MaxTreeBytes)
		}
		var page []treeEntry
		if err := json.Unmarshal(body, &page); err != nil {
			return nil, fmt.Errorf("hfcache: GET %s: tree decode: %w", next, err)
		}
		seen += len(page)
		if seen > 10_000 {
			return nil, fmt.Errorf("hfcache: %s has more than 10000 tree entries", repo)
		}
		for _, e := range page {
			if e.Type != "file" || !accept(e.Path) {
				continue
			}
			f := apiFile{Path: e.Path, Size: e.Size}
			if e.LFS != nil {
				if e.LFS.Size > 0 {
					f.Size = e.LFS.Size
				}
				if isSHA256(e.LFS.OID) {
					f.SHA = strings.ToLower(e.LFS.OID)
				}
			}
			if f.Size < 0 || f.Size > maxFileBytes {
				return nil, fmt.Errorf("hfcache: %s has size %d", e.Path, f.Size)
			}
			out = append(out, f)
			if len(out) > maxFiles {
				return nil, fmt.Errorf("hfcache: %s needs more than %d files", repo, maxFiles)
			}
		}
		next = nextLink(header.Get("Link"), next, c.ep)
	}
	return out, nil
}

// snapshotLink is one snapshot entry after its blob is installed.
type snapshotLink struct {
	name, blob string
}

// fetchAll downloads files with bounded concurrency and reports the links in
// their original order. Concurrency adds overlap between independent files
// only: every file keeps its own lock, .incomplete part, Range resume and
// digest check, so two processes still never fetch the same shard twice.
//
// The first failure cancels the remaining workers. The snapshot is installed by
// the caller only after every file succeeded, so a failed run leaves validated
// blobs and resumable parts behind but no snapshot directory.
func (c *client) fetchAll(ctx context.Context, repo, sha string, files []apiFile, blobsDir, lockDir string) (links []snapshotLink, total int64, verified, sizeOnly int, err error) {
	links = make([]snapshotLink, len(files))
	if len(files) == 0 {
		return links, 0, 0, 0, nil
	}
	workers := c.workers
	if workers > len(files) {
		workers = len(files)
	}
	cctx, cancel := context.WithCancel(ctx)
	defer cancel()

	var (
		next     atomic.Int64
		wg       sync.WaitGroup
		mu       sync.Mutex // protects the counters, links and Progress calls
		done     int
		firstErr error
	)
	fail := func(e error) {
		mu.Lock()
		if firstErr == nil {
			firstErr = e
			cancel()
		}
		mu.Unlock()
	}
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				i := int(next.Add(1)) - 1
				if i >= len(files) {
					return
				}
				if cerr := cctx.Err(); cerr != nil {
					fail(fmt.Errorf("hfcache: download canceled before %s: %w", files[i].Path, cerr))
					return
				}
				f := files[i]
				blob, downloaded, shaOK, ferr := c.fetchFile(cctx, repo, sha, f, blobsDir, lockDir)
				if ferr != nil {
					fail(ferr)
					return
				}
				mu.Lock()
				links[i] = snapshotLink{name: f.Path, blob: blob}
				done++
				total += downloaded
				if downloaded > 0 {
					sizeOnly++
					if shaOK {
						verified++
						sizeOnly--
					}
				}
				// Progress is emitted under the same lock, so callbacks never
				// interleave and TotalBytes is a coherent running total. Index
				// counts completions, not the original file positions.
				if c.progress != nil {
					c.progress(Progress{Index: done, Total: len(files), Path: f.Path, Bytes: downloaded, TotalBytes: total, SHA256: shaOK})
				}
				mu.Unlock()
			}
		}()
	}
	wg.Wait()
	if firstErr != nil {
		return nil, 0, 0, 0, firstErr
	}
	return links, total, verified, sizeOnly, nil
}

// fetchFile installs one file as a blob under the official hub layout and
// returns the blob name. A per-file lock serializes concurrent resolvers; a
// download resumes a partial .incomplete blob with a Range request and verifies
// the LFS SHA-256 when Hugging Face published one.
func (c *client) fetchFile(ctx context.Context, repo, sha string, f apiFile, blobsDir, lockDir string) (blob string, downloaded int64, shaOK bool, err error) {
	lockName := componentName(sha + "--" + escapePathName(f.Path))
	lockPath := filepath.Join(lockDir, lockName+".lock")
	lock, err := acquireLock(ctx, lockPath, c)
	if err != nil {
		return "", 0, false, err
	}
	defer lock.Release()
	// LFS blobs are content-addressed: two distinct paths with identical bytes
	// share one blob and one .incomplete part. Serialize them on the digest so
	// concurrent workers (or another process) never truncate, append to or
	// remove each other's part. The path lock stays first, so lock order is
	// consistent and cannot deadlock.
	if f.SHA != "" {
		alias, err := acquireLock(ctx, filepath.Join(lockDir, componentName("lfs-"+f.SHA)+".lock"), c)
		if err != nil {
			return "", 0, false, err
		}
		defer alias.Release()
	}

	blob = f.SHA
	if blob != "" && f.Size > 0 && fileSize(filepath.Join(blobsDir, blob)) == f.Size {
		return blob, 0, false, nil
	}
	incomplete := filepath.Join(blobsDir, incompleteName(f, blob, sha))
	u := c.endpoint + "/" + escapeRepo(repo) + "/resolve/" + url.PathEscape(sha) + "/" + escapeFilePath(f.Path)

	for attempt := 1; attempt <= maxAttempts; attempt++ {
		have := fileSize(incomplete)
		if have < 0 {
			have = 0
		}
		if f.Size > 0 && have > f.Size {
			os.Remove(incomplete)
			have = 0
		}
		// A zero-byte file must be fetched (or installed) rather than
		// "finalizing" a partial file that does not exist.
		if f.Size > 0 && have == f.Size {
			name, ok, ferr := finalizeBlob(incomplete, f)
			if ferr != nil {
				os.Remove(incomplete)
				return "", 0, false, fmt.Errorf("hfcache: GET %s: %w", u, ferr)
			}
			if rerr := renameOver(incomplete, filepath.Join(blobsDir, name)); rerr != nil {
				return "", 0, false, rerr
			}
			return name, 0, ok, nil
		}
		resp, err := c.doReq(ctx, u, func(req *http.Request) {
			req.Header.Set("Accept-Encoding", "identity")
			if have > 0 {
				req.Header.Set("Range", fmt.Sprintf("bytes=%d-", have))
			}
		})
		if err != nil {
			return "", 0, false, err
		}
		etag := cleanETag(resp.Header.Get("ETag"))
		if etag == "" {
			etag = cleanETag(resp.Header.Get("X-Linked-Etag"))
		}
		// Mirrors sometimes omit LFS metadata in the tree. Recover the size
		// from X-Linked-Size/Content-Length and the digest from X-Linked-Etag;
		// replace the tree's missing size with "unknown" so a 200 response can
		// still be accepted.
		if f.SHA == "" {
			if v := cleanETag(resp.Header.Get("X-Linked-Etag")); isSHA256(v) {
				f.SHA = strings.ToLower(v)
			}
		}
		if f.Size <= 0 {
			if n, ok := totalSize(resp, have); ok {
				f.Size = n
			} else if f.Size == 0 {
				f.Size = -1
			}
		}
		if c.maxFile > 0 && f.Size > c.maxFile {
			resp.Body.Close()
			os.Remove(incomplete)
			return "", 0, false, fmt.Errorf("%w: GET %s: %d bytes exceeds limit %d", ErrSizeMismatch, u, f.Size, c.maxFile)
		}
		if f.SHA == "" && validBlobName(etag) && f.Size > 0 && fileSize(filepath.Join(blobsDir, etag)) == f.Size {
			// Another resolver installed this non-LFS file while we waited.
			resp.Body.Close()
			return etag, 0, false, nil
		}
		start := time.Now()
		name, ok, n, retry, werr := c.writeBlob(resp, u, f, incomplete, have, etag, start)
		if werr == nil {
			if rerr := renameOver(incomplete, filepath.Join(blobsDir, name)); rerr != nil {
				return "", 0, false, rerr
			}
			return name, n, ok, nil
		}
		if ctx.Err() != nil {
			return "", 0, false, fmt.Errorf("hfcache: GET %s: %w", u, ctx.Err())
		}
		if !retry || attempt == maxAttempts {
			return "", 0, false, werr
		}
		if serr := sleepCtx(ctx, backoff(attempt)); serr != nil {
			return "", 0, false, fmt.Errorf("hfcache: GET %s: %w", u, serr)
		}
	}
	return "", 0, false, fmt.Errorf("hfcache: GET %s: download failed", u)
}

// totalSize recovers the full size of a response when the tree did not publish
// it: X-Linked-Size, a 200 Content-Length, or the total in a 206 Content-Range.
func totalSize(resp *http.Response, have int64) (int64, bool) {
	if v := strings.TrimSpace(resp.Header.Get("X-Linked-Size")); v != "" {
		if n, err := strconv.ParseInt(v, 10, 64); err == nil && n >= 0 {
			return n, true
		}
	}
	if resp.StatusCode == http.StatusOK && resp.ContentLength >= 0 {
		return resp.ContentLength, true
	}
	if resp.StatusCode == http.StatusPartialContent {
		v := strings.TrimSpace(resp.Header.Get("Content-Range"))
		if _, total, ok := strings.Cut(v, "/"); ok {
			if n, err := strconv.ParseInt(strings.TrimSpace(total), 10, 64); err == nil && n >= 0 {
				return n, true
			}
		}
	}
	return have, false
}

// byteCounter wraps a response body and reports received bytes to OnBytes,
// throttled to about one call per MiB or 100 ms plus one final call when the
// body ends.
type byteCounter struct {
	body   io.Reader
	client *client
	path   string
	prefix int64 // resumed bytes already on disk
	total  int64
	read   int64
	sent   int64
	last   time.Time
}

func (b *byteCounter) Read(p []byte) (int, error) {
	n, err := b.body.Read(p)
	if n > 0 {
		b.read += int64(n)
		now := time.Now()
		if b.read-b.sent >= 1<<20 || now.Sub(b.last) >= 100*time.Millisecond {
			b.sent = b.read
			b.last = now
			b.client.emitBytes(ByteProgress{Path: b.path, Have: b.prefix + b.read, Total: b.total})
		}
	}
	return n, err
}

func (b *byteCounter) finish() {
	if b.sent == b.read && (b.read > 0 || b.prefix > 0) {
		return
	}
	b.sent = b.read
	b.client.emitBytes(ByteProgress{Path: b.path, Have: b.prefix + b.read, Total: b.total})
}

// writeTracker remembers a local write failure so it is not mistaken for a
// retryable network error.
type writeTracker struct {
	w   io.Writer
	err error
}

func (t *writeTracker) Write(p []byte) (int, error) {
	n, err := t.w.Write(p)
	if err != nil && t.err == nil {
		t.err = err
	}
	return n, err
}

// writeBlob copies a 200 response (or a 206 continuation) into incomplete and
// verifies size and, for LFS files, SHA-256. retry is true when the body was
// truncated or interrupted, so the caller can resume.
func (c *client) writeBlob(resp *http.Response, u string, f apiFile, incomplete string, have int64, etag string, start time.Time) (blob string, shaOK bool, n int64, retry bool, err error) {
	restart := resp.StatusCode == http.StatusOK && have > 0
	if resp.StatusCode == http.StatusPartialContent {
		if s := contentRangeStart(resp.Header.Get("Content-Range")); s >= 0 && s != have {
			resp.Body.Close()
			os.Remove(incomplete)
			return "", false, 0, true, fmt.Errorf("hfcache: GET %s: server resumed at %d, wanted %d", u, s, have)
		}
	}
	if restart {
		have = 0
	}
	if c.maxFile > 0 && have > c.maxFile {
		resp.Body.Close()
		os.Remove(incomplete)
		return "", false, 0, false, fmt.Errorf("%w: GET %s: partial file already exceeds limit %d", ErrSizeMismatch, u, c.maxFile)
	}
	flags := os.O_CREATE | os.O_WRONLY
	if have == 0 {
		flags |= os.O_TRUNC
	} else {
		flags |= os.O_APPEND
	}
	out, err := os.OpenFile(incomplete, flags, 0o644)
	if err != nil {
		resp.Body.Close()
		return "", false, 0, false, err
	}

	h := sha256.New()
	if have > 0 {
		prev, err := os.Open(incomplete)
		if err != nil {
			resp.Body.Close()
			out.Close()
			return "", false, 0, false, err
		}
		_, err = io.Copy(h, prev)
		prev.Close()
		if err != nil {
			resp.Body.Close()
			out.Close()
			return "", false, 0, false, err
		}
	}
	wt := &writeTracker{w: out}
	var bc *byteCounter
	var body io.Reader = resp.Body
	if c.onBytes != nil {
		total := f.Size
		if total < 0 {
			total = 0
		}
		bc = &byteCounter{body: resp.Body, client: c, path: f.Path, prefix: have, total: total}
		body = bc
	}
	if c.maxFile > 0 {
		// Bound the write even when the server did not advertise a size, so a
		// mirror cannot fill the disk past MaxFileBytes.
		body = io.LimitReader(body, c.maxFile-have+1)
	}
	n, copyErr := io.Copy(io.MultiWriter(wt, h), body)
	if bc != nil {
		bc.finish()
	}
	resp.Body.Close()
	closeErr := out.Close()
	if copyErr != nil {
		if wt.err != nil {
			return "", false, n, false, fmt.Errorf("hfcache: %s: write: %w", incomplete, wt.err)
		}
		return "", false, n, true, c.errorFor(u, start, 1, 0, "", nil, copyErr)
	}
	if closeErr != nil {
		return "", false, n, false, fmt.Errorf("hfcache: %s: write: %w", incomplete, closeErr)
	}
	total := have + n
	if c.maxFile > 0 && total > c.maxFile {
		os.Remove(incomplete)
		return "", false, n, false, fmt.Errorf("%w: GET %s: more than %d bytes", ErrSizeMismatch, u, c.maxFile)
	}
	if f.Size >= 0 && total != f.Size {
		if total > f.Size {
			os.Remove(incomplete)
		}
		return "", false, n, true, fmt.Errorf("%w: GET %s: got %d of %d bytes", ErrSizeMismatch, u, total, f.Size)
	}
	sum := hex.EncodeToString(h.Sum(nil))
	if f.SHA != "" {
		if sum != f.SHA {
			os.Remove(incomplete)
			return "", false, n, false, fmt.Errorf("%w: GET %s: sha256 %s, Hugging Face says %s", ErrDigestMismatch, u, sum, f.SHA)
		}
		shaOK = true
	}
	switch {
	case f.SHA != "":
		blob = f.SHA
	case validBlobName(etag):
		blob = etag
	default:
		blob = sum
	}
	return blob, shaOK, n, false, nil
}

// incompleteName names the partial file. LFS blobs are content-addressed, so
// the oid names them; a non-LFS file includes the revision SHA so a partial
// file from another revision can never be spliced into this one.
func incompleteName(f apiFile, blob, sha string) string {
	if blob != "" {
		return blob + ".incomplete"
	}
	return componentName(escapePathName(f.Path)+"."+sha) + ".incomplete"
}

// escapePathName maps a repository path to a file name injectively: "-" maps
// to "-0" and "/" maps to "-1", so distinct paths (including a--b and a/-/b)
// cannot share a lock or an .incomplete file.
func escapePathName(p string) string {
	var b strings.Builder
	for _, r := range p {
		switch r {
		case '-':
			b.WriteString("-0")
		case '/':
			b.WriteString("-1")
		default:
			b.WriteRune(r)
		}
	}
	return b.String()
}

// componentName keeps a cache-side file name within the filesystem's per-name
// limit. A long nested path flattened into one component is hashed; short names
// stay readable and stable.
func componentName(name string) string {
	if len(name) <= 200 {
		return name
	}
	sum := sha256.Sum256([]byte(name))
	return hex.EncodeToString(sum[:])
}

// finalizeBlob verifies and names an already-complete .incomplete file (a
// crash after the last byte but before the rename).
func finalizeBlob(path string, f apiFile) (string, bool, error) {
	in, err := os.Open(path)
	if err != nil {
		return "", false, err
	}
	defer in.Close()
	h := sha256.New()
	if _, err := io.Copy(h, in); err != nil {
		return "", false, err
	}
	sum := hex.EncodeToString(h.Sum(nil))
	if f.SHA != "" {
		if sum != f.SHA {
			return "", false, fmt.Errorf("%w: sha256 %s, Hugging Face says %s", ErrDigestMismatch, sum, f.SHA)
		}
		return f.SHA, true, nil
	}
	return sum, false, nil
}

func contentRangeStart(v string) int64 {
	// "bytes 100-199/200"
	v = strings.TrimSpace(v)
	if !strings.HasPrefix(v, "bytes ") {
		return -1
	}
	v = strings.TrimPrefix(v, "bytes ")
	start, _, ok := strings.Cut(v, "-")
	if !ok {
		return -1
	}
	n, err := strconv.ParseInt(strings.TrimSpace(start), 10, 64)
	if err != nil || n < 0 {
		return -1
	}
	return n
}

func cleanETag(v string) string {
	v = strings.TrimSpace(v)
	v = strings.TrimPrefix(v, "W/")
	return strings.Trim(v, `"`)
}

func validBlobName(s string) bool {
	if s == "" || len(s) > 128 || s == "." || s == ".." {
		return false
	}
	for _, r := range s {
		if !(r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' || r == '.' || r == '_' || r == '-') {
			return false
		}
	}
	return true
}

func fileSize(path string) int64 {
	fi, err := os.Stat(path)
	if err != nil {
		return -1
	}
	return fi.Size()
}

// renameOver replaces dst. On Windows a rename over an existing file fails, so
// remove it first; the blob content is identical, and a failed retry reports
// the error rather than leaving a half-written snapshot.
func renameOver(src, dst string) error {
	if err := os.Rename(src, dst); err == nil {
		return nil
	}
	if _, err := os.Lstat(dst); err == nil {
		if rmErr := os.Remove(dst); rmErr != nil && !os.IsNotExist(rmErr) {
			return rmErr
		}
	}
	return os.Rename(src, dst)
}

// lockHeartbeat touches the lock well inside the stale threshold so a live,
// long download is never mistaken for an abandoned lock.
const (
	lockHeartbeat = time.Minute
	lockStale     = 10 * time.Minute
)

type fileLock struct {
	path string
	stop chan struct{}
	done chan struct{}
}

func (l *fileLock) heartbeat() {
	defer close(l.done)
	t := time.NewTicker(lockHeartbeat)
	defer t.Stop()
	for {
		select {
		case <-l.stop:
			return
		case now := <-t.C:
			os.Chtimes(l.path, now, now)
		}
	}
}

func (l *fileLock) Release() {
	close(l.stop)
	<-l.done
	os.Remove(l.path)
}

// acquireLock takes an exclusive per-file lock so two processes do not fetch
// the same shard. A lock whose mtime has not moved for ten minutes is
// abandoned (its owner stops heartbeating) and is reclaimed.
func acquireLock(ctx context.Context, path string, c *client) (*fileLock, error) {
	deadline := time.Now().Add(2 * time.Hour)
	for {
		f, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o644)
		if err == nil {
			fmt.Fprintf(f, "%d %s\n", os.Getpid(), time.Now().UTC().Format(time.RFC3339))
			f.Close()
			l := &fileLock{path: path, stop: make(chan struct{}), done: make(chan struct{})}
			go l.heartbeat()
			return l, nil
		}
		if !os.IsExist(err) {
			return nil, err
		}
		if fi, err := os.Stat(path); err == nil && time.Since(fi.ModTime()) > lockStale {
			c.logf("hfcache: reclaiming stale lock %s", path)
			os.Remove(path)
			continue
		}
		if time.Now().After(deadline) {
			return nil, fmt.Errorf("hfcache: lock %s is held by another process", path)
		}
		if err := sleepCtx(ctx, 100*time.Millisecond); err != nil {
			return nil, err
		}
	}
}

// linkBlob makes a snapshot entry point at its blob. Symlinks are the official
// layout; hardlinks and copies are fallbacks for platforms without the
// privilege.
func linkOnce(dir, name, blob string) error {
	dst := filepath.Join(dir, name)
	if _, err := os.Lstat(dst); err == nil {
		// Repair a dangling entry (its blob was removed) instead of treating it
		// as present: a caller that receives this path must be able to read it.
		if _, statErr := os.Stat(dst); statErr == nil {
			return nil
		}
		if rmErr := os.Remove(dst); rmErr != nil && !os.IsNotExist(rmErr) {
			return rmErr
		}
	}
	if err := linkBlob(dir, name, blob); err != nil {
		// A concurrent file-list download may have created the same link.
		if _, statErr := os.Stat(dst); statErr == nil {
			return nil
		}
		return err
	}
	return nil
}

func linkBlob(dir, name, blob string) error {
	dst := filepath.Join(dir, name)
	// A nested file needs its parent directories inside the snapshot.
	if parent := filepath.Dir(dst); parent != dir {
		if err := os.MkdirAll(parent, 0o755); err != nil {
			return err
		}
	}
	// The target of a relative symlink resolves from the link's own directory,
	// which for a nested file is below the snapshot root.
	if rel, err := filepath.Rel(filepath.Dir(dst), blob); err == nil {
		if err := os.Symlink(rel, dst); err == nil {
			return nil
		}
	}
	if err := os.Link(blob, dst); err == nil {
		return nil
	}
	in, err := os.Open(blob)
	if err != nil {
		return err
	}
	defer in.Close()
	// Copy beside dst and rename into place. Writing dst directly would follow
	// (and truncate) a symlink another resolver created concurrently, and a
	// partial copy left at dst would later be treated as a cached file.
	tmp, err := os.CreateTemp(filepath.Dir(dst), "."+filepath.Base(name)+".copy-")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	if _, err := io.Copy(tmp, in); err != nil {
		tmp.Close()
		os.Remove(tmpName)
		return err
	}
	if err := tmp.Close(); err != nil {
		os.Remove(tmpName)
		return err
	}
	if err := renameOver(tmpName, dst); err != nil {
		os.Remove(tmpName)
		return err
	}
	return nil
}

func (c *client) request(ctx context.Context, u string) (*http.Request, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", clientInfo+"; tingly-infer-hfcache")
	req.Header.Set("X-Client-Info", clientInfo)
	c.authorize(req)
	return req, nil
}

// authorize adds HF_TOKEN or endpoint basic auth, but only for the configured
// endpoint host; CDN redirects must never see it.
func (c *client) authorize(req *http.Request) {
	if c.ep == nil || !strings.EqualFold(req.URL.Host, c.ep.Host) {
		return
	}
	if c.token != "" {
		req.Header.Set("Authorization", "Bearer "+c.token)
		return
	}
	if c.user != nil {
		if pw, ok := c.user.Password(); ok {
			req.SetBasicAuth(c.user.Username(), pw)
		}
	}
}

func (c *client) getJSON(ctx context.Context, u string, v any) error {
	b, _, err := c.fetchBody(ctx, u, MaxTreeBytes)
	if err != nil {
		return err
	}
	if len(b) > MaxTreeBytes {
		return fmt.Errorf("hfcache: GET %s: response exceeds %d bytes", u, MaxTreeBytes)
	}
	if err := json.Unmarshal(b, v); err != nil {
		return fmt.Errorf("hfcache: GET %s: decode: %w: body=%q", u, err, snippet(b))
	}
	return nil
}

// fetchBody GETs u and reads the body, retrying a connection that drops while
// the body is streaming. limit bounds the allocation; callers check the
// returned length.
func (c *client) fetchBody(ctx context.Context, u string, limit int64) ([]byte, http.Header, error) {
	for attempt := 1; attempt <= maxAttempts; attempt++ {
		start := time.Now()
		resp, err := c.do(ctx, u)
		if err != nil {
			return nil, nil, err
		}
		b, err := io.ReadAll(io.LimitReader(resp.Body, limit+1))
		resp.Body.Close()
		if err == nil {
			return b, resp.Header, nil
		}
		if ctx.Err() != nil {
			return nil, nil, fmt.Errorf("hfcache: GET %s: %w", u, ctx.Err())
		}
		if attempt == maxAttempts {
			return nil, nil, c.errorFor(u, start, attempt, 0, "", nil, err)
		}
		if serr := sleepCtx(ctx, backoff(attempt)); serr != nil {
			return nil, nil, fmt.Errorf("hfcache: GET %s: %w", u, serr)
		}
	}
	return nil, nil, fmt.Errorf("hfcache: GET %s: body failed", u)
}

// wanted selects root metadata and the model*.safetensors shards the graph
// loader accepts. Paths with a directory component are ignored so a tree entry
// can never escape the snapshot directory.
func wanted(path string) bool {
	if path == "" || strings.ContainsAny(path, `/\`) || path == "." || path == ".." {
		return false
	}
	if strings.HasPrefix(path, "model") && strings.HasSuffix(path, ".safetensors") {
		return true
	}
	if path == "model.safetensors.index.json" {
		return true
	}
	switch path {
	case "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
		"special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt",
		"tokenizer.model", "chat_template.jinja":
		return true
	}
	return false
}

func safeName(name string) bool {
	return name != "" && !strings.ContainsAny(name, `/\`) && name != "." && name != ".."
}

// safeRelName accepts a file path that stays inside the snapshot: safe path
// segments joined by "/". Nested files (a model subdirectory) are allowed;
// absolute paths, backslashes and ".." segments are not.
func safeRelName(name string) bool {
	if name == "" || strings.HasPrefix(name, "/") || strings.ContainsAny(name, `\`) {
		return false
	}
	for _, part := range strings.Split(name, "/") {
		if !safeName(part) {
			return false
		}
	}
	return true
}

func escapeRepo(repo string) string {
	return escapeFilePath(repo)
}

// escapeFilePath escapes each path segment but keeps the separating slashes,
// so a nested file resolves at /resolve/<rev>/dir/file rather than %2F.
func escapeFilePath(file string) string {
	parts := strings.Split(file, "/")
	for i := range parts {
		parts[i] = url.PathEscape(parts[i])
	}
	return strings.Join(parts, "/")
}

func isSHA256(s string) bool {
	if len(s) != 64 {
		return false
	}
	_, err := hex.DecodeString(s)
	return err == nil
}

// nextLink extracts rel="next" from a Link header, resolved against current.
// A canonical huggingface.co link, or a same-host link missing the mirror's
// path prefix, is rewritten onto the configured endpoint; any other host is
// rejected.
func nextLink(header, current string, endpoint *url.URL) string {
	for _, part := range strings.Split(header, ",") {
		if !strings.Contains(part, `rel="next"`) {
			continue
		}
		start := strings.IndexByte(part, '<')
		end := strings.IndexByte(part, '>')
		if start < 0 || end <= start {
			continue
		}
		next := part[start+1 : end]
		base, err1 := url.Parse(current)
		u, err2 := url.Parse(next)
		if err1 != nil || err2 != nil || endpoint == nil {
			return ""
		}
		u = base.ResolveReference(u)
		u, _ = rewriteURL(u, endpoint)
		if u.Scheme != "https" && u.Scheme != "http" {
			return ""
		}
		if !strings.EqualFold(u.Host, endpoint.Host) {
			return ""
		}
		return u.String()
	}
	return ""
}

func writeRef(root, repo, revision, sha string) error {
	refs := filepath.Join(repoBase(root, repo), "refs")
	if err := os.MkdirAll(refs, 0o755); err != nil {
		return err
	}
	// Only the requested ref is updated: a tag or commit must not move main.
	return os.WriteFile(filepath.Join(refs, revision), []byte(sha+"\n"), 0o644)
}

func snippet(b []byte) string {
	s := strings.Join(strings.Fields(string(b)), " ")
	if len(s) > 200 {
		s = strings.ToValidUTF8(s[:200], "")
	}
	return s
}

// HumanBytes formats a byte count for progress lines.
func HumanBytes(n int64) string {
	const unit = 1024
	if n < unit {
		return strconv.FormatInt(n, 10) + " B"
	}
	div, exp := int64(unit), 0
	for x := n / unit; x >= unit && exp < 4; x /= unit {
		div *= unit
		exp++
	}
	return fmt.Sprintf("%.1f %ciB", float64(n)/float64(div), "KMGTPE"[exp])
}
