// Package hfcache resolves an MLX model directory from a local path or a
// Hugging Face repository, preferring the local hub cache and downloading
// missing metadata and safetensors shards into the standard hub layout.
//
// It is the shared model resolver for the MLX tooling (bench:mlx now, the
// worker later). It knows nothing about MLX itself: it returns a directory
// holding config.json, tokenizer files and model*.safetensors.
//
// Downloads verify the advertised size and, for files Hugging Face publishes
// with an LFS oid, the SHA-256 of the content. The cache layout follows the
// official Python client: models--org--name/{blobs,snapshots/<sha>,refs/<rev>},
// with snapshot entries symlinked to ../../blobs/<etag> (hardlink or copy as a
// fallback), .locks/ per-file locks, and Range-resumed .incomplete blobs.
// Tokens come from HF_TOKEN, HF_TOKEN_PATH or ~/.huggingface/token.
// HF_HUB_OFFLINE=1 (or Options.Offline) refuses to download and reports the
// cache roots searched.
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
	"time"

	"github.com/tingly-dev/tingly-infer/internal/limitread"
)

// MaxTreeBytes bounds one tree API page, so a hostile or broken server cannot
// make the resolver allocate without limit.
const MaxTreeBytes = 32 << 20

const (
	maxFiles     = 512
	maxFileBytes = int64(64) << 30
)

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
// and verified.
type Progress struct {
	Index, Total int
	Path         string
	Bytes        int64
	TotalBytes   int64
	SHA256       bool
}

// Options configures Resolve.
type Options struct {
	// Roots are the hub cache roots to search, in order; the first is also
	// where a download lands. Empty means HF_HUB_CACHE, HF_HOME/hub, then
	// ~/.cache/huggingface/hub.
	Roots []string
	// Revision is a branch or commit; empty means "main".
	Revision string
	// Endpoint is the Hugging Face base URL; empty means HF_ENDPOINT or
	// https://huggingface.co.
	Endpoint string
	// Offline forbids downloads. HF_HUB_OFFLINE=1 also sets it.
	Offline bool
	// Token is a Hugging Face access token; empty means HF_TOKEN.
	Token string
	// Progress is called for each file after it is written. It may be nil.
	Progress func(Progress)
	// Client is the HTTP client; nil uses a client with no overall timeout.
	Client *http.Client
}

// Roots returns the configured hub cache roots, in search order.
func Roots() []string {
	var out []string
	if v := os.Getenv("HF_HUB_CACHE"); v != "" {
		out = append(out, v)
	}
	if v := os.Getenv("HF_HOME"); v != "" {
		out = append(out, filepath.Join(v, "hub"))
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

// Resolve returns a model directory for spec: an existing directory, a cached
// repository, or a repository downloaded now. It prints nothing; callers log
// Progress and Result.
func Resolve(ctx context.Context, spec string, opt Options) (Result, error) {
	if spec == "" {
		return Result{}, errors.New("hfcache: empty model")
	}
	if fi, err := os.Stat(spec); err == nil {
		if !fi.IsDir() {
			return Result{}, fmt.Errorf("hfcache: %s is not a directory", spec)
		}
		if !usable(spec) {
			return Result{}, fmt.Errorf("hfcache: %s has no config.json and model*.safetensors", spec)
		}
		return Result{Dir: spec, Source: FromDirectory}, nil
	} else if looksLikePath(spec) {
		return Result{}, fmt.Errorf("hfcache: model directory %s does not exist", spec)
	}
	if err := validRepo(spec); err != nil {
		return Result{}, err
	}

	roots := opt.Roots
	if len(roots) == 0 {
		roots = Roots()
	}
	roots = dedupe(roots)
	if len(roots) == 0 {
		return Result{}, errors.New("hfcache: no model directory and no HF cache root")
	}
	revision := opt.Revision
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
		return Result{}, fmt.Errorf("hfcache: %s is not cached under %s and downloads are disabled (offline; HF_HUB_OFFLINE=1)", spec, strings.Join(roots, ", "))
	}
	return download(ctx, spec, revision, roots[0], opt)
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
		if usable(d) {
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
	if b, err := limitread.File(index, 8<<20); err == nil {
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

// ------------------------------------------------------------------ remote --

type apiFile struct {
	Path string
	Size int64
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
	progress func(Progress)
}

// fetchError is one failed HTTP exchange with enough context to diagnose a
// proxy, a mirror or an outage: the full URL, host, status, response body
// prefix, elapsed time and the endpoint/proxy in effect.
type fetchError struct {
	URL      string
	Host     string
	Endpoint string
	Proxy    string
	Status   string // e.g. "502 Bad Gateway"; empty for a transport error
	Body     string
	Elapsed  time.Duration
	Attempts int
	Cause    error
	hint     bool
}

func (e *fetchError) Unwrap() error { return e.Cause }

func (e *fetchError) Error() string {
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
		b.WriteString("\n  hint: if huggingface.co is unreachable, set HF_ENDPOINT=https://hf-mirror.com; " +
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

// clientInfo is the compatibility string sent to Hugging Face. There is no
// official Go client; this mirrors huggingface_hub's headers while the rest of
// the request behavior (token, cache layout, resume, locking) follows its
// documented behavior. It is not a claim that Python is involved.
const clientInfo = "huggingface_hub/0.34.0"

// resolveToken follows the official client: Options.Token, HF_TOKEN, then
// HF_TOKEN_PATH or ~/.huggingface/token. The value is never logged.
func resolveToken(opt Options) string {
	if opt.Token != "" {
		return strings.TrimSpace(opt.Token)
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
// host.
func endpointFrom(opt Options) (*url.URL, error) {
	endpoint := opt.Endpoint
	if endpoint == "" {
		endpoint = os.Getenv("HF_ENDPOINT")
	}
	if endpoint == "" {
		endpoint = "https://huggingface.co"
	}
	endpoint = strings.TrimSuffix(endpoint, "/")
	u, err := url.Parse(endpoint)
	if err != nil || (u.Scheme != "https" && u.Scheme != "http") || u.Host == "" {
		return nil, fmt.Errorf("hfcache: invalid endpoint %q", endpoint)
	}
	if (u.Path != "" && u.Path != "/") || u.RawQuery != "" || u.Fragment != "" {
		return nil, fmt.Errorf("hfcache: endpoint %q must be a scheme and host without a path", endpoint)
	}
	return u, nil
}

// isCanonicalHF reports a redirect/pagination URL that a mirror should serve
// instead. CDN hosts are deliberately not rewritten.
func isCanonicalHF(host string) bool {
	h := strings.ToLower(host)
	return h == "huggingface.co" || h == "www.huggingface.co"
}

// rewriteHost moves a canonical huggingface.co URL onto the configured
// endpoint, which is what a mirror needs for Link headers and redirects.
func rewriteHost(u *url.URL, ep *url.URL) *url.URL {
	if u == nil || ep == nil || !isCanonicalHF(u.Host) || strings.EqualFold(u.Host, ep.Host) {
		return u
	}
	out := *u
	out.Scheme, out.Host = ep.Scheme, ep.Host
	return &out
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

func download(ctx context.Context, repo, revision, root string, opt Options) (Result, error) {
	ep, err := endpointFrom(opt)
	if err != nil {
		return Result{}, err
	}
	token := resolveToken(opt)
	base := opt.Client
	if base == nil {
		// No overall timeout: shards can be many gigabytes. Response header
		// and TLS timeouts still bound the metadata calls and a stalled
		// connection before the body starts.
		base = &http.Client{Transport: &http.Transport{
			Proxy:                 http.ProxyFromEnvironment,
			ResponseHeaderTimeout: 60 * time.Second,
			TLSHandshakeTimeout:   15 * time.Second,
			IdleConnTimeout:       90 * time.Second,
		}}
	}
	user := ep.User
	ep.User = nil
	c := &client{endpoint: strings.TrimSuffix(ep.String(), "/"), ep: ep, user: user, token: token, progress: opt.Progress}
	c.proxy, c.proxySet = proxyFromEnv()
	hc := *base
	orig := hc.CheckRedirect
	hc.CheckRedirect = func(req *http.Request, via []*http.Request) error {
		if len(via) >= 10 {
			return errors.New("stopped after 10 redirects")
		}
		if orig != nil {
			if err := orig(req, via); err != nil {
				return err
			}
		}
		before := req.URL
		req.URL = rewriteHost(req.URL, c.ep)
		if req.URL != before && len(via) > 0 && strings.EqualFold(req.URL.Host, via[len(via)-1].URL.Host) {
			return fmt.Errorf("redirect loop: %s redirected to %s, which rewrites back to %s", via[len(via)-1].URL, before, req.URL)
		}
		// Go drops Authorization on a host change; a rewritten mirror request
		// is still going to the configured endpoint, so restore it.
		c.authorize(req)
		return nil
	}
	c.http = &hc

	sha, err := c.revision(ctx, repo, revision)
	if err != nil {
		return Result{}, err
	}
	files, err := c.tree(ctx, repo, sha)
	if err != nil {
		return Result{}, err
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
	// A unique temporary directory keeps concurrent resolvers from deleting
	// each other's files; the snapshot appears atomically on success.
	if err := os.MkdirAll(filepath.Dir(dir), 0o755); err != nil {
		return Result{}, err
	}
	cleanupStaleTemps(dir)
	// Another resolver may have installed this snapshot between the cache scan
	// and here; do not download again.
	if usable(dir) {
		return Result{Dir: dir, Root: root, Revision: sha, Source: FromCache}, nil
	}
	var result Result
	result.Dir, result.Root, result.Revision, result.Source = dir, root, sha, FromDownload
	links := make([]snapshotLink, 0, len(files))
	for i, f := range files {
		blob, downloaded, shaOK, err := c.fetchFile(ctx, repo, sha, f, blobsDir, lockDir)
		if err != nil {
			return Result{}, err
		}
		links = append(links, snapshotLink{name: f.Path, blob: blob})
		result.Bytes += downloaded
		if downloaded > 0 {
			result.SizeOnly++
			if shaOK {
				result.Verified++
				result.SizeOnly--
			}
		}
		if c.progress != nil {
			c.progress(Progress{Index: i + 1, Total: len(files), Path: f.Path, Bytes: downloaded, TotalBytes: result.Bytes, SHA256: shaOK})
		}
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

// errorFor builds a fetchError with the endpoint, proxy and elapsed context.
func (c *client) errorFor(u string, start time.Time, attempt, code int, status string, body []byte, cause error) *fetchError {
	e := &fetchError{
		URL: u, Host: hostOf(u), Endpoint: c.endpoint, Proxy: c.proxy,
		Status: status, Body: snippet(body), Elapsed: time.Since(start),
		Attempts: attempt, Cause: cause,
	}
	e.hint = cause != nil || c.proxySet || code == http.StatusTooManyRequests || code >= 500
	return e
}

// do performs one GET with retries for transport errors and 429/5xx. It
// returns a response whose body the caller must close. Non-retryable statuses
// and exhausted retries produce a fetchError carrying the full exchange.
func (c *client) do(ctx context.Context, u string) (*http.Response, error) {
	return c.doReq(ctx, u, nil)
}

// doReq is do with a hook to add request headers (Range, for example).
func (c *client) doReq(ctx context.Context, u string, prep func(*http.Request)) (*http.Response, error) {
	start := time.Now()
	var last *fetchError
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
			last = c.errorFor(u, start, attempt, 0, "", nil, err)
			if ctx.Err() != nil {
				return nil, fmt.Errorf("hfcache: GET %s: %w", u, ctx.Err())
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
			if err := sleepCtx(ctx, delay); err != nil {
				return nil, fmt.Errorf("hfcache: GET %s: %w", u, err)
			}
			continue
		}
		if attempt == maxAttempts {
			break
		}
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

func (c *client) tree(ctx context.Context, repo, sha string) ([]apiFile, error) {
	next := c.endpoint + "/api/models/" + escapeRepo(repo) + "/tree/" + url.PathEscape(sha) + "?recursive=true"
	var out []apiFile
	seen := 0
	for next != "" {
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
			if e.Type != "file" || !wanted(e.Path) {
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
	hasConfig, hasWeights := false, false
	for _, f := range out {
		hasConfig = hasConfig || f.Path == "config.json"
		hasWeights = hasWeights || strings.HasPrefix(f.Path, "model") && strings.HasSuffix(f.Path, ".safetensors")
	}
	if !hasConfig || !hasWeights {
		return nil, fmt.Errorf("hfcache: %s tree has no config.json or model*.safetensors weights", repo)
	}
	return out, nil
}

// snapshotLink is one snapshot entry after its blob is installed.
type snapshotLink struct {
	name, blob string
}

// fetchFile installs one file as a blob under the official hub layout and
// returns the blob name. A per-file lock serializes concurrent resolvers; a
// download resumes a partial .incomplete blob with a Range request and verifies
// the LFS SHA-256 when Hugging Face published one.
func (c *client) fetchFile(ctx context.Context, repo, sha string, f apiFile, blobsDir, lockDir string) (blob string, downloaded int64, shaOK bool, err error) {
	lockPath := filepath.Join(lockDir, sha+"--"+strings.ReplaceAll(f.Path, "/", "--")+".lock")
	release, err := acquireLock(ctx, lockPath)
	if err != nil {
		return "", 0, false, err
	}
	defer release()

	blob = f.SHA
	if blob != "" {
		if fileSize(filepath.Join(blobsDir, blob)) == f.Size {
			return blob, 0, false, nil
		}
	}
	incomplete := filepath.Join(blobsDir, incompleteName(f, blob))
	u := c.endpoint + "/" + escapeRepo(repo) + "/resolve/" + url.PathEscape(sha) + "/" + url.PathEscape(f.Path)

	for attempt := 1; attempt <= maxAttempts; attempt++ {
		have := fileSize(incomplete)
		if have < 0 {
			have = 0
		}
		if have > f.Size {
			os.Remove(incomplete)
			have = 0
		}
		if have == f.Size {
			name, ok, ferr := finalizeBlob(incomplete, f)
			if ferr != nil {
				os.Remove(incomplete)
				return "", 0, false, fmt.Errorf("hfcache: GET %s: %w", u, ferr)
			}
			if rerr := os.Rename(incomplete, filepath.Join(blobsDir, name)); rerr != nil {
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
		if f.SHA == "" && validBlobName(etag) && fileSize(filepath.Join(blobsDir, etag)) == f.Size {
			// Another resolver installed this non-LFS file while we waited.
			resp.Body.Close()
			return etag, 0, false, nil
		}
		start := time.Now()
		name, ok, n, retry, werr := c.writeBlob(resp, u, f, incomplete, have, etag, start)
		if werr == nil {
			if rerr := os.Rename(incomplete, filepath.Join(blobsDir, name)); rerr != nil {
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
	n, copyErr := io.Copy(io.MultiWriter(wt, h), resp.Body)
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
	if total != f.Size {
		if total > f.Size {
			os.Remove(incomplete)
		}
		return "", false, n, true, fmt.Errorf("hfcache: GET %s: got %d of %d bytes", u, total, f.Size)
	}
	sum := hex.EncodeToString(h.Sum(nil))
	if f.SHA != "" {
		if sum != f.SHA {
			os.Remove(incomplete)
			return "", false, n, false, fmt.Errorf("hfcache: GET %s: sha256 %s, Hugging Face says %s", u, sum, f.SHA)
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

func incompleteName(f apiFile, blob string) string {
	if blob != "" {
		return blob + ".incomplete"
	}
	return strings.ReplaceAll(f.Path, "/", "--") + ".incomplete"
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
			return "", false, fmt.Errorf("sha256 %s, Hugging Face says %s", sum, f.SHA)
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

// acquireLock takes an exclusive per-file lock so two processes do not fetch
// the same shard. Locks older than six hours are considered abandoned; a live
// download never needs to wait longer than the lock owner's transfer.
func acquireLock(ctx context.Context, path string) (func(), error) {
	deadline := time.Now().Add(2 * time.Hour)
	for {
		f, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o644)
		if err == nil {
			fmt.Fprintf(f, "%d %s\n", os.Getpid(), time.Now().UTC().Format(time.RFC3339))
			f.Close()
			return func() { os.Remove(path) }, nil
		}
		if !os.IsExist(err) {
			return nil, err
		}
		if fi, err := os.Stat(path); err == nil && time.Since(fi.ModTime()) > 6*time.Hour {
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
func linkBlob(dir, name, blob string) error {
	dst := filepath.Join(dir, name)
	if rel, err := filepath.Rel(dir, blob); err == nil {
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
	out, err := os.Create(dst)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		out.Close()
		return err
	}
	return out.Close()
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
		resp, err := c.do(ctx, u)
		if err != nil {
			return nil, nil, err
		}
		start := time.Now()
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

func escapeRepo(repo string) string {
	parts := strings.Split(repo, "/")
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
// A canonical huggingface.co link is rewritten onto the configured endpoint
// (mirrors return such links); any other host is rejected.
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
		u = rewriteHost(u, endpoint)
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
