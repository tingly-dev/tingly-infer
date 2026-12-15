package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"strings"

	"github.com/tingly-dev/tingly-infer/hfcache"
	"github.com/tingly-dev/tingly-infer/internal/modelfetch"
)

const (
	recordName = "manifest.json"
	hashBuffer = 1 << 20
	// verifyBytes is the size above which a digest pass gets its own line, so
	// a multi-gigabyte check does not look hung.
	verifyBytes = 256 << 20
)

// errPinMismatch marks content that does not match the pinned size and
// SHA-256, so a cached bad copy can be reported with a recovery hint.
var errPinMismatch = errors.New("pin mismatch")

// fetchOptions collects the knobs that change where bytes may come from.
type fetchOptions struct {
	Offline  bool
	Sources  []string // files or directories holding verified copies
	Endpoint string   // empty leaves HF_ENDPOINT in charge
}

// fetchModel fills root/<model>/ from the local layout, the given sources, or
// hfcache (hub cache first, then the network). Every file is verified against
// its pinned size and SHA-256 before it is placed in the layout.
func fetchModel(ctx context.Context, spec model, root string, opt fetchOptions, out io.Writer) error {
	dir := filepath.Join(root, spec.Name)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	abs, err := filepath.Abs(dir)
	if err != nil {
		abs = dir
	}
	fmt.Fprintf(out, "model %s: %s\n", spec.Name, spec.Title)
	fmt.Fprintf(out, "  dir %s\n", abs)
	if spec.GPU {
		fmt.Fprintf(out, "  note: %s\n", spec.Note)
	}

	for _, p := range spec.Files {
		dest := filepath.Join(dir, p.Name)
		noteVerify(out, dest, p)
		if ok, detail := matchFile(ctx, dest, p); ok {
			fmt.Fprintf(out, "  %-18s cache hit (local layout)  %9s  sha256 %s\n",
				p.Name, hfcache.HumanBytes(p.Size), shortSHA(p.SHA256))
			continue
		} else if detail != "missing" {
			fmt.Fprintf(out, "  %-18s replacing invalid file (%s)\n", p.Name, detail)
		}
		if err := ctx.Err(); err != nil {
			return err
		}

		src, err := findSource(ctx, p, opt.Sources)
		if err != nil {
			return err
		}
		if src != "" {
			if err := install(ctx, src, dest, p); err != nil {
				return err
			}
			fmt.Fprintf(out, "  %-18s cache hit (local source)  %9s  sha256 %s\n  %-18s <- %s\n",
				p.Name, hfcache.HumanBytes(p.Size), shortSHA(p.SHA256), "", src)
			continue
		}
		// modelfetch resolves through hfcache (cache first, then the endpoint),
		// verifies the pinned digest, recovers a stale cache entry, and
		// publishes by hard link or copy. Fetch to a temporary name so a
		// failure never disturbs the current layout file.
		tmp := filepath.Join(dir, fmt.Sprintf(".%s.fetch-%d", p.Name, os.Getpid()))
		_ = os.Remove(tmp)
		fmt.Fprintf(out, "  %-18s resolving %s from %s@%s ...\n",
			p.Name, hfcache.HumanBytes(p.Size), p.Repo, shortSHA(p.Revision))
		res, err := modelfetch.Fetch(ctx, modelfetch.Request{
			Repo: p.Repo, Revision: p.Revision, File: p.File, Dest: tmp,
			SHA256: p.SHA256, MaxBytes: p.Size, Offline: opt.Offline, Endpoint: opt.Endpoint,
		})
		if err != nil {
			os.Remove(tmp)
			if errors.Is(err, hfcache.ErrOffline) {
				return fmt.Errorf("%s: %w: not in the local layout, %s, or the HF cache (%s); pass -source to reuse a local copy",
					p.Name, err, sourceList(opt.Sources), strings.Join(hfcache.DefaultCacheDirs(), ", "))
			}
			if errors.Is(err, modelfetch.ErrDigestMismatch) && opt.Offline {
				return fmt.Errorf("%s: %w (offline, so a matching cache entry is not re-downloaded; remove it or use a fresh HF_HUB_CACHE)", p.Name, err)
			}
			return fmt.Errorf("%s: %w", p.Name, err)
		}
		if err := renameOver(tmp, dest); err != nil {
			os.Remove(tmp)
			return err
		}
		fmt.Fprintf(out, "  %-18s %-12s %9s  sha256 %s  via %s\n",
			p.Name, sourceLabel(res.Source, res.Bytes), hfcache.HumanBytes(p.Size), shortSHA(p.SHA256), res.Endpoint)
	}

	if err := writeRecord(dir, spec); err != nil {
		return err
	}
	fmt.Fprintf(out, "ok: %d file(s) verified in %s\n", len(spec.Files), abs)
	return nil
}

// checkModel verifies the local layout without touching the network: every
// pinned file must be present with the exact size and digest, and the recorded
// provenance must match the pins.
func checkModel(ctx context.Context, spec model, root string, out io.Writer) error {
	dir := filepath.Join(root, spec.Name)
	abs, err := filepath.Abs(dir)
	if err != nil {
		abs = dir
	}
	fmt.Fprintf(out, "model %s: %s\n  dir %s\n", spec.Name, spec.Title, abs)

	bad := 0
	for _, p := range spec.Files {
		noteVerify(out, filepath.Join(dir, p.Name), p)
		ok, detail := matchFile(ctx, filepath.Join(dir, p.Name), p)
		if !ok {
			bad++
			if ctx.Err() != nil {
				return ctx.Err()
			}
			fmt.Fprintf(out, "FAIL %-18s %-12s %s\n", p.Name, p.Role, detail)
			continue
		}
		fmt.Fprintf(out, "OK   %-18s %-12s %9s  sha256 %s\n",
			p.Name, p.Role, hfcache.HumanBytes(p.Size), shortSHA(p.SHA256))
	}
	if err := checkRecord(dir, spec); err != nil {
		bad++
		fmt.Fprintf(out, "FAIL %-18s %s\n", recordName, err)
	}
	if bad > 0 {
		return fmt.Errorf("%d problem(s) in %s", bad, abs)
	}
	fmt.Fprintf(out, "ok: %d file(s) verified, no network used\n", len(spec.Files))
	return nil
}

// noteVerify prints a line before a long digest pass so it does not look hung.
func noteVerify(out io.Writer, path string, p pin) {
	if fi, err := os.Stat(path); err == nil && fi.Size() == p.Size && fi.Size() >= verifyBytes {
		fmt.Fprintf(out, "  %-18s verifying %s ...\n", p.Name, hfcache.HumanBytes(fi.Size()))
	}
}

// matchFile reports whether path holds exactly the pinned file.
func matchFile(ctx context.Context, path string, p pin) (bool, string) {
	fi, err := os.Stat(path)
	if err != nil {
		if os.IsNotExist(err) {
			return false, "missing"
		}
		return false, err.Error()
	}
	if fi.IsDir() {
		return false, "is a directory"
	}
	if fi.Size() != p.Size {
		return false, fmt.Sprintf("size %d, want %d", fi.Size(), p.Size)
	}
	got, err := fileSHA256(ctx, path)
	if err != nil {
		if ctx.Err() != nil {
			return false, ctx.Err().Error()
		}
		return false, err.Error()
	}
	if got != p.SHA256 {
		return false, fmt.Sprintf("sha256 %s, want %s", shortSHA(got), shortSHA(p.SHA256))
	}
	return true, ""
}

func fileSHA256(ctx context.Context, path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	buf := make([]byte, hashBuffer)
	for {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		n, err := f.Read(buf)
		if n > 0 {
			h.Write(buf[:n])
		}
		if err == io.EOF {
			break
		}
		if err != nil {
			return "", err
		}
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// findSource looks for the pinned bytes in the explicitly given files and
// directories. Only those paths are scanned; there is no disk-wide search.
func findSource(ctx context.Context, p pin, roots []string) (string, error) {
	preferred := map[string]bool{p.Name: true, filepath.Base(p.File): true}
	for _, root := range roots {
		if root == "" {
			continue
		}
		fi, err := os.Stat(root)
		if err != nil {
			if os.IsNotExist(err) {
				continue // a stale path must not block the HF cache or network
			}
			return "", fmt.Errorf("source %s: %w", root, err)
		}
		if !fi.IsDir() {
			if ok, _ := matchFile(ctx, root, p); ok {
				return root, nil
			}
			continue
		}
		entries, err := os.ReadDir(root)
		if err != nil {
			return "", err
		}
		// Names that look like this file first; other same-size files second.
		for pass := 0; pass < 2; pass++ {
			for _, e := range entries {
				if ctx.Err() != nil {
					return "", ctx.Err()
				}
				if e.IsDir() || preferred[e.Name()] != (pass == 0) {
					continue
				}
				// Stat, not DirEntry.Info: a symlinked source must be measured
				// by its target, not by the length of the link.
				path := filepath.Join(root, e.Name())
				info, err := os.Stat(path)
				if err != nil || info.Size() != p.Size {
					continue
				}
				if ok, _ := matchFile(ctx, path, p); ok {
					return path, nil
				}
			}
		}
	}
	return "", nil
}

// install links src into dest (copying across filesystems), verifying the
// bytes before the atomic rename. The destination is never left half-written.
func install(ctx context.Context, src, dest string, p pin) error {
	tmp := filepath.Join(filepath.Dir(dest), fmt.Sprintf(".%s.tmp-%d", p.Name, os.Getpid()))
	_ = os.Remove(tmp)
	// hfcache snapshots point at blobs through relative symlinks. Resolve them
	// first: linking the symlink itself would make the relative target resolve
	// from the new directory and break.
	link := src
	if real, err := filepath.EvalSymlinks(src); err == nil {
		link = real
	}
	if err := os.Link(link, tmp); err != nil {
		if err := copyFile(ctx, src, tmp); err != nil {
			os.Remove(tmp)
			return err
		}
	}
	if ok, detail := matchFile(ctx, tmp, p); !ok {
		os.Remove(tmp)
		if err := ctx.Err(); err != nil {
			return err
		}
		return fmt.Errorf("%w: %s: %s", errPinMismatch, src, detail)
	}
	if err := renameOver(tmp, dest); err != nil {
		os.Remove(tmp)
		return err
	}
	return nil
}

func copyFile(ctx context.Context, src, dst string) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	out, err := os.OpenFile(dst, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		return err
	}
	buf := make([]byte, hashBuffer)
	for {
		if err := ctx.Err(); err != nil {
			out.Close()
			os.Remove(dst)
			return err
		}
		n, rerr := in.Read(buf)
		if n > 0 {
			if _, werr := out.Write(buf[:n]); werr != nil {
				out.Close()
				os.Remove(dst)
				return werr
			}
		}
		if rerr == io.EOF {
			break
		}
		if rerr != nil {
			out.Close()
			os.Remove(dst)
			return rerr
		}
	}
	if err := out.Sync(); err != nil {
		out.Close()
		os.Remove(dst)
		return err
	}
	return out.Close()
}

// renameOver replaces dst, retrying after removing it on platforms where a
// rename over an existing file fails (Windows).
func renameOver(src, dst string) error {
	if err := os.Rename(src, dst); err == nil {
		return nil
	}
	if _, err := os.Lstat(dst); err == nil {
		if err := os.Remove(dst); err != nil && !os.IsNotExist(err) {
			return err
		}
	}
	return os.Rename(src, dst)
}

func specRecord(spec model) record {
	return record{Version: recordVersion, Model: spec.Name, Files: spec.Files}
}

func writeRecord(dir string, spec model) error {
	b, err := json.MarshalIndent(specRecord(spec), "", "  ")
	if err != nil {
		return err
	}
	b = append(b, '\n')
	path := filepath.Join(dir, recordName)
	if old, err := os.ReadFile(path); err == nil && bytes.Equal(old, b) {
		return nil
	}
	tmp := fmt.Sprintf("%s.tmp-%d", path, os.Getpid())
	if err := os.WriteFile(tmp, b, 0o644); err != nil {
		return err
	}
	if err := renameOver(tmp, path); err != nil {
		os.Remove(tmp)
		return err
	}
	return nil
}

func readRecord(dir string) (record, error) {
	var rec record
	b, err := os.ReadFile(filepath.Join(dir, recordName))
	if err != nil {
		if os.IsNotExist(err) {
			return rec, fmt.Errorf("missing; re-run image:fetch")
		}
		return rec, err
	}
	if err := json.Unmarshal(b, &rec); err != nil {
		return rec, fmt.Errorf("invalid JSON: %w", err)
	}
	return rec, nil
}

func checkRecord(dir string, spec model) error {
	got, err := readRecord(dir)
	if err != nil {
		return err
	}
	want := specRecord(spec)
	if got.Version != want.Version || got.Model != want.Model || len(got.Files) != len(want.Files) {
		return fmt.Errorf("does not match the pinned model; re-run image:fetch")
	}
	for i := range want.Files {
		if !reflect.DeepEqual(got.Files[i], want.Files[i]) {
			return fmt.Errorf("%s: provenance differs from the pin; re-run image:fetch", want.Files[i].Name)
		}
	}
	return nil
}

func sourceLabel(src hfcache.Source, n int64) string {
	if src == hfcache.FromDownload && n > 0 {
		return "downloaded"
	}
	return "cache hit"
}

func shortSHA(s string) string {
	if len(s) <= 12 {
		return s
	}
	return s[:12]
}

func sourceList(sources []string) string {
	if len(sources) == 0 {
		return "no -source given"
	}
	return "sources " + strings.Join(sources, string(os.PathListSeparator))
}
