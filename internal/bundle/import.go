package bundle

import (
	"archive/tar"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path"
	"path/filepath"
	"strings"

	"github.com/tingly-dev/tingly-infer/internal/llamapack"
	"github.com/tingly-dev/tingly-infer/internal/mlxpack"
	"github.com/tingly-dev/tingly-infer/internal/sdcpppack"
	"github.com/tingly-dev/tingly-infer/internal/whisperpack"
)

// Install actions reported for every entry.
const (
	Installed = "installed"
	Skipped   = "skipped"
	Replaced  = "replaced"
)

// Options controls one import.
type Options struct {
	// Dest is the bundle root. The archive is installed below it and never
	// outside it.
	Dest string
	// Force replaces an existing file that differs from the bundle. Without
	// it, import refuses before writing any payload file.
	Force bool
	// DryRun verifies the archive and reports actions without writing.
	DryRun bool
}

// Action is one planned or completed install step.
type Action struct {
	Entry  Entry
	Action string
}

// Report is the outcome of an import.
type Report struct {
	Manifest  Manifest
	Actions   []Action
	Installed int
	Skipped   int
	Replaced  int
	// TotalBytes is the sum of payload bytes that were written (installed or
	// replaced); skipped files are not counted.
	TotalBytes int64
	// Next is the command an operator runs to check the installed tree.
	Next string
}

// Import verifies path and installs it below opt.Dest. Verification happens
// before any payload is written: a corrupt archive, a digest mismatch, an
// unlisted file or a refused overwrite leaves the destination untouched.
func Import(archive string, opt Options) (*Report, error) {
	if opt.Dest == "" {
		opt.Dest = "."
	}
	root, err := prepareRoot(opt.Dest)
	if err != nil {
		return nil, err
	}
	scan, err := scanArchive(archive)
	if err != nil {
		return nil, err
	}
	m := scan.manifest

	actions, err := preflight(root, m, opt.Force)
	if err != nil {
		return nil, err
	}
	report := &Report{Manifest: *m, Actions: actions}
	if opt.DryRun {
		countActions(report)
		report.TotalBytes = writtenBytes(report.Actions)
		report.Next = nextCommand(root, m.Config)
		return report, nil
	}

	// Verify all destinations once more before creating anything, then stage
	// the archive below the root and move verified files into place.
	if err := os.MkdirAll(root, 0o755); err != nil {
		return nil, err
	}
	stage, err := os.MkdirTemp(root, ".tingly-infer-bundle-")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(stage)
	skip := make(map[string]bool, len(actions))
	for _, a := range actions {
		if a.Entry.Type == TypeFile && a.Action == Skipped {
			skip[a.Entry.Dest] = true
		}
	}
	if _, err := extract(archive, stage, scan, skip); err != nil {
		return nil, err
	}
	if err := installFiles(root, stage, m, actions, opt.Force); err != nil {
		return nil, err
	}
	if err := installLinks(root, m, actions, opt.Force); err != nil {
		return nil, err
	}
	if err := sealPacks(root, m); err != nil {
		return nil, err
	}

	countActions(report)
	report.TotalBytes = writtenBytes(report.Actions)
	report.Next = nextCommand(root, m.Config)
	return report, nil
}

// writtenBytes counts payload bytes that an import writes or replaces.
func writtenBytes(actions []Action) int64 {
	var total int64
	for _, a := range actions {
		if a.Entry.Type != TypeFile {
			continue
		}
		switch a.Action {
		case Installed, Replaced:
			total += a.Entry.Size
		}
	}
	return total
}

func countActions(r *Report) {
	for _, a := range r.Actions {
		switch a.Action {
		case Installed:
			r.Installed++
		case Skipped:
			r.Skipped++
		case Replaced:
			r.Replaced++
		}
	}
}

// scanned is the result of the verification pass.
type scanned struct {
	manifest     *Manifest
	manifestSHA  string
	files        map[string]scannedFile // dest -> verified bytes
	payloadLimit int64
}

type scannedFile struct {
	sha  string
	size int64
}

// scanArchive reads the whole archive once and verifies every payload digest
// against the manifest, without writing anything.
func scanArchive(archive string) (*scanned, error) {
	f, err := os.Open(archive)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return nil, err
	}
	payloadLimit := maxPayloadBytes(st.Size())
	gz, err := gzip.NewReader(f)
	if err != nil {
		return nil, fmt.Errorf("bundle: %w", err)
	}
	defer gz.Close()
	tr := tar.NewReader(gz)

	out := &scanned{files: make(map[string]scannedFile), payloadLimit: payloadLimit}
	var manifestData []byte
	var payloadBytes int64
	for {
		hdr, err := tr.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, fmt.Errorf("bundle: %w", err)
		}
		if hdr.Typeflag != tar.TypeReg {
			return nil, fmt.Errorf("bundle: entry %q is not a regular file", hdr.Name)
		}
		name := hdr.Name
		if err := archiveName(name); err != nil {
			return nil, err
		}
		switch {
		case name == ManifestName:
			if manifestData != nil {
				return nil, errors.New("bundle: duplicate manifest")
			}
			data, err := io.ReadAll(io.LimitReader(tr, maxManifestBytes+1))
			if err != nil {
				return nil, fmt.Errorf("bundle: manifest: %w", err)
			}
			if len(data) > maxManifestBytes {
				return nil, fmt.Errorf("bundle: manifest exceeds %d bytes", maxManifestBytes)
			}
			manifestData = data
		case strings.HasPrefix(name, payloadPrefix):
			dest := strings.TrimPrefix(name, payloadPrefix)
			if err := checkRel(dest); err != nil {
				return nil, fmt.Errorf("bundle: archive entry %q: %w", name, err)
			}
			if _, ok := out.files[dest]; ok {
				return nil, fmt.Errorf("bundle: duplicate archive entry %q", name)
			}
			if hdr.Size < 0 || payloadBytes > payloadLimit-hdr.Size {
				return nil, fmt.Errorf("bundle: payload exceeds %d bytes for this archive", payloadLimit)
			}
			h := sha256.New()
			n, err := io.Copy(h, tr)
			if err != nil {
				return nil, fmt.Errorf("bundle: %s: %w", name, err)
			}
			if n != hdr.Size {
				return nil, fmt.Errorf("bundle: %s: read %d of %d bytes", name, n, hdr.Size)
			}
			payloadBytes += n
			out.files[dest] = scannedFile{sha: hex.EncodeToString(h.Sum(nil)), size: n}
		default:
			return nil, fmt.Errorf("bundle: unexpected archive entry %q", name)
		}
		if len(out.files) > maxEntries {
			return nil, fmt.Errorf("bundle: archive has more than %d payload files", maxEntries)
		}
	}
	if manifestData == nil {
		return nil, errors.New("bundle: archive has no manifest")
	}
	var m Manifest
	if err := json.Unmarshal(manifestData, &m); err != nil {
		return nil, fmt.Errorf("bundle: manifest: %w", err)
	}
	if err := Validate(&m); err != nil {
		return nil, err
	}
	// The manifest is the only authority: payload entries it does not list are
	// rejected, and every listed file must be present with the pinned bytes.
	listed := make(map[string]bool, len(m.Entries))
	for _, e := range m.Entries {
		if e.Type != TypeFile {
			continue
		}
		listed[e.Dest] = true
		got, ok := out.files[e.Dest]
		if !ok {
			return nil, fmt.Errorf("bundle: manifest lists %q but the archive does not contain it", e.Dest)
		}
		if got.size != e.Size || got.sha != e.SHA256 {
			return nil, fmt.Errorf("bundle: %s: digest or size mismatch (archive %d bytes sha256 %s, manifest %d bytes sha256 %s)",
				e.Dest, got.size, got.sha, e.Size, e.SHA256)
		}
	}
	for dest := range out.files {
		if !listed[dest] {
			return nil, fmt.Errorf("bundle: archive contains %q, which the manifest does not list", dest)
		}
	}
	sum := sha256.Sum256(manifestData)
	out.manifest = &m
	out.manifestSHA = hex.EncodeToString(sum[:])
	return out, nil
}

// archiveName rejects absolute paths, traversal and Windows-hostile names
// before the path is used for anything.
func archiveName(name string) error {
	if name == "" || strings.HasPrefix(name, "/") {
		return fmt.Errorf("bundle: unsafe archive entry %q", name)
	}
	if err := unsafePathChars(name); err != nil {
		return fmt.Errorf("bundle: unsafe archive entry: %w", err)
	}
	for _, part := range strings.Split(name, "/") {
		switch part {
		case "", ".", "..":
			return fmt.Errorf("bundle: unsafe archive entry %q", name)
		}
	}
	return nil
}

// preflight inspects every destination and decides its action. Any conflict
// is reported before a single byte is written.
func preflight(root string, m *Manifest, force bool) ([]Action, error) {
	// No entry may also be a parent directory of another entry.
	files := make(map[string]bool, len(m.Entries))
	for _, e := range m.Entries {
		files[e.Dest] = true
	}
	for _, e := range m.Entries {
		parts := strings.Split(e.Dest, "/")
		for i := 1; i < len(parts); i++ {
			parent := strings.Join(parts[:i], "/")
			if files[parent] {
				return nil, fmt.Errorf("bundle: %q is a file, but %q needs it as a directory", parent, e.Dest)
			}
		}
	}

	actions := make([]Action, 0, len(m.Entries))
	index := entryIndex(m)
	for _, e := range m.Entries {
		var err error
		var act string
		if e.Type == TypeLink {
			target, err := resolveLink(index, e.Dest)
			if err != nil {
				return nil, err
			}
			act, err = inspect(root, e.Dest, target.Size, target.SHA256, force)
		} else {
			act, err = inspect(root, e.Dest, e.Size, e.SHA256, force)
		}
		if err != nil {
			return nil, err
		}
		actions = append(actions, Action{Entry: e, Action: act})
	}
	return actions, nil
}

// inspect reports what installing dest would do. It refuses to look through or
// replace a symlink.
func inspect(root, dest string, size int64, sum string, force bool) (string, error) {
	target := filepath.Join(root, filepath.FromSlash(dest))
	parts := strings.Split(dest, "/")
	cur := root
	for _, part := range parts[:len(parts)-1] {
		cur = filepath.Join(cur, part)
		info, err := os.Lstat(cur)
		if os.IsNotExist(err) {
			return Installed, nil
		}
		if err != nil {
			return "", err
		}
		if info.Mode()&os.ModeSymlink != 0 {
			return "", fmt.Errorf("bundle: refusing to write through symlink %s", cur)
		}
		if !info.IsDir() {
			return "", fmt.Errorf("bundle: %s exists and is not a directory", cur)
		}
	}
	info, err := os.Lstat(target)
	if os.IsNotExist(err) {
		return Installed, nil
	}
	if err != nil {
		return "", err
	}
	if info.Mode()&os.ModeSymlink != 0 {
		return "", fmt.Errorf("bundle: refusing to replace symlink %s", target)
	}
	if !info.Mode().IsRegular() {
		return "", fmt.Errorf("bundle: refusing to replace non-regular file %s", target)
	}
	got, err := fileSHA256(target)
	if err != nil {
		return "", err
	}
	if info.Size() == size && got == sum {
		return Skipped, nil
	}
	if !force {
		return "", fmt.Errorf("bundle: %s already exists with different content (use --force to replace)", target)
	}
	return Replaced, nil
}

func fileSHA256(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// entryIndex builds the destination lookup used by link resolution.
func entryIndex(m *Manifest) map[string]*Entry {
	byDest := make(map[string]*Entry, len(m.Entries))
	for i := range m.Entries {
		byDest[m.Entries[i].Dest] = &m.Entries[i]
	}
	return byDest
}

// resolveLink follows the link chain to the regular file that carries the
// bytes.
func resolveLink(byDest map[string]*Entry, dest string) (*Entry, error) {
	seen := map[string]bool{}
	cur := dest
	for hops := 0; hops <= len(byDest); hops++ {
		if seen[cur] {
			return nil, fmt.Errorf("bundle: link cycle at %q", dest)
		}
		seen[cur] = true
		e := byDest[cur]
		if e == nil {
			return nil, fmt.Errorf("bundle: link %q points outside the bundle", dest)
		}
		if e.Type == TypeFile {
			return e, nil
		}
		cur = path.Join(path.Dir(cur), e.Link)
	}
	return nil, fmt.Errorf("bundle: link cycle at %q", dest)
}

// extract reads the archive a second time, verifies the manifest and every
// digest again, and writes the payload into stage. Skipped files are verified
// but not materialized, so a no-op re-import needs no extra free space.
func extract(archive, stage string, scan *scanned, skip map[string]bool) (map[string]string, error) {
	f, err := os.Open(archive)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		return nil, err
	}
	defer gz.Close()
	tr := tar.NewReader(gz)

	m := scan.manifest
	want := make(map[string]Entry, len(m.Entries))
	for _, e := range m.Entries {
		if e.Type == TypeFile {
			want[e.Dest] = e
		}
	}
	staged := make(map[string]string, len(want))
	manifestSeen := 0
	var payloadBytes int64
	for {
		hdr, err := tr.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, err
		}
		if hdr.Typeflag != tar.TypeReg {
			return nil, fmt.Errorf("bundle: entry %q is not a regular file", hdr.Name)
		}
		if err := archiveName(hdr.Name); err != nil {
			return nil, err
		}
		if hdr.Name == ManifestName {
			manifestSeen++
			h := sha256.New()
			data, err := io.ReadAll(io.LimitReader(io.TeeReader(tr, h), maxManifestBytes+1))
			if err != nil {
				return nil, err
			}
			if len(data) > maxManifestBytes {
				return nil, errors.New("bundle: manifest changed between passes")
			}
			if got := hex.EncodeToString(h.Sum(nil)); got != scan.manifestSHA {
				return nil, errors.New("bundle: manifest changed between verification and extraction")
			}
			continue
		}
		dest := strings.TrimPrefix(hdr.Name, payloadPrefix)
		e, ok := want[dest]
		if !ok {
			return nil, fmt.Errorf("bundle: archive entry %q is not in the verified manifest", hdr.Name)
		}
		if hdr.Size < 0 || payloadBytes > scan.payloadLimit-hdr.Size {
			return nil, fmt.Errorf("bundle: payload exceeds %d bytes for this archive", scan.payloadLimit)
		}
		payloadBytes += hdr.Size
		if _, ok := staged[dest]; ok {
			return nil, fmt.Errorf("bundle: duplicate archive entry %q", hdr.Name)
		}
		if skip[dest] {
			h := sha256.New()
			n, err := io.Copy(h, tr)
			if err != nil {
				return nil, fmt.Errorf("bundle: %s: %w", hdr.Name, err)
			}
			if n != e.Size || hex.EncodeToString(h.Sum(nil)) != e.SHA256 {
				return nil, fmt.Errorf("bundle: %s: digest or size mismatch while extracting", dest)
			}
			continue
		}
		staged[dest], err = writeStaged(tr, stage, e)
		if err != nil {
			return nil, err
		}
	}
	if manifestSeen != 1 {
		return nil, fmt.Errorf("bundle: archive has %d manifests", manifestSeen)
	}
	for dest := range want {
		if _, ok := staged[dest]; !ok && !skip[dest] {
			return nil, fmt.Errorf("bundle: archive is missing %q", dest)
		}
	}
	return staged, nil
}

func writeStaged(r io.Reader, stage string, e Entry) (string, error) {
	dst := filepath.Join(stage, filepath.FromSlash(e.Dest))
	if err := secureMkdir(stage, path.Dir(e.Dest)); err != nil {
		return "", err
	}
	f, err := os.OpenFile(dst, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
	if err != nil {
		return "", err
	}
	h := sha256.New()
	n, err := io.Copy(io.MultiWriter(f, h), r)
	closeErr := f.Close()
	if err != nil {
		return "", err
	}
	if closeErr != nil {
		return "", closeErr
	}
	if n != e.Size || hex.EncodeToString(h.Sum(nil)) != e.SHA256 {
		return "", fmt.Errorf("bundle: %s: digest or size mismatch while extracting", e.Dest)
	}
	mode := os.FileMode(e.Mode)
	if mode == 0 {
		mode = 0o644
	}
	if err := os.Chmod(dst, mode); err != nil {
		return "", err
	}
	return dst, nil
}

// installFiles moves staged payload files into root. Paths were validated and
// inspected in preflight; parents are created one component at a time so an
// existing symlink cannot redirect a write outside the root.
func installFiles(root, stage string, m *Manifest, actions []Action, force bool) error {
	byDest := make(map[string]string, len(actions))
	for _, a := range actions {
		if a.Entry.Type == TypeFile {
			byDest[a.Entry.Dest] = a.Action
		}
	}
	for _, e := range m.Entries {
		if e.Type != TypeFile {
			continue
		}
		act := byDest[e.Dest]
		src := filepath.Join(stage, filepath.FromSlash(e.Dest))
		if act == Skipped {
			continue
		}
		dst := filepath.Join(root, filepath.FromSlash(e.Dest))
		if err := secureMkdir(root, path.Dir(e.Dest)); err != nil {
			return err
		}
		// A file that appeared after preflight must not be replaced silently.
		if act == Installed {
			if info, err := os.Lstat(dst); err == nil {
				if info.Mode().IsRegular() && info.Size() == e.Size {
					if sum, err := fileSHA256(dst); err == nil && sum == e.SHA256 {
						continue
					}
				}
				if !force {
					return fmt.Errorf("bundle: %s appeared during import with different content", dst)
				}
			}
		}
		if err := moveInto(src, dst, act == Replaced || force); err != nil {
			return fmt.Errorf("bundle: install %s: %w", e.Dest, err)
		}
	}
	return nil
}

func installLinks(root string, m *Manifest, actions []Action, force bool) error {
	acts := make(map[string]string, len(actions))
	for _, a := range actions {
		if a.Entry.Type == TypeLink {
			acts[a.Entry.Dest] = a.Action
		}
	}
	index := entryIndex(m)
	for _, e := range m.Entries {
		if e.Type != TypeLink {
			continue
		}
		if acts[e.Dest] == Skipped {
			continue
		}
		target, err := resolveLink(index, e.Dest)
		if err != nil {
			return err
		}
		src := filepath.Join(root, filepath.FromSlash(target.Dest))
		dst := filepath.Join(root, filepath.FromSlash(e.Dest))
		if err := secureMkdir(root, path.Dir(e.Dest)); err != nil {
			return err
		}
		if info, err := os.Lstat(dst); err == nil {
			if info.Mode()&os.ModeSymlink != 0 {
				return fmt.Errorf("bundle: refusing to replace symlink %s", dst)
			}
			if info.Mode().IsRegular() && info.Size() == target.Size {
				if sum, err := fileSHA256(dst); err == nil && sum == target.SHA256 {
					continue
				}
			}
			if !force {
				return fmt.Errorf("bundle: %s appeared during import with different content", dst)
			}
		}
		if force {
			if err := os.Remove(dst); err != nil && !os.IsNotExist(err) {
				return err
			}
		}
		if err := os.Link(src, dst); err == nil {
			continue
		}
		if err := copyFile(src, dst); err != nil {
			return fmt.Errorf("bundle: link %s: %w", e.Dest, err)
		}
	}
	return nil
}

func moveInto(src, dst string, replace bool) error {
	var firstErr error
	if err := os.Rename(src, dst); err == nil {
		return nil
	} else {
		firstErr = err
	}
	// Windows refuses to rename over an existing file. The preflight already
	// established that replacing is allowed, so remove and retry.
	if replace {
		if err := os.Remove(dst); err != nil && !os.IsNotExist(err) {
			return err
		}
		return os.Rename(src, dst)
	}
	return firstErr
}

func copyFile(src, dst string) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	info, err := in.Stat()
	if err != nil {
		return err
	}
	out, err := os.OpenFile(dst, os.O_CREATE|os.O_EXCL|os.O_WRONLY, info.Mode().Perm())
	if err != nil {
		return err
	}
	_, err = io.Copy(out, in)
	closeErr := out.Close()
	if err != nil {
		return err
	}
	return closeErr
}

// sealPacks recreates the managed-runtime receipts from the verified files.
// The bundle carries the bytes, not a possibly stale receipt, so the manifest
// stays the single trust anchor.
func sealPacks(root string, m *Manifest) error {
	for _, p := range m.Packs {
		// The pack directory is inside the bundle root and must not be a
		// symlink, or sealing would write a receipt outside it.
		if err := secureMkdir(root, p.Dir); err != nil {
			return fmt.Errorf("bundle: pack %s: %w", p.Dir, err)
		}
		dir := filepath.Join(root, filepath.FromSlash(p.Dir))
		switch p.Kind {
		case "llama":
			if err := llamapack.Seal(dir, p.Target); err != nil {
				return fmt.Errorf("bundle: seal llama.cpp runtime %s: %w", p.Dir, err)
			}
		case "sdcpp":
			if err := sdcpppack.Seal(dir, p.Target); err != nil {
				return fmt.Errorf("bundle: seal stable-diffusion.cpp runtime %s: %w", p.Dir, err)
			}
		case "whisper":
			if err := whisperpack.Seal(dir, p.Target); err != nil {
				return fmt.Errorf("bundle: seal whisper.cpp runtime %s: %w", p.Dir, err)
			}
		case "mlx":
			meta := mlxpack.Meta{
				MLX: p.MLX.MLX, MlxCCommit: p.MLX.MlxCCommit,
				MlxCSource: p.MLX.MlxCSource, MlxCSHA256: p.MLX.MlxCSHA256,
			}
			if err := mlxpack.Seal(dir, meta); err != nil {
				return fmt.Errorf("bundle: seal MLX runtime %s: %w", p.Dir, err)
			}
		default:
			return fmt.Errorf("bundle: unknown pack kind %q", p.Kind)
		}
	}
	return nil
}

// prepareRoot resolves the destination root. An existing symlink is followed
// once to define the root; every path below it is then checked for symlinks.
func prepareRoot(dest string) (string, error) {
	abs, err := filepath.Abs(dest)
	if err != nil {
		return "", err
	}
	info, err := os.Lstat(abs)
	if os.IsNotExist(err) {
		return abs, nil
	}
	if err != nil {
		return "", err
	}
	if info.Mode()&os.ModeSymlink != 0 {
		real, err := filepath.EvalSymlinks(abs)
		if err != nil {
			return "", err
		}
		abs = real
		if info, err = os.Stat(abs); err != nil {
			return "", err
		}
	}
	if !info.IsDir() {
		return "", fmt.Errorf("bundle: destination %s is not a directory", abs)
	}
	return abs, nil
}

// secureMkdir creates rel (slash-separated, relative to root) one component at
// a time and refuses to pass through an existing symlink.
func secureMkdir(root, rel string) error {
	if rel == "" || rel == "." {
		return nil
	}
	cur := root
	for _, part := range strings.Split(rel, "/") {
		if part == "" || part == "." {
			continue
		}
		cur = filepath.Join(cur, part)
		info, err := os.Lstat(cur)
		if err == nil {
			if info.Mode()&os.ModeSymlink != 0 {
				return fmt.Errorf("bundle: refusing to write through symlink %s", cur)
			}
			if !info.IsDir() {
				return fmt.Errorf("bundle: %s exists and is not a directory", cur)
			}
			continue
		}
		if !os.IsNotExist(err) {
			return err
		}
		if err := os.Mkdir(cur, 0o755); err != nil {
			return err
		}
	}
	return nil
}

// nextCommand is the operator's next step after a successful import. Running
// from the bundle root lets runtime.library: auto find lib/<version>/<target>.
func nextCommand(root, configDest string) string {
	cmd := "tingly-infer validate --config " + shellQuote(configDest)
	if wd, err := os.Getwd(); err != nil || wd != root {
		cmd = "cd " + shellQuote(root) + " && " + cmd
	}
	return cmd
}

func shellQuote(s string) string {
	safe := s != ""
	for _, r := range s {
		if !(r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' || strings.ContainsRune("._-/=,:@+", r)) {
			safe = false
			break
		}
	}
	if safe {
		return s
	}
	return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'"
}
