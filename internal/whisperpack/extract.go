package whisperpack

import (
	"archive/tar"
	"archive/zip"
	"compress/gzip"
	"fmt"
	"io"
	"os"
	"path"
	"path/filepath"
	"strings"
)

// runtimeFile keeps the shared libraries whisper needs and the upstream
// license. The release also carries whisper-cli, the parakeet tools and test
// binaries, which the installer never needs.
func runtimeFile(name, target string) bool {
	n := strings.ToLower(name)
	if n == "license" || strings.HasPrefix(n, "license.") {
		return true
	}
	if strings.HasPrefix(target, "windows-") {
		return n == "whisper.dll" || (strings.HasPrefix(n, "ggml") && strings.HasSuffix(n, ".dll"))
	}
	if !strings.HasPrefix(n, "libwhisper.") && !strings.HasPrefix(n, "libggml") {
		return false
	}
	return strings.HasSuffix(n, ".so") || strings.Contains(n, ".so.") ||
		strings.HasSuffix(n, ".dylib") || strings.Contains(n, ".dylib.")
}

func validName(name string) bool {
	return name != "" && name != "." && name != ".." && filepath.IsLocal(name) && !strings.ContainsAny(name, "/\\:")
}

func writeFile(dir, name string, r io.Reader) error {
	if !validName(name) {
		return fmt.Errorf("invalid filename %q", name)
	}
	f, err := os.OpenFile(filepath.Join(dir, name), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0644)
	if err != nil {
		return err
	}
	_, err = io.Copy(f, r)
	closeErr := f.Close()
	if err != nil {
		return err
	}
	return closeErr
}

// extract unpacks the shared libraries of a release archive into dir. Unlike
// the llama.cpp installer it recreates symlinks instead of copying their
// targets: ggml is loaded by SONAME, and a second regular copy of libggml.so
// would be a second ggml instance with its own backend registry.
func extract(archive, dir, target string) error {
	switch {
	case strings.HasSuffix(archive, ".tar.gz"):
		return extractTarGz(archive, dir, target)
	case strings.HasSuffix(archive, ".zip"):
		return extractZip(archive, dir, target)
	default:
		return fmt.Errorf("unsupported archive %s", filepath.Base(archive))
	}
}

// linkSet collects regular files and symlinks, then validates the symlink
// chains after the whole archive has been read.
type linkSet struct {
	dir     string
	target  string
	written map[string]bool
	links   map[string]string
}

func newLinkSet(dir, target string) *linkSet {
	return &linkSet{dir: dir, target: target, written: map[string]bool{}, links: map[string]string{}}
}

func (s *linkSet) addRegular(name string, r io.Reader) error {
	if s.written[name] || s.links[name] != "" {
		return fmt.Errorf("duplicate archive entry %q", name)
	}
	if err := writeFile(s.dir, name, r); err != nil {
		return err
	}
	s.written[name] = true
	return nil
}

func (s *linkSet) addLink(name, link string) error {
	link = path.Base(strings.ReplaceAll(strings.TrimSpace(link), "\\", "/"))
	if s.written[name] || s.links[name] != "" {
		return fmt.Errorf("duplicate archive entry %q", name)
	}
	s.links[name] = link
	return nil
}

// finish resolves chains such as libwhisper.so -> .so.1 -> .so.1.9.6 and makes
// sure every link ends at a file this archive provided.
func (s *linkSet) finish() error {
	for name, target := range s.links {
		final := target
		for hops := 0; s.links[final] != ""; hops++ {
			if hops >= len(s.links) {
				return fmt.Errorf("cyclic symlink %s", name)
			}
			final = s.links[final]
		}
		if !validName(final) || !s.written[final] {
			return fmt.Errorf("invalid symlink %s -> %s", name, target)
		}
		if err := os.Symlink(target, filepath.Join(s.dir, name)); err != nil {
			return err
		}
	}
	return nil
}

func extractTarGz(archive, dir, target string) error {
	f, err := os.Open(archive)
	if err != nil {
		return err
	}
	defer f.Close()
	zr, err := gzip.NewReader(f)
	if err != nil {
		return err
	}
	defer zr.Close()
	set := newLinkSet(dir, target)
	tr := tar.NewReader(zr)
	for {
		h, err := tr.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			return err
		}
		name := path.Base(strings.ReplaceAll(h.Name, "\\", "/"))
		if !validName(name) || !runtimeFile(name, target) {
			continue
		}
		switch h.Typeflag {
		case tar.TypeReg:
			if err := set.addRegular(name, tr); err != nil {
				return err
			}
		case tar.TypeSymlink:
			if err := set.addLink(name, h.Linkname); err != nil {
				return err
			}
		case tar.TypeDir:
		default:
			return fmt.Errorf("unexpected archive entry type %d for %q", h.Typeflag, name)
		}
	}
	return set.finish()
}

func extractZip(archive, dir, target string) error {
	z, err := zip.OpenReader(archive)
	if err != nil {
		return err
	}
	defer z.Close()
	set := newLinkSet(dir, target)
	for _, entry := range z.File {
		name := path.Base(strings.ReplaceAll(entry.Name, "\\", "/"))
		if !validName(name) || !runtimeFile(name, target) {
			continue
		}
		switch {
		case entry.Mode()&os.ModeSymlink != 0:
			r, err := entry.Open()
			if err != nil {
				return err
			}
			// A zip symlink stores its target as the entry content.
			link, err := io.ReadAll(io.LimitReader(r, 4096))
			r.Close()
			if err != nil {
				return err
			}
			if err := set.addLink(name, string(link)); err != nil {
				return err
			}
		case entry.Mode().IsRegular():
			r, err := entry.Open()
			if err != nil {
				return err
			}
			err = set.addRegular(name, r)
			r.Close()
			if err != nil {
				return err
			}
		}
	}
	return set.finish()
}
