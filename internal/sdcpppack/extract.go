package sdcpppack

import (
	"archive/zip"
	"fmt"
	"io"
	"os"
	"path"
	"path/filepath"
	"strings"
)

// runtimeFile keeps native libraries, Metal resources and licenses. The
// release also carries sd-cli and sd-server, which the installer never needs.
func runtimeFile(name string) bool {
	n := strings.ToLower(name)
	return strings.HasSuffix(n, ".dll") || strings.HasSuffix(n, ".so") || strings.Contains(n, ".so.") ||
		strings.HasSuffix(n, ".dylib") || strings.HasSuffix(n, ".metal") || strings.HasSuffix(n, ".metallib") ||
		strings.HasPrefix(n, "license")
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

// extract unpacks the shared libraries of a release zip into dir. Unlike the
// llama.cpp installer it recreates symlinks instead of copying their targets:
// ggml is loaded by SONAME, and a second regular copy of libggml.so would be a
// second ggml instance with its own backend registry.
func extract(archive, dir string) error {
	z, err := zip.OpenReader(archive)
	if err != nil {
		return err
	}
	defer z.Close()
	links := map[string]string{}
	written := map[string]bool{}
	for _, entry := range z.File {
		name := path.Base(strings.ReplaceAll(entry.Name, "\\", "/"))
		if !validName(name) || !runtimeFile(name) {
			continue
		}
		if written[name] || links[name] != "" {
			return fmt.Errorf("duplicate archive entry %q", name)
		}
		switch {
		case entry.Mode()&os.ModeSymlink != 0:
			r, err := entry.Open()
			if err != nil {
				return err
			}
			// A zip symlink stores its target as the entry content.
			target, err := io.ReadAll(io.LimitReader(r, 4096))
			r.Close()
			if err != nil {
				return err
			}
			links[name] = path.Base(strings.ReplaceAll(strings.TrimSpace(string(target)), "\\", "/"))
		case entry.Mode().IsRegular():
			r, err := entry.Open()
			if err != nil {
				return err
			}
			err = writeFile(dir, name, r)
			r.Close()
			if err != nil {
				return err
			}
			written[name] = true
		}
	}
	// Resolve chains such as libggml.so -> .so.1 -> .so.1.0.0 and make sure
	// every link ends at a file this archive provided.
	for name, target := range links {
		final := target
		for hops := 0; links[final] != ""; hops++ {
			if hops >= len(links) {
				return fmt.Errorf("cyclic symlink %s", name)
			}
			final = links[final]
		}
		if !validName(final) || !runtimeFile(final) || !written[final] {
			return fmt.Errorf("invalid symlink %s -> %s", name, target)
		}
		if err := os.Symlink(target, filepath.Join(dir, name)); err != nil {
			return err
		}
	}
	return nil
}
