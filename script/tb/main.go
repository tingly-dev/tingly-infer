// Command tb builds the experimental gateway against this checkout without
// modifying the gateway's imports, workspace, or embedded Infer snapshot.
package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
)

const (
	legacy  = "github.com/tingly-dev/tingly-box/infer"
	current = "github.com/tingly-dev/tingly-infer"
)

func main() {
	if len(os.Args) != 3 {
		fmt.Fprintln(os.Stderr, "usage: go run ./script/tb TB_DIR OUTPUT")
		os.Exit(2)
	}
	if err := build(os.Args[1], os.Args[2]); err != nil {
		fmt.Fprintln(os.Stderr, "tb:build:", err)
		os.Exit(1)
	}
}

func build(dir, out string) error {
	root, err := os.Getwd()
	if err != nil {
		return err
	}
	tb, err := filepath.Abs(dir)
	if err != nil {
		return err
	}
	// The go command resolves its working directory to the real path when
	// $PWD does not name it, so the go.work entries and the overlay key must
	// use real paths too. Otherwise a checkout under a symlink (every macOS
	// temp dir: /var -> /private/var) is "not one of the workspace modules"
	// and the overlay never applies.
	if root, err = filepath.EvalSymlinks(root); err != nil {
		return err
	}
	if tb, err = filepath.EvalSymlinks(tb); err != nil {
		return err
	}
	tmp, err := os.MkdirTemp("", "tingly-infer-tb-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)
	work := filepath.Join(tmp, "go.work")
	read := exec.Command("go", "work", "edit", "-json", filepath.Join(tb, "native.work"))
	read.Stderr = os.Stderr
	data, err := read.Output()
	if err != nil {
		return fmt.Errorf("check TB_DIR=%s and experiment/tingly-infer branch: %w", tb, err)
	}
	var ws struct {
		Go        string
		Use       []struct{ DiskPath string }
		Replace   []json.RawMessage
		Toolchain string
		Godebug   []json.RawMessage
	}
	if err = json.Unmarshal(data, &ws); err != nil {
		return err
	}
	if len(ws.Replace) > 0 || len(ws.Godebug) > 0 || ws.Toolchain != "" {
		return fmt.Errorf("unsupported native.work directives, update script/tb")
	}
	var buf bytes.Buffer
	fmt.Fprintf(&buf, "go %s\nuse (\n", ws.Go)
	for _, u := range ws.Use {
		path := filepath.Clean(u.DiskPath)
		if path == "infer" {
			continue
		}
		if !filepath.IsAbs(path) {
			path = filepath.Join(tb, path)
		}
		if real, err := filepath.EvalSymlinks(path); err == nil {
			path = real
		}
		fmt.Fprintln(&buf, strconv.Quote(path))
	}
	fmt.Fprintf(&buf, "%q\n)\n", root)
	if err = os.WriteFile(work, buf.Bytes(), 0600); err != nil {
		return err
	}
	sums, err := os.ReadFile(filepath.Join(tb, "native.work.sum"))
	if err != nil {
		return err
	}
	if err = os.WriteFile(work+".sum", sums, 0600); err != nil {
		return err
	}
	// Only the old TB branch needs this import overlay.
	src := filepath.Join(tb, "internal", "client", "native.go")
	b, err := os.ReadFile(src)
	if err != nil {
		return err
	}
	args := []string{"build", "-tags", "infer", "-ldflags=-s -w", "-o", filepath.Join(root, out)}
	if bytes.Contains(b, []byte(legacy)) {
		dst := filepath.Join(tmp, "native.go")
		if err = os.WriteFile(dst, bytes.ReplaceAll(b, []byte(legacy), []byte(current)), 0600); err != nil {
			return err
		}
		overlay := filepath.Join(tmp, "overlay.json")
		data, err = json.Marshal(map[string]map[string]string{"Replace": {src: dst}})
		if err != nil {
			return err
		}
		if err = os.WriteFile(overlay, data, 0600); err != nil {
			return err
		}
		args = append(args, "-overlay", overlay)
	} else if !bytes.Contains(b, []byte(current)) {
		return fmt.Errorf("unrecognized native client in %s", src)
	}
	cmd := exec.Command("go", append(args, "./cli/tingly-box")...)
	cmd.Dir = tb
	cmd.Env = append(os.Environ(), "GOWORK="+work, "CGO_ENABLED=1", "PWD="+tb)
	cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
	return cmd.Run()
}
