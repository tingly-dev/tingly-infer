// Command notices regenerates the third-party notices from
// internal/notices/components.json.
//
// From the repository root:
//
//	go run ./script/notices          # report stale files, exit 1 if any
//	go run ./script/notices -write   # rewrite THIRD_PARTY_NOTICES.md and both READMEs
//
// The data file is the source of truth; this command only renders it. The
// notices package test fails when a generated file drifts, so CI catches an
// edit that skips regeneration.
package main

import (
	"errors"
	"flag"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"

	"github.com/tingly-dev/tingly-infer/internal/notices"
)

const noticeFile = "THIRD_PARTY_NOTICES.md"

func main() {
	write := flag.Bool("write", false, "rewrite the generated Markdown files")
	flag.Parse()
	if flag.NArg() > 0 {
		fmt.Fprintln(os.Stderr, "notices: unexpected arguments; use -write")
		os.Exit(1)
	}
	if err := run(*write); err != nil {
		fmt.Fprintln(os.Stderr, "notices:", err)
		os.Exit(1)
	}
}

func run(write bool) error {
	doc, err := notices.Load()
	if err != nil {
		return err
	}
	root, err := repoRoot()
	if err != nil {
		return err
	}
	english, err := doc.Section("en")
	if err != nil {
		return err
	}
	chinese, err := doc.Section("zh")
	if err != nil {
		return err
	}
	targets := []struct {
		path    string
		body    string
		markers bool
	}{
		{path: noticeFile, body: doc.Markdown()},
		{path: "README.md", body: english, markers: true},
		{path: "README.zh-CN.md", body: chinese, markers: true},
	}

	var stale []string
	for _, target := range targets {
		path := filepath.Join(root, target.path)
		current, err := os.ReadFile(path)
		if err != nil && !(errors.Is(err, fs.ErrNotExist) && !target.markers) {
			return err
		}
		next := target.body
		if target.markers {
			next, err = notices.ReplaceSection(string(current), target.body)
			if err != nil {
				return fmt.Errorf("%s: %w", target.path, err)
			}
		}
		if string(current) == next {
			fmt.Printf("%s: up to date\n", target.path)
			continue
		}
		if !write {
			stale = append(stale, target.path)
			continue
		}
		if err := os.WriteFile(path, []byte(next), 0o644); err != nil {
			return err
		}
		fmt.Printf("%s: updated\n", target.path)
	}
	if len(stale) > 0 {
		return fmt.Errorf("stale: %v (run with -write)", stale)
	}
	return nil
}

// repoRoot walks up from the working directory to the module root.
func repoRoot() (string, error) {
	dir, err := os.Getwd()
	if err != nil {
		return "", err
	}
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir, nil
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return "", errors.New("cannot find the repository root (go.mod)")
		}
		dir = parent
	}
}
