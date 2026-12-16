// Command licenses generates THIRD_PARTY_LICENSES.txt, the third-party licence
// record shipped with tingly-infer.
//
// From the repository root:
//
//	go run ./script/licenses -write
//	go run ./script/licenses -check
//	go run ./script/licenses
//
// -write regenerates the file that release archives ship: a table of linked Go
// modules with per-module copyright, one copy of each licence type used, and the
// upstream NOTICE files. -check fails when the committed file is stale; CI, the
// container build and `go run ./script/check generated` run it. Its own exit
// status is 0 current, 1 stale or generation failure, 2 bad invocation (a
// `go run` caller sees non-zero for every failure), and callers relay the
// message instead of parsing it. With neither flag the freshly generated text
// is printed to stdout, which is useful when reviewing a dependency upgrade.
package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/tingly-dev/tingly-infer/internal/licenses"
)

func main() {
	write := flag.Bool("write", false, "rewrite THIRD_PARTY_LICENSES.txt at the repository root")
	check := flag.Bool("check", false, "fail when THIRD_PARTY_LICENSES.txt is stale")
	targets := flag.String("targets", "", "comma-separated os/arch targets (default: the release matrix)")
	flag.Parse()
	if flag.NArg() > 0 {
		fmt.Fprintf(os.Stderr, "licenses: unexpected argument %q\n", flag.Arg(0))
		os.Exit(2)
	}
	if *write && *check {
		fmt.Fprintln(os.Stderr, "licenses: choose -write or -check, not both")
		os.Exit(2)
	}
	root, err := repoRoot()
	if err != nil {
		fmt.Fprintln(os.Stderr, "licenses:", err)
		os.Exit(1)
	}
	ts, err := targetsFromFlag(*targets)
	if err != nil {
		fmt.Fprintln(os.Stderr, "licenses:", err)
		os.Exit(1)
	}
	switch {
	case *write:
		n, err := licenses.Write(root, ts)
		if err != nil {
			fmt.Fprintln(os.Stderr, "licenses:", err)
			os.Exit(1)
		}
		path := filepath.Join(root, licenses.FileName)
		size := int64(0)
		if info, err := os.Stat(path); err == nil {
			size = info.Size()
		}
		fmt.Printf("wrote %s (%d modules, %d bytes)\n", path, n, size)
	case *check:
		if err := licenses.Check(root, ts); err != nil {
			fmt.Fprintln(os.Stderr, "licenses:", err)
			os.Exit(1)
		}
		fmt.Printf("%s is current\n", licenses.FileName)
	default:
		data, err := licenses.Generate(root, ts)
		if err != nil {
			fmt.Fprintln(os.Stderr, "licenses:", err)
			os.Exit(1)
		}
		if _, err := os.Stdout.Write(data); err != nil {
			fmt.Fprintln(os.Stderr, "licenses:", err)
			os.Exit(1)
		}
	}
}

func targetsFromFlag(value string) ([]licenses.Target, error) {
	if strings.TrimSpace(value) == "" {
		return licenses.DefaultTargets, nil
	}
	return licenses.ParseTargets(strings.Split(value, ","))
}

// repoRoot walks up from the working directory. The generator is run from the
// repository, but `go run ./script/licenses` may be invoked from a subdirectory.
func repoRoot() (string, error) {
	dir, err := os.Getwd()
	if err != nil {
		return "", err
	}
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			if _, err := os.Stat(filepath.Join(dir, "cmd", "tingly-infer")); err == nil {
				return dir, nil
			}
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return "", fmt.Errorf("run from inside the tingly-infer repository")
		}
		dir = parent
	}
}
