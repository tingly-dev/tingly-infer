// Command llamagen generates the purego binding in llama/ from the pinned
// llama.cpp headers and the surface manifest.
//
// Usage:
//
//	go run ./script/llamagen -update   # after editing surface.yaml or the pin
//	go run ./script/llamagen -check    # CI: fail if the manifest is stale
//	go run ./script/llamagen           # regenerate bindings, require fresh manifest
package main

import (
	"flag"
	"fmt"
	"go/format"
	"os"
	"path/filepath"
)

func main() {
	manifestPath := flag.String("manifest", "llama/surface.yaml", "surface manifest")
	outPath := flag.String("out", "llama/bindings_gen.go", "generated Go file")
	update := flag.Bool("update", false, "rewrite the manifest's derived fields and the bindings")
	check := flag.Bool("check", false, "verify the manifest matches the headers without writing")
	pkg := flag.String("package", "llama", "package name of the generated file")
	flag.Parse()

	if err := run(*manifestPath, *outPath, *pkg, *update, *check); err != nil {
		fmt.Fprintln(os.Stderr, "llamagen:", err)
		os.Exit(1)
	}
}

func run(manifestPath, outPath, pkg string, update, check bool) error {
	m, err := loadManifest(manifestPath)
	if err != nil {
		return err
	}
	dir := filepath.Dir(manifestPath)
	fresh, p, err := compute(m, dir)
	if err != nil {
		return err
	}
	stale := !equalManifests(m, fresh)
	if check || (!update && stale) {
		if stale {
			return fmt.Errorf("manifest is stale: %s", diffManifests(m, fresh))
		}
		return nil
	}
	if update {
		if err := os.WriteFile(manifestPath, marshalManifest(fresh), 0o644); err != nil {
			return err
		}
	}
	src, err := generate(fresh, p, pkg)
	if err != nil {
		return err
	}
	// The golden test pins the raw generator output; the checked-in file is
	// gofmt'd so later `go fmt ./...` runs do not rewrite hundreds of lines.
	formatted, err := format.Source(src)
	if err != nil {
		return fmt.Errorf("format generated source: %w", err)
	}
	return os.WriteFile(outPath, formatted, 0o644)
}
