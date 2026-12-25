// Install the pinned MLX runtime for macOS arm64 without cgo.
//
// The runtime is a pair of native libraries: libmlx.dylib plus mlx.metallib
// from the pinned mlx-metal wheel, and libmlxc.dylib built from the pinned
// mlx-c commit. The manifest and installer live in internal/mlxpack behind the
// public setup package, shared with the CLI and embedding apps. See assets.go
// and .design/mlx.md for the provisioning rules.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/tingly-dev/tingly-infer/internal/mlxpack"
	"github.com/tingly-dev/tingly-infer/setup"
)

func main() {
	check := flag.Bool("check", false, "verify the installed runtime, loading both libraries on macOS")
	pkg := flag.String("package", "", "build the pair and write the libmlxc release archive to this directory")
	verifyManifest := flag.Bool("verify-manifest", false, "download the pinned wheels and verify every size and SHA-256")
	printLib := flag.Bool("lib", false, "print the absolute install directory for this host")
	mlxc := flag.String("mlxc", "", "use an existing libmlxc.dylib built from the pinned mlx-c commit instead of building one")
	venv := flag.String("venv", "", "Python venv that already has mlx installed (build fallback)")
	flag.Parse()
	logf := func(format string, args ...any) { log.Printf(format, args...) }
	if *pkg != "" {
		if err := mlxpack.Package(*pkg, mlxpack.PackageOptions{MlxC: *mlxc, Venv: *venv, Logf: logf}); err != nil {
			log.Fatal(err)
		}
		return
	}
	target := flag.Arg(0)
	if target == "" {
		if *verifyManifest {
			target = "darwin-arm64"
		} else if runtime.GOOS == "darwin" && runtime.GOARCH == "arm64" {
			target = "darwin-arm64"
		} else {
			log.Fatalf("MLX libraries are provisioned for macOS arm64 only; this host is %s/%s", runtime.GOOS, runtime.GOARCH)
		}
	}
	parts := strings.Split(target, "-")
	if len(parts) != 2 {
		log.Fatalf("target %q is not os-arch", target)
	}
	rt, err := setup.PlanRuntime(setup.RuntimeMLX, setup.Host{GOOS: parts[0], GOARCH: parts[1]})
	if err != nil {
		log.Fatal(err)
	}
	if !rt.Supported {
		log.Fatal(rt.Reason)
	}
	if *printLib {
		abs, err := filepath.Abs(filepath.Join("lib", rt.RelDir))
		if err != nil {
			log.Fatal(err)
		}
		fmt.Println(abs)
		return
	}
	if *verifyManifest {
		if err := mlxpack.VerifyManifest(target, nil, logf); err != nil {
			log.Fatal(err)
		}
		return
	}
	if *check {
		version, err := mlxpack.InstalledVersion("lib", target)
		if err != nil {
			log.Fatal(err)
		}
		dir := filepath.Join("lib", rt.RelDir)
		if version != "" {
			fmt.Printf("mlx %s: %s (libmlxc reports %s; libmlx.dylib and mlx.metallib present)\n", rt.Version, dir, version)
		} else {
			fmt.Printf("mlx %s files verified in %s (dynamic load runs on macOS)\n", rt.Version, dir)
		}
		return
	}
	res, err := setup.EnsureRuntime(context.Background(), rt, setup.Options{
		Dir: ".", MLX: setup.MLXOptions{MlxC: *mlxc, Venv: *venv},
		Progress: func(ev setup.Event) {
			switch ev.Action {
			case setup.ActionStart:
				fmt.Printf("Downloading %s (%.1f MiB)\n", ev.Path, float64(ev.Total)/(1<<20))
			case setup.ActionCached:
				fmt.Println("Using verified archive:", ev.Dest)
			}
		},
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("MLX runtime ready:", res.Dir)
}
