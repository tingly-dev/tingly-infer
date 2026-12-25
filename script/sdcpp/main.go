// Install the pinned stable-diffusion.cpp release without executing target
// binaries. The manifest and installer live in internal/sdcpppack behind the
// public setup package, shared with the CLI and embedding apps.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"os"
	"strings"

	"github.com/tingly-dev/tingly-infer/internal/installpack"
	"github.com/tingly-dev/tingly-infer/setup"
)

func main() {
	check := flag.Bool("check", false, "verify the installed runtime without downloading")
	noRepair := flag.Bool("no-repair", false, "leave a damaged installed runtime in place instead of moving it aside and reinstalling")
	flag.Parse()
	if flag.NArg() != 1 {
		log.Fatal("use task sdcpp:fetch")
	}
	target := flag.Arg(0)
	parts := strings.Split(target, "-")
	if len(parts) != 3 {
		log.Fatalf("target %q is not os-arch-profile", target)
	}
	rt, err := setup.PlanRuntime(setup.RuntimeSDCPP, setup.Host{GOOS: parts[0], GOARCH: parts[1], Profile: parts[2]})
	if err != nil {
		log.Fatal(err)
	}
	if *check {
		if setup.CheckRuntime(rt, setup.Options{Dir: "."}).State != setup.StatePresent {
			os.Exit(1)
		}
		return
	}
	if !rt.Supported {
		log.Fatal(rt.Reason)
	}
	repair, err := installpack.RepairEnabled(*noRepair, "SDCPP_NO_REPAIR")
	if err != nil {
		log.Fatal(err)
	}
	res, err := setup.EnsureRuntime(context.Background(), rt, setup.Options{
		Dir: ".", NoRepair: !repair,
		Progress: func(ev setup.Event) {
			switch ev.Action {
			case setup.ActionStart:
				fmt.Printf("Downloading %s (%d MiB)\n", ev.Name, ev.Total>>20)
			case setup.ActionCached:
				fmt.Println("Using verified archive:", ev.Dest)
			}
		},
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("stable-diffusion.cpp ready:", res.Dir)
}
