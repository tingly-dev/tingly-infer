// Install the pinned llama.cpp release without executing target binaries.
//
// The manifest and installer live in internal/llamapack behind the public
// setup package, so the CLI, this script and embedding apps install the same
// bytes.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/installpack"
	"github.com/tingly-dev/tingly-infer/internal/llamapack"
	"github.com/tingly-dev/tingly-infer/setup"
)

func main() {
	check := flag.Bool("check", false, "verify the installed runtime without downloading")
	noRepair := flag.Bool("no-repair", false, "leave a damaged installed runtime in place instead of moving it aside and reinstalling")
	verify := flag.Bool("verify-manifest", false, "HEAD every pinned release asset and compare it with the published metadata")
	flag.Parse()
	logf := func(format string, args ...any) { fmt.Printf(format+"\n", args...) }
	if *verify {
		if *check || flag.NArg() != 0 {
			log.Fatal("-verify-manifest takes no target and cannot be combined with -check")
		}
		if err := llamapack.VerifyManifest(&http.Client{Timeout: 2 * time.Minute}, logf); err != nil {
			log.Fatal(err)
		}
		return
	}
	if flag.NArg() != 1 {
		log.Fatal("use task llama:fetch")
	}
	target := flag.Arg(0)
	rt, err := planTarget(target)
	if err != nil {
		log.Fatal(err)
	}
	if *check {
		if st := setup.CheckRuntime(rt, setup.Options{Dir: "."}); st.State != setup.StatePresent {
			os.Exit(1)
		}
		return
	}
	repair, err := installpack.RepairEnabled(*noRepair, "LLAMA_NO_REPAIR")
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
	fmt.Println("llama.cpp ready:", res.Dir)
}

func planTarget(target string) (setup.RuntimePlan, error) {
	parts := strings.Split(target, "-")
	if len(parts) != 3 {
		return setup.RuntimePlan{}, fmt.Errorf("target %q is not os-arch-profile", target)
	}
	return setup.PlanRuntime(setup.RuntimeLlama, setup.Host{GOOS: parts[0], GOARCH: parts[1], Profile: parts[2]})
}
