// Install the pinned llama.cpp release without executing target binaries.
package main

import (
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/installpack"
	"github.com/tingly-dev/tingly-infer/internal/llamapack"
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
	if *check {
		if _, ok := llamapack.AssetsFor(target); !ok || llamapack.Check(".", target) != nil {
			os.Exit(1)
		}
		return
	}
	repair, err := installpack.RepairEnabled(*noRepair, "LLAMA_NO_REPAIR")
	if err != nil {
		log.Fatal(err)
	}
	dir, err := llamapack.Install(target, llamapack.InstallOptions{NoRepair: !repair, Logf: logf})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("llama.cpp ready:", dir)
}
