package main

import (
	"flag"
	"fmt"
	"os"

	"github.com/tingly-dev/tingly-infer/internal/bench"
)

func main() {
	input := flag.String("input", "", "candidate JSONL")
	baseline := flag.String("baseline", "", "optional reference JSONL")
	tolerance := flag.Float64("tolerance", 10, "allowed slowdown in percent")
	flag.Parse()
	if err := bench.Report(os.Stdout, *input, *baseline, *tolerance); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
