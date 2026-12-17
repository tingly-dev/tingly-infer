package main

import (
	"io"
	"os"

	"github.com/tingly-dev/tingly-infer/internal/evalperf"
)

// runEvalPerf runs the local performance evaluation track. It lives in
// internal/evalperf so the quality evaluation framework under internal/eval
// stays independent.
func runEvalPerf(args []string, out io.Writer) error {
	if code := evalperf.Main(args, out, os.Stderr); code != 0 {
		return exitStatus(code)
	}
	return nil
}
