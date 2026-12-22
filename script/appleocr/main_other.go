//go:build !darwin

// Command appleocr is only available on macOS.
package main

import (
	"fmt"
	"os"
)

func main() {
	fmt.Fprintln(os.Stderr, "appleocr: Apple Vision text recognition requires macOS")
	os.Exit(2)
}
