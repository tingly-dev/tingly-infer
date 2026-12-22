//go:build !darwin

// Command applesay is only available on macOS.
package main

import (
	"fmt"
	"os"
)

func main() {
	fmt.Fprintln(os.Stderr, "applesay: Apple speech synthesis requires macOS")
	os.Exit(2)
}
