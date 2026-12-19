package eval

import (
	"runtime"

	"github.com/tingly-dev/tingly-infer/internal/artifact"
)

// Hardware is the shared machine block recorded in a baseline fingerprint.
type Hardware = artifact.Hardware

// DetectHardware reports the host hardware through the shared artifact host
// probes (CPU model and RAM on Linux and macOS, logical core count on every
// platform). GPU is "none" unless the caller records a device name.
func DetectHardware(gpu string) Hardware { return artifact.DetectHardware(gpu) }

// OSName is the operating system and architecture recorded in fingerprints
// and reports.
func OSName() string {
	return runtime.GOOS + "/" + runtime.GOARCH
}
