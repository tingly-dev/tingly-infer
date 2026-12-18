//go:build !linux && !darwin && !windows

package memory

import "errors"

type unsupportedProbe struct{}

// NewProbe returns a probe that reports the platform as unsupported.
func NewProbe() Probe { return unsupportedProbe{} }

func (unsupportedProbe) Read() (Reading, error) {
	return Reading{}, errors.New("memory pressure probe is not supported on this platform")
}
