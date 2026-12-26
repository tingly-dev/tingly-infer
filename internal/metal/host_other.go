//go:build !darwin

package metal

import "errors"

func PhysicalBytes() (uint64, error) { return 0, errors.New("automatic Metal offload requires macOS") }
