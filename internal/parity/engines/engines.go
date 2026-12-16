// Package engines registers the backend implementations the parity harness can
// run. A future binding plugs in by implementing parity.Engine and adding one
// entry here; suite files then select it by name.
package engines

import (
	"github.com/tingly-dev/tingly-infer/internal/backend/llamacpp"
	"github.com/tingly-dev/tingly-infer/internal/parity"
)

// Registry returns the engines available in this build.
func Registry() map[string]parity.Engine {
	return map[string]parity.Engine{
		"yzma":    llamacpp.ParityEngine{},
		"llamart": LlamaRT{},
	}
}
