// Package engines registers the backend implementations the parity harness can
// run. The self-owned llama binding is the only implementation; recorded
// baselines are handled by the harness itself.
package engines

import "github.com/tingly-dev/tingly-infer/internal/parity"

// Registry returns the engines available in this build.
func Registry() map[string]parity.Engine {
	return map[string]parity.Engine{
		"llamart": LlamaRT{},
	}
}
