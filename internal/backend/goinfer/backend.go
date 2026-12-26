package goinfer

import (
	"fmt"

	"github.com/townsendmerino/goinfer/decoder"
)

// CompiledBackends reports linked implementations, not hardware availability.
func CompiledBackends() []string { return decoder.CompiledBackends() }

func checkBackend(request string, window int, effective string, resident bool, capacity int) error {
	if request != effective || (request != "cpu" && !resident) {
		return fmt.Errorf("requested %s, got %s (resident=%t), refusing fallback", request, effective, resident)
	}
	if request != "cpu" && capacity > 0 && capacity < window {
		return fmt.Errorf("device capacity %d below requested context %d", capacity, window)
	}
	return nil
}
