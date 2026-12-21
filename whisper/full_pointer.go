//go:build !(amd64 && (linux || darwin))

package whisper

import (
	"unsafe"

	"github.com/ebitengine/purego"
)

// registerFull binds whisper_full through purego. These platforms pass an
// aggregate larger than 16 bytes by reference (AAPCS64, and Win64 for sizes
// other than 1/2/4/8), which is exactly what purego does for such structs.
func registerFull(n *native, h uintptr) error {
	addr, err := lookupSymbol(h, "whisper_full")
	if err != nil {
		return err
	}
	purego.RegisterFunc(&n.whisperFull, addr)
	return nil
}

func callFull(n *native, ctx uintptr, params fullParams, samples []float32) int32 {
	return n.whisperFull(ctx, params, unsafe.SliceData(samples), int32(len(samples)))
}
