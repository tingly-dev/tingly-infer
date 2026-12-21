//go:build amd64 && (linux || darwin)

package whisper

import "unsafe"

// runtimeCgocall switches to the system stack before calling a C function, as
// purego does for every registered symbol. The trampoline below must not run
// on a goroutine stack because whisper_full can take seconds and never returns
// to Go in between.
//
//go:linkname runtimeCgocall runtime.cgocall
func runtimeCgocall(fn uintptr, arg unsafe.Pointer) int32

// fullCallABI0 holds the address of whisperCallSysV, assigned by the
// assembly's GLOBL/DATA pair.
var fullCallABI0 uintptr

// registerFull resolves whisper_full without registering it. On amd64 System V
// a 304-byte aggregate is passed by value on the stack, and purego refuses a
// function with that many stack slots.
func registerFull(n *native, h uintptr) error {
	addr, err := lookupSymbol(h, "whisper_full")
	if err != nil {
		return err
	}
	n.fullAddr = addr
	return nil
}

func callFull(n *native, ctx uintptr, params fullParams, samples []float32) int32 {
	arg := fullCall{
		fn:      n.fullAddr,
		ctx:     ctx,
		params:  unsafe.Pointer(&params),
		samples: unsafe.Pointer(unsafe.SliceData(samples)),
		n:       int32(len(samples)),
	}
	runtimeCgocall(fullCallABI0, unsafe.Pointer(&arg))
	return arg.rc
}
