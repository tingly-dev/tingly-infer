package whisper

import "unsafe"

// fullCall is the argument block shared with full_sysv_amd64.s, which reads
// these fields at fixed offsets. The SysV trampoline places params by value on
// the stack because purego cannot pass a struct that large there; the other
// platforms call whisper_full through purego.
type fullCall struct {
	fn      uintptr        // 0
	ctx     uintptr        // 8
	params  unsafe.Pointer // 16
	samples unsafe.Pointer // 24
	n       int32          // 32
	_       int32          // 36
	rc      int32          // 40
	_       int32          // 44
}
