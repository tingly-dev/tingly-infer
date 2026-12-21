//go:build amd64 && (linux || darwin)

#include "textflag.h"

#define STACK_SIZE 320
#define ARG_PTR   304

// fullCallABI0 is the C entry point whisperCallSysV. full_sysv_amd64.go calls
// it through runtime.cgocall, which enters on the system stack with the System
// V C ABI.
GLOBL ·fullCallABI0(SB), NOPTR|RODATA, $8
DATA ·fullCallABI0(SB)/8, $whisperCallSysV(SB)

// whisperCallSysV calls whisper_full(ctx, *params, samples, n). On amd64
// System V a 304-byte struct argument is passed by value on the stack, which
// exceeds purego's stack-argument limit; this trampoline builds that frame
// directly. DI points at a fullCall (see full.go).
TEXT whisperCallSysV(SB), NOSPLIT, $STACK_SIZE
	MOVQ DI, ARG_PTR(SP) // keep the argument block to write the result back
	MOVQ 0(DI), R10      // fn
	MOVQ 16(DI), R11     // params
	MOVQ 24(DI), SI      // samples
	MOVL 32(DI), DX      // n
	MOVQ 8(DI), DI       // ctx

	// Copy the params struct verbatim into the outgoing stack frame.
	MOVQ 0(R11), AX
	MOVQ AX, 0(SP)
	MOVQ 8(R11), AX
	MOVQ AX, 8(SP)
	MOVQ 16(R11), AX
	MOVQ AX, 16(SP)
	MOVQ 24(R11), AX
	MOVQ AX, 24(SP)
	MOVQ 32(R11), AX
	MOVQ AX, 32(SP)
	MOVQ 40(R11), AX
	MOVQ AX, 40(SP)
	MOVQ 48(R11), AX
	MOVQ AX, 48(SP)
	MOVQ 56(R11), AX
	MOVQ AX, 56(SP)
	MOVQ 64(R11), AX
	MOVQ AX, 64(SP)
	MOVQ 72(R11), AX
	MOVQ AX, 72(SP)
	MOVQ 80(R11), AX
	MOVQ AX, 80(SP)
	MOVQ 88(R11), AX
	MOVQ AX, 88(SP)
	MOVQ 96(R11), AX
	MOVQ AX, 96(SP)
	MOVQ 104(R11), AX
	MOVQ AX, 104(SP)
	MOVQ 112(R11), AX
	MOVQ AX, 112(SP)
	MOVQ 120(R11), AX
	MOVQ AX, 120(SP)
	MOVQ 128(R11), AX
	MOVQ AX, 128(SP)
	MOVQ 136(R11), AX
	MOVQ AX, 136(SP)
	MOVQ 144(R11), AX
	MOVQ AX, 144(SP)
	MOVQ 152(R11), AX
	MOVQ AX, 152(SP)
	MOVQ 160(R11), AX
	MOVQ AX, 160(SP)
	MOVQ 168(R11), AX
	MOVQ AX, 168(SP)
	MOVQ 176(R11), AX
	MOVQ AX, 176(SP)
	MOVQ 184(R11), AX
	MOVQ AX, 184(SP)
	MOVQ 192(R11), AX
	MOVQ AX, 192(SP)
	MOVQ 200(R11), AX
	MOVQ AX, 200(SP)
	MOVQ 208(R11), AX
	MOVQ AX, 208(SP)
	MOVQ 216(R11), AX
	MOVQ AX, 216(SP)
	MOVQ 224(R11), AX
	MOVQ AX, 224(SP)
	MOVQ 232(R11), AX
	MOVQ AX, 232(SP)
	MOVQ 240(R11), AX
	MOVQ AX, 240(SP)
	MOVQ 248(R11), AX
	MOVQ AX, 248(SP)
	MOVQ 256(R11), AX
	MOVQ AX, 256(SP)
	MOVQ 264(R11), AX
	MOVQ AX, 264(SP)
	MOVQ 272(R11), AX
	MOVQ AX, 272(SP)
	MOVQ 280(R11), AX
	MOVQ AX, 280(SP)
	MOVQ 288(R11), AX
	MOVQ AX, 288(SP)
	MOVQ 296(R11), AX
	MOVQ AX, 296(SP)
	XORL AX, AX          // no vector arguments in this non-variadic call
	CALL R10

	MOVQ ARG_PTR(SP), DI
	MOVL AX, 40(DI)      // rc
	RET
