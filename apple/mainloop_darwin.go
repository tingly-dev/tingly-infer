//go:build darwin

package apple

import (
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/ebitengine/purego"
)

// mainServed is true while Main pumps the main thread's run loop.
var mainServed atomic.Bool

// mainAPI holds the few symbols Main and the main-thread check need. It is
// independent of the speech and Vision loaders so Main costs nothing more than
// CoreFoundation.
type mainAPI struct {
	pthreadMainNP       func() int32
	autoreleasePoolPush func() unsafe.Pointer
	autoreleasePoolPop  func(pool unsafe.Pointer)
	cfStringCreate      func(allocator uintptr, bytes *byte, encoding uint32) uintptr
	cfRunLoopRunInMode  func(mode uintptr, seconds float64, returnAfterSourceHandled bool) int32
	// mode is the default run loop mode name, created once per process.
	mode uintptr
}

var (
	mainOnce sync.Once
	mainImpl *mainAPI
	mainErr  error
)

// mainRunSlice bounds one main run loop pass, and therefore how long Main
// takes to return after fn does.
const mainRunSlice = 0.05

func loadMain() (*mainAPI, error) {
	mainOnce.Do(func() { mainImpl, mainErr = openMain() })
	return mainImpl, mainErr
}

func openMain() (*mainAPI, error) {
	if _, err := purego.Dlopen(coreFoundationPath, purego.RTLD_NOW|purego.RTLD_GLOBAL); err != nil {
		return nil, err
	}
	a := &mainAPI{}
	for _, entry := range []struct {
		dst  any
		name string
	}{
		{&a.pthreadMainNP, "pthread_main_np"},
		{&a.autoreleasePoolPush, "objc_autoreleasePoolPush"},
		{&a.autoreleasePoolPop, "objc_autoreleasePoolPop"},
		{&a.cfStringCreate, "CFStringCreateWithCString"},
		{&a.cfRunLoopRunInMode, "CFRunLoopRunInMode"},
	} {
		sym, err := purego.Dlsym(purego.RTLD_DEFAULT, entry.name)
		if err != nil {
			return nil, err
		}
		purego.RegisterFunc(entry.dst, sym)
	}
	b := append([]byte(cfRunLoopDefaultModeName), 0)
	a.mode = a.cfStringCreate(0, &b[0], cfStringEncodingUTF8)
	runtime.KeepAlive(b)
	if a.mode == 0 {
		return nil, fmt.Errorf("cannot create the default run loop mode")
	}
	return a, nil
}

// onMainThread reports whether the calling OS thread is the process main
// thread. The caller must have locked its goroutine to the thread for the
// answer to stay true.
func onMainThread() bool {
	a, err := loadMain()
	return err == nil && a.pthreadMainNP() == 1
}

// mainThreadServiced reports whether main-thread callbacks can be delivered
// to a caller on the current (locked) thread: either it is the main thread and
// pumps its own run loop, or Main is pumping the main run loop.
func mainThreadServiced() bool {
	return mainServed.Load() || onMainThread()
}

func runMain(fn func() int) int {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	a, err := loadMain()
	if err != nil || a.pthreadMainNP() != 1 || !mainServed.CompareAndSwap(false, true) {
		return fn()
	}
	defer mainServed.Store(false)
	done := make(chan int, 1)
	go func() { done <- fn() }()
	for {
		select {
		case code := <-done:
			return code
		default:
		}
		pool := a.autoreleasePoolPush()
		r := a.cfRunLoopRunInMode(a.mode, mainRunSlice, false)
		a.autoreleasePoolPop(pool)
		if r == cfRunLoopRunFinished {
			// No sources yet: sleep instead of spinning until AVFoundation
			// (or anything else) installs one.
			time.Sleep(5 * time.Millisecond)
		}
	}
}
