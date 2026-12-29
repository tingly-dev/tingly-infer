//go:build darwin

package apple

import (
	"os"
	"runtime"
	"testing"
)

// init keeps the main goroutine on the process main thread so TestMain can
// service it through Main: AVSpeechSynthesizer delivers buffers and didFinish
// there.
func init() { runtime.LockOSThread() }

func TestMain(m *testing.M) { os.Exit(Main(m.Run)) }

// TestMainServesMainThread proves the TestMain wiring: tests run off the main
// thread while Main pumps it, so speech synthesis can complete.
func TestMainServesMainThread(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if onMainThread() {
		t.Fatal("test goroutine runs on the main thread; Main did not move fn off it")
	}
	if !mainServed.Load() {
		t.Fatal("Main is not servicing the main thread; speech synthesis would never complete")
	}
	if !mainThreadServiced() {
		t.Fatal("mainThreadServiced is false while Main runs")
	}
}
