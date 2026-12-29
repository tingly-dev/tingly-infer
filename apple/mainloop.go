package apple

// Main runs fn and returns its result. On macOS, when it is called from the
// process main thread, it also services the main thread's run loop (and with
// it the main dispatch queue) until fn returns, while fn runs on another
// goroutine.
//
// AVSpeechSynthesizer delivers its PCM buffers and its didFinish delegate
// event on the main thread (measured on macOS 27.3). A Go program's main
// thread is otherwise parked inside the Go runtime, so speech synthesis from
// any other goroutine would never complete. A program that synthesizes speech
// off the main goroutine therefore wires its entry point like this:
//
//	func init() { runtime.LockOSThread() } // keep main on the main thread
//
//	func main() { os.Exit(apple.Main(run)) }
//
// and a test package uses `func TestMain(m *testing.M) { os.Exit(apple.Main(m.Run)) }`
// with the same init. SpeechEngine.Synthesize called on the main thread
// itself pumps the run loop and needs no Main. Without either, Synthesize
// fails at once with ErrUnavailable instead of waiting for its timeout.
//
// Call Main once, from the main goroutine. Called from any other thread, while
// another Main is already running, or on any other platform, it simply runs
// fn on the caller's goroutine.
func Main(fn func() int) int {
	return runMain(fn)
}
