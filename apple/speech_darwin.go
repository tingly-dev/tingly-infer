//go:build darwin

package apple

import (
	"context"
	"fmt"
	"math"
	"runtime"
	"sync"
	"time"
	"unsafe"

	"github.com/ebitengine/purego"
	"github.com/ebitengine/purego/objc"
)

const (
	avFoundationPath = "/System/Library/Frameworks/AVFoundation.framework/AVFoundation"

	// kCFStringEncodingUTF8 and the default run loop mode name. CoreFoundation
	// compares run loop modes by their string contents, so a freshly created
	// string is equivalent to the exported kCFRunLoopDefaultMode constant.
	cfStringEncodingUTF8     = 0x08000100
	cfRunLoopDefaultModeName = "kCFRunLoopDefaultMode"

	// AVAudioCommonFormat values that AVAudioPCMBuffer can expose.
	avAudioPCMFloat32 = 1
	avAudioPCMInt16   = 3
	avAudioPCMInt32   = 4

	// cfRunLoopRunFinished means the mode had no sources or timers. The loop
	// sleeps briefly instead of spinning while AVFoundation installs its
	// source.
	cfRunLoopRunFinished = 1

	// AVSpeechBoundaryImmediate stops the synthesizer as soon as possible.
	avSpeechBoundaryImmediate = int64(0)

	// AVSpeechSynthesisVoiceQuality and gender values.
	voiceQualityEnhanced = 2
	voiceQualityPremium  = 3
	voiceGenderMale      = 1
	voiceGenderFemale    = 2

	// speechRunSlice is how long one run loop pass blocks. The loop polls the
	// context and completion state between passes.
	speechRunSlice = 0.05
	// speechStopGrace lets AVFoundation deliver didCancel after a stop before
	// the native objects are released.
	speechStopGrace = 500 * time.Millisecond
	// maxSpeechBufferFrames rejects an implausible single callback buffer
	// before it is copied into Go memory.
	maxSpeechBufferFrames = 1 << 22
	// maxSpeechChannels bounds a callback buffer's channel count.
	maxSpeechChannels = 8
)

// speechAPI holds every loaded symbol and selector. Load once; it is read-only
// afterwards.
type speechAPI struct {
	autoreleasePoolPush func() unsafe.Pointer
	autoreleasePoolPop  func(pool unsafe.Pointer)
	cfStringCreate      func(allocator uintptr, bytes *byte, encoding uint32) uintptr
	cfRelease           func(ref uintptr)
	cfRunLoopGetCurrent func() uintptr
	cfRunLoopRunInMode  func(mode uintptr, seconds float64, returnAfterSourceHandled bool) int32
	cfRunLoopStop       func(loop uintptr)

	msgID     func(objc.ID, objc.SEL, ...any) objc.ID
	msgVoid   func(objc.ID, objc.SEL, ...any)
	msgBool   func(objc.ID, objc.SEL, ...any) bool
	msgInt    func(objc.ID, objc.SEL, ...any) int64
	msgUint   func(objc.ID, objc.SEL, ...any) uint64
	msgDouble func(objc.ID, objc.SEL) float64
	msgPtr    func(objc.ID, objc.SEL) unsafe.Pointer
	msgString func(objc.ID, objc.SEL) string

	clsSynth      objc.Class
	clsUtterance  objc.Class
	clsVoice      objc.Class
	clsString     objc.Class
	clsPCMBuffer  objc.Class
	delegateClass objc.Class

	selAlloc, selInit, selRelease, selInitWithString                         objc.SEL
	selIsKindOfClass                                                         objc.SEL
	selSetVoice, selSetRate, selSetPitch, selSetVolume                       objc.SEL
	selSetDelegate, selWrite, selStop                                        objc.SEL
	selResponds, selInstancesRespond                                         objc.SEL
	selVoiceWithIdentifier, selVoiceWithLanguage                             objc.SEL
	selSpeechVoices, selVoice                                                objc.SEL
	selIdentifier, selName, selLanguage                                      objc.SEL
	selQuality, selGender                                                    objc.SEL
	selFormat, selSampleRate, selChannelCount                                objc.SEL
	selCommonFormat, selIsInterleaved, selFrameLength                        objc.SEL
	selStride, selFloatChannelData, selInt16ChannelData, selInt32ChannelData objc.SEL
	selStringWithUTF8String, selUTF8String, selCount, selObjectAtIndex       objc.SEL
}

var (
	speechOnce sync.Once
	speechImpl *speechAPI
	speechErr  error
)

// speechCalls routes a delegate callback to the state of the utterance it
// concerns. The keys are Objective-C object pointers; the values are Go
// pointers and never cross into the framework.
var speechCalls sync.Map // speechCallKey -> *speechState

type speechCallKey struct {
	synth, utterance uintptr
}

var (
	speechDelegateOnce sync.Once
	speechDelegateID   objc.ID
	speechDelegateErr  error
)

const speechDelegateClassName = "TinglyInferAppleSpeechDelegate"

func loadSpeech() (*speechAPI, error) {
	speechOnce.Do(func() { speechImpl, speechErr = openSpeech() })
	return speechImpl, speechErr
}

func openSpeech() (*speechAPI, error) {
	for _, path := range []string{foundationPath, coreFoundationPath, avFoundationPath} {
		if _, err := purego.Dlopen(path, purego.RTLD_NOW|purego.RTLD_GLOBAL); err != nil {
			return nil, fmt.Errorf("%w: %s: %v (macOS 10.15 or later is required)", ErrUnavailable, path, err)
		}
	}
	a := &speechAPI{}
	lib := func(dst any, name string) error {
		sym, err := purego.Dlsym(purego.RTLD_DEFAULT, name)
		if err != nil {
			return fmt.Errorf("%w: symbol %s: %v", ErrUnavailable, name, err)
		}
		purego.RegisterFunc(dst, sym)
		return nil
	}
	for _, entry := range []struct {
		dst  any
		name string
	}{
		{&a.autoreleasePoolPush, "objc_autoreleasePoolPush"},
		{&a.autoreleasePoolPop, "objc_autoreleasePoolPop"},
		{&a.cfStringCreate, "CFStringCreateWithCString"},
		{&a.cfRelease, "CFRelease"},
		{&a.cfRunLoopGetCurrent, "CFRunLoopGetCurrent"},
		{&a.cfRunLoopRunInMode, "CFRunLoopRunInMode"},
		{&a.cfRunLoopStop, "CFRunLoopStop"},
		{&a.msgID, "objc_msgSend"},
		{&a.msgVoid, "objc_msgSend"},
		{&a.msgBool, "objc_msgSend"},
		{&a.msgInt, "objc_msgSend"},
		{&a.msgUint, "objc_msgSend"},
		{&a.msgDouble, "objc_msgSend"},
		{&a.msgPtr, "objc_msgSend"},
		{&a.msgString, "objc_msgSend"},
	} {
		if err := lib(entry.dst, entry.name); err != nil {
			return nil, err
		}
	}

	a.clsSynth = objc.GetClass("AVSpeechSynthesizer")
	a.clsUtterance = objc.GetClass("AVSpeechUtterance")
	a.clsVoice = objc.GetClass("AVSpeechSynthesisVoice")
	a.clsString = objc.GetClass("NSString")
	a.clsPCMBuffer = objc.GetClass("AVAudioPCMBuffer")
	for name, cls := range map[string]objc.Class{
		"AVSpeechSynthesizer":    a.clsSynth,
		"AVSpeechUtterance":      a.clsUtterance,
		"AVSpeechSynthesisVoice": a.clsVoice,
		"NSString":               a.clsString,
		"AVAudioPCMBuffer":       a.clsPCMBuffer,
	} {
		if cls == 0 {
			return nil, fmt.Errorf("%w: Objective-C class %s is missing", ErrUnavailable, name)
		}
	}

	for _, sel := range []struct {
		dst  *objc.SEL
		name string
	}{
		{&a.selAlloc, "alloc"},
		{&a.selInit, "init"},
		{&a.selRelease, "release"},
		{&a.selInitWithString, "initWithString:"},
		{&a.selIsKindOfClass, "isKindOfClass:"},
		{&a.selSetVoice, "setVoice:"},
		{&a.selSetRate, "setRate:"},
		{&a.selSetPitch, "setPitchMultiplier:"},
		{&a.selSetVolume, "setVolume:"},
		{&a.selSetDelegate, "setDelegate:"},
		{&a.selWrite, "writeUtterance:toBufferCallback:"},
		{&a.selStop, "stopSpeakingAtBoundary:"},
		{&a.selResponds, "respondsToSelector:"},
		{&a.selInstancesRespond, "instancesRespondToSelector:"},
		{&a.selVoiceWithIdentifier, "voiceWithIdentifier:"},
		{&a.selVoiceWithLanguage, "voiceWithLanguage:"},
		{&a.selSpeechVoices, "speechVoices"},
		{&a.selVoice, "voice"},
		{&a.selIdentifier, "identifier"},
		{&a.selName, "name"},
		{&a.selLanguage, "language"},
		{&a.selQuality, "quality"},
		{&a.selGender, "gender"},
		{&a.selFormat, "format"},
		{&a.selSampleRate, "sampleRate"},
		{&a.selChannelCount, "channelCount"},
		{&a.selCommonFormat, "commonFormat"},
		{&a.selIsInterleaved, "isInterleaved"},
		{&a.selFrameLength, "frameLength"},
		{&a.selStride, "stride"},
		{&a.selFloatChannelData, "floatChannelData"},
		{&a.selInt16ChannelData, "int16ChannelData"},
		{&a.selInt32ChannelData, "int32ChannelData"},
		{&a.selStringWithUTF8String, "stringWithUTF8String:"},
		{&a.selUTF8String, "UTF8String"},
		{&a.selCount, "count"},
		{&a.selObjectAtIndex, "objectAtIndex:"},
	} {
		*sel.dst = objc.RegisterName(sel.name)
	}
	// writeUtterance:toBufferCallback: arrived in macOS 10.15 alongside
	// Vision's text request. The class exists earlier but cannot buffer.
	if !a.msgBool(objc.ID(a.clsSynth), a.selInstancesRespond, a.selWrite) {
		return nil, fmt.Errorf("%w: AVSpeechSynthesizer writeUtterance:toBufferCallback: is missing (macOS 10.15 or later is required)", ErrUnavailable)
	}
	cls, err := registerSpeechDelegate()
	if err != nil {
		return nil, err
	}
	a.delegateClass = cls
	return a, nil
}

// registerSpeechDelegate creates an NSObject subclass that implements the two
// AVSpeechSynthesizerDelegate methods that end a written utterance. The
// protocol's other methods are optional, so only didFinish and didCancel are
// installed.
func registerSpeechDelegate() (objc.Class, error) {
	if cls := objc.GetClass(speechDelegateClassName); cls != 0 {
		return cls, nil
	}
	var protocols []*objc.Protocol
	if p := objc.GetProtocol("AVSpeechSynthesizerDelegate"); p != nil {
		protocols = append(protocols, p)
	}
	cls, err := objc.RegisterClass(speechDelegateClassName, objc.GetClass("NSObject"), protocols, nil, []objc.MethodDef{
		{Cmd: objc.RegisterName("speechSynthesizer:didFinishSpeechUtterance:"), Fn: speechDidFinish},
		{Cmd: objc.RegisterName("speechSynthesizer:didCancelSpeechUtterance:"), Fn: speechDidCancel},
	})
	if err != nil {
		return 0, fmt.Errorf("%w: cannot register speech delegate: %v", ErrUnavailable, err)
	}
	return cls, nil
}

// speechDidFinish and speechDidCancel are IMPs for the delegate methods. They
// run on whatever thread AVFoundation chose; the state is mutex protected and
// the run loop pass that owns it polls for completion.
func speechDidFinish(_ objc.ID, _ objc.SEL, synth, utterance objc.ID) {
	if v, ok := speechCalls.Load(speechCallKey{uintptr(synth), uintptr(utterance)}); ok {
		v.(*speechState).finishKind(speechFinishOK)
	}
}

func speechDidCancel(_ objc.ID, _ objc.SEL, synth, utterance objc.ID) {
	if v, ok := speechCalls.Load(speechCallKey{uintptr(synth), uintptr(utterance)}); ok {
		v.(*speechState).finishKind(speechFinishCancelled)
	}
}

// speechDelegate returns the process-wide delegate object. AVFoundation holds
// a delegate weakly, so this object is never released.
func speechDelegate(a *speechAPI) (objc.ID, error) {
	speechDelegateOnce.Do(func() {
		if a.delegateClass == 0 {
			speechDelegateErr = fmt.Errorf("%w: speech delegate class is missing", ErrUnavailable)
			return
		}
		id := a.msgID(a.msgID(objc.ID(a.delegateClass), a.selAlloc), a.selInit)
		if id == 0 {
			speechDelegateErr = fmt.Errorf("%w: cannot create speech delegate", ErrSynthesis)
			return
		}
		speechDelegateID = id
	})
	return speechDelegateID, speechDelegateErr
}

// speech is the AVFoundation-backed Synthesizer. Options are resolved again on
// each call so a voice removed after New fails clearly rather than silently
// using another one.
type speech struct {
	api *speechAPI
}

func newNativeSpeech(o SpeechOptions) (Synthesizer, error) {
	api, err := loadSpeech()
	if err != nil {
		return nil, err
	}
	s := &speech{api: api}
	// Voice resolution sends messages and creates autoreleased strings, so it
	// needs the same locked thread and pool as a synthesis call.
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	pool := api.autoreleasePoolPush()
	defer api.autoreleasePoolPop(pool)
	if _, err := s.voice(o); err != nil {
		return nil, err
	}
	return s, nil
}

// voice resolves the configured voice, or returns 0 for the system default.
// It must run on a locked OS thread inside an autorelease pool.
func (s *speech) voice(o SpeechOptions) (objc.ID, error) {
	a := s.api
	switch {
	case o.Voice != "":
		v := a.msgID(objc.ID(a.clsVoice), a.selVoiceWithIdentifier, a.nsString(o.Voice))
		if v == 0 {
			return 0, errInvalidParam("voice %q is not installed; list identifiers with SpeechEngine.Voices", o.Voice)
		}
		return v, nil
	case o.Language != "":
		v := a.msgID(objc.ID(a.clsVoice), a.selVoiceWithLanguage, a.nsString(o.Language))
		if v == 0 {
			return 0, errInvalidParam("language %q has no installed voice; list languages with SpeechEngine.Voices", o.Language)
		}
		return v, nil
	default:
		return 0, nil
	}
}

// Synthesize writes one utterance into PCM buffers and runs the current
// thread's run loop until AVFoundation reports the end through its delegate.
func (s *speech) Synthesize(ctx context.Context, text string, opts SpeechOptions) (SpeechResult, error) {
	if err := ctx.Err(); err != nil {
		return SpeechResult{}, err
	}
	a := s.api
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if !mainThreadServiced() {
		// AVFoundation delivers the buffers and didFinish to the main
		// thread; nobody would ever run them.
		return SpeechResult{}, fmt.Errorf("%w: %s", ErrUnavailable, speechMainThreadHint)
	}
	pool := a.autoreleasePoolPush()
	defer a.autoreleasePoolPop(pool)

	voice, err := s.voice(opts)
	if err != nil {
		return SpeechResult{}, err
	}

	synth := a.msgID(a.msgID(objc.ID(a.clsSynth), a.selAlloc), a.selInit)
	if synth == 0 {
		return SpeechResult{}, fmt.Errorf("%w: cannot create AVSpeechSynthesizer", ErrSynthesis)
	}
	defer a.msgVoid(synth, a.selRelease)
	if !a.msgBool(synth, a.selResponds, a.selWrite) {
		return SpeechResult{}, fmt.Errorf("%w: writeUtterance:toBufferCallback: is unavailable", ErrUnavailable)
	}
	delegate, err := speechDelegate(a)
	if err != nil {
		return SpeechResult{}, err
	}
	a.msgVoid(synth, a.selSetDelegate, delegate)

	nsText := a.nsString(text)
	if nsText == 0 {
		return SpeechResult{}, fmt.Errorf("%w: cannot encode utterance text", ErrSynthesis)
	}
	utterance := a.msgID(a.msgID(objc.ID(a.clsUtterance), a.selAlloc), a.selInitWithString, nsText)
	if utterance == 0 {
		return SpeechResult{}, fmt.Errorf("%w: cannot create AVSpeechUtterance", ErrSynthesis)
	}
	defer a.msgVoid(utterance, a.selRelease)
	a.msgVoid(utterance, a.selSetRate, opts.Rate)
	a.msgVoid(utterance, a.selSetPitch, opts.Pitch)
	a.msgVoid(utterance, a.selSetVolume, opts.Volume)
	if voice != 0 {
		a.msgVoid(utterance, a.selSetVoice, voice)
	}

	mode := a.cfString(cfRunLoopDefaultModeName)
	if mode == 0 {
		return SpeechResult{}, fmt.Errorf("%w: cannot create the default run loop mode", ErrSynthesis)
	}
	defer a.cfRelease(mode)

	state := &speechState{api: a, runLoop: a.cfRunLoopGetCurrent()}
	key := speechCallKey{uintptr(synth), uintptr(utterance)}
	speechCalls.Store(key, state)
	defer speechCalls.Delete(key)

	// NewBlock copies the closure onto the Objective-C heap; AVFoundation may
	// retain it past this call, so it is released only after the run loop ends.
	block := objc.NewBlock(func(_ objc.Block, buffer objc.ID) { state.onBuffer(buffer) })
	defer block.Release()
	a.msgVoid(synth, a.selWrite, utterance, block)

	var stopDeadline time.Time
	for {
		done, cancelled, stateErr := state.snapshot()
		if done {
			if stateErr != nil {
				// A format or copy failure leaves the synthesizer producing
				// audio nobody will use; stop it before releasing it.
				a.msgVoid(synth, a.selStop, avSpeechBoundaryImmediate)
				return SpeechResult{}, fmt.Errorf("%w: %v", ErrSynthesis, stateErr)
			}
			if cancelled {
				if err := ctx.Err(); err != nil {
					return SpeechResult{}, err
				}
				return SpeechResult{}, fmt.Errorf("%w: utterance was cancelled", ErrSynthesis)
			}
			break
		}
		if ctxErr := ctx.Err(); ctxErr != nil {
			if stopDeadline.IsZero() {
				// Stop producing audio so the synthesizer does not keep a
				// thread busy after the caller has gone.
				a.msgVoid(synth, a.selStop, avSpeechBoundaryImmediate)
				stopDeadline = time.Now().Add(speechStopGrace)
			} else if time.Now().After(stopDeadline) {
				// Mark the state finished so a late callback that races this
				// return is ignored instead of appending to the result.
				state.finishKind(speechFinishCancelled)
				return SpeechResult{}, fmt.Errorf("%w (%s)", ctxErr, state.progress())
			}
		}
		if a.cfRunLoopRunInMode(mode, speechRunSlice, false) == cfRunLoopRunFinished {
			time.Sleep(2 * time.Millisecond)
		}
	}

	sampleRate, channels, samples, stateErr := state.result()
	if stateErr != nil {
		return SpeechResult{}, fmt.Errorf("%w: %v", ErrSynthesis, stateErr)
	}
	if len(samples) == 0 || sampleRate <= 0 || channels <= 0 {
		return SpeechResult{}, fmt.Errorf("%w: AVSpeechSynthesizer produced no audio", ErrSynthesis)
	}
	return SpeechResult{
		SampleRate: sampleRate,
		Channels:   channels,
		Samples:    samples,
		Voice:      s.describeVoice(a.msgID(utterance, a.selVoice)),
	}, nil
}

// Voices lists installed voices. The list is a snapshot; a voice may be
// downloaded or removed afterwards.
func (s *speech) Voices(ctx context.Context) ([]Voice, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	a := s.api
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	pool := a.autoreleasePoolPush()
	defer a.autoreleasePoolPop(pool)

	arr := a.msgID(objc.ID(a.clsVoice), a.selSpeechVoices)
	if arr == 0 {
		return nil, fmt.Errorf("%w: AVSpeechSynthesisVoice.speechVoices is unavailable", ErrUnavailable)
	}
	n := a.msgUint(arr, a.selCount)
	out := make([]Voice, 0, n)
	for i := uint64(0); i < n; i++ {
		if i%64 == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		v := a.msgID(arr, a.selObjectAtIndex, i)
		if v == 0 {
			continue
		}
		out = append(out, s.describeVoice(v))
	}
	return out, nil
}

// describeVoice copies one AVSpeechSynthesisVoice into Go values. Sending to
// nil is safe in Objective-C, but a nil voice has no identifier.
func (s *speech) describeVoice(v objc.ID) Voice {
	if v == 0 {
		return Voice{}
	}
	a := s.api
	quality := "default"
	switch a.msgInt(v, a.selQuality) {
	case voiceQualityEnhanced:
		quality = "enhanced"
	case voiceQualityPremium:
		quality = "premium"
	}
	gender := "unspecified"
	switch a.msgInt(v, a.selGender) {
	case voiceGenderMale:
		gender = "male"
	case voiceGenderFemale:
		gender = "female"
	}
	return Voice{
		Identifier: a.goString(a.msgID(v, a.selIdentifier)),
		Name:       a.goString(a.msgID(v, a.selName)),
		Language:   a.goString(a.msgID(v, a.selLanguage)),
		Quality:    quality,
		Gender:     gender,
	}
}

// speechMainThreadHint explains the main-thread requirement in errors.
const speechMainThreadHint = "AVSpeechSynthesizer delivers audio and completion on the main thread, " +
	"which this process does not service: call Synthesize on the main thread, " +
	"or run the program (or TestMain) through apple.Main with runtime.LockOSThread in an init function"

// speechState collects buffers and completion for one synthesis call. The
// buffer callback and the delegate can run on different threads.
type speechState struct {
	api *speechAPI
	// runLoop is the synthesis thread's run loop. Delegate callbacks may run
	// on another thread, and CFRunLoopStop must only touch this one.
	runLoop uintptr

	mu         sync.Mutex
	formatSet  bool
	sampleRate int
	channels   int
	common     int64
	samples    []int16
	err        error
	// buffers and emptyBuffers count callbacks for timeout diagnostics.
	buffers      int
	emptyBuffers int
	done         bool
	cancelled    bool
}

type speechFinish int

const (
	speechFinishOK speechFinish = iota
	speechFinishCancelled
)

func (st *speechState) finishKind(kind speechFinish) {
	st.mu.Lock()
	if !st.done {
		st.done = true
		if kind == speechFinishCancelled {
			st.cancelled = true
		}
	}
	st.mu.Unlock()
	st.wake()
}

func (st *speechState) snapshot() (done, cancelled bool, err error) {
	st.mu.Lock()
	defer st.mu.Unlock()
	return st.done, st.cancelled, st.err
}

// progress describes what arrived so far, for a timeout error: no buffers at
// all points at callback delivery, buffers without didFinish at the end
// signal.
func (st *speechState) progress() string {
	st.mu.Lock()
	defer st.mu.Unlock()
	frames := 0
	if st.channels > 0 {
		frames = len(st.samples) / st.channels
	}
	return fmt.Sprintf("received %d audio buffers (%d frames) and %d empty buffers, no didFinish", st.buffers, frames, st.emptyBuffers)
}

func (st *speechState) result() (sampleRate, channels int, samples []int16, err error) {
	st.mu.Lock()
	defer st.mu.Unlock()
	return st.sampleRate, st.channels, st.samples, st.err
}

// onBuffer copies one AVAudioPCMBuffer. A nil or empty buffer is not the end
// of the utterance: AVFoundation uses empty buffers at internal chunk
// boundaries, and only the delegate's didFinish marks completion.
func (st *speechState) onBuffer(buffer objc.ID) {
	if buffer == 0 {
		return
	}
	var failed bool
	func() {
		st.mu.Lock()
		defer st.mu.Unlock()
		if st.done || st.err != nil {
			return
		}
		if err := st.appendLocked(buffer); err != nil {
			st.err = err
			st.done = true
			failed = true
		}
	}()
	if failed {
		st.wake()
	}
}

func (st *speechState) appendLocked(buffer objc.ID) error {
	a := st.api
	if !a.msgBool(buffer, a.selIsKindOfClass, objc.ID(a.clsPCMBuffer)) {
		return fmt.Errorf("callback buffer is not an AVAudioPCMBuffer")
	}
	frames := int(a.msgUint(buffer, a.selFrameLength))
	if frames == 0 {
		st.emptyBuffers++
		return nil
	}
	st.buffers++
	if frames > maxSpeechBufferFrames {
		return fmt.Errorf("buffer has %d frames", frames)
	}
	format, err := st.formatLocked(buffer)
	if err != nil {
		return err
	}
	channels := st.channels
	interleaved := a.msgBool(format, a.selIsInterleaved)
	stride := int(a.msgUint(buffer, a.selStride))
	if stride < 1 {
		if interleaved {
			stride = channels
		} else {
			stride = 1
		}
	}
	// AVAudioPCMBuffer documents a stride of exactly 1 for deinterleaved data
	// and exactly the channel count for interleaved data. Refusing anything
	// else keeps the unsafe.Slice bounds below tied to the real allocation.
	if interleaved && stride != channels {
		return fmt.Errorf("interleaved buffer has stride %d for %d channels", stride, channels)
	}
	if !interleaved && stride != 1 {
		return fmt.Errorf("deinterleaved buffer has stride %d", stride)
	}
	total := frames * channels
	if total <= 0 || total > maxSpeechBufferFrames*maxSpeechChannels {
		return fmt.Errorf("buffer has %d frames and %d channels", frames, channels)
	}
	if cap(st.samples)-len(st.samples) < total {
		// Grow geometrically: allocating exactly len+total on every callback
		// copied the whole accumulated utterance each time (quadratic for
		// long text or many AVFoundation chunks).
		newCap := max(2*cap(st.samples), len(st.samples)+total)
		grown := make([]int16, len(st.samples), newCap)
		copy(grown, st.samples)
		st.samples = grown
	}
	// Interleaved buffers store every channel in one buffer: only the first
	// channel-data pointer is meaningful, and frame f channel ch lives at
	// f*channels + ch. Deinterleaved buffers have one pointer per channel and
	// stride 1. Reading channels via ptrs[ch][frame*stride] for interleaved
	// data repeated channel 0 and could read past a single pointer.
	switch st.common {
	case avAudioPCMFloat32:
		base := a.msgPtr(buffer, a.selFloatChannelData)
		if base == nil {
			return fmt.Errorf("float channel data is nil")
		}
		if interleaved {
			p0 := (*unsafe.Pointer)(base)
			if *p0 == nil {
				return fmt.Errorf("float channel 0 is nil")
			}
			arr := unsafe.Slice((*float32)(*p0), total)
			for idx := 0; idx < total; idx++ {
				st.samples = append(st.samples, floatToPCM16(arr[idx]))
			}
		} else {
			ptrs := unsafe.Slice((**float32)(base), channels)
			data := make([][]float32, channels)
			for ch := range data {
				if ptrs[ch] == nil {
					return fmt.Errorf("float channel %d is nil", ch)
				}
				data[ch] = unsafe.Slice(ptrs[ch], frames)
			}
			for frame := 0; frame < frames; frame++ {
				for ch := 0; ch < channels; ch++ {
					st.samples = append(st.samples, floatToPCM16(data[ch][frame]))
				}
			}
		}
	case avAudioPCMInt16:
		base := a.msgPtr(buffer, a.selInt16ChannelData)
		if base == nil {
			return fmt.Errorf("int16 channel data is nil")
		}
		if interleaved {
			p0 := (*unsafe.Pointer)(base)
			if *p0 == nil {
				return fmt.Errorf("int16 channel 0 is nil")
			}
			arr := unsafe.Slice((*int16)(*p0), total)
			st.samples = append(st.samples, arr...)
		} else {
			ptrs := unsafe.Slice((**int16)(base), channels)
			data := make([][]int16, channels)
			for ch := range data {
				if ptrs[ch] == nil {
					return fmt.Errorf("int16 channel %d is nil", ch)
				}
				data[ch] = unsafe.Slice(ptrs[ch], frames)
			}
			for frame := 0; frame < frames; frame++ {
				for ch := 0; ch < channels; ch++ {
					st.samples = append(st.samples, data[ch][frame])
				}
			}
		}
	case avAudioPCMInt32:
		base := a.msgPtr(buffer, a.selInt32ChannelData)
		if base == nil {
			return fmt.Errorf("int32 channel data is nil")
		}
		if interleaved {
			p0 := (*unsafe.Pointer)(base)
			if *p0 == nil {
				return fmt.Errorf("int32 channel 0 is nil")
			}
			arr := unsafe.Slice((*int32)(*p0), total)
			for idx := 0; idx < total; idx++ {
				st.samples = append(st.samples, int16(arr[idx]>>16))
			}
		} else {
			ptrs := unsafe.Slice((**int32)(base), channels)
			data := make([][]int32, channels)
			for ch := range data {
				if ptrs[ch] == nil {
					return fmt.Errorf("int32 channel %d is nil", ch)
				}
				data[ch] = unsafe.Slice(ptrs[ch], frames)
			}
			for frame := 0; frame < frames; frame++ {
				for ch := 0; ch < channels; ch++ {
					st.samples = append(st.samples, int16(data[ch][frame]>>16))
				}
			}
		}
	default:
		return fmt.Errorf("unsupported audio sample format %d", st.common)
	}
	return nil
}

// formatLocked reads the buffer's audio format once and enforces that every
// later buffer agrees with it.
func (st *speechState) formatLocked(buffer objc.ID) (objc.ID, error) {
	a := st.api
	format := a.msgID(buffer, a.selFormat)
	if format == 0 {
		return 0, fmt.Errorf("audio buffer has no format")
	}
	sampleRate := int(math.Round(a.msgDouble(format, a.selSampleRate)))
	channels := int(a.msgUint(format, a.selChannelCount))
	common := a.msgInt(format, a.selCommonFormat)
	if sampleRate < 1000 || sampleRate > 768000 {
		return 0, fmt.Errorf("audio sample rate %d is implausible", sampleRate)
	}
	if channels < 1 || channels > maxSpeechChannels {
		return 0, fmt.Errorf("audio channel count %d is implausible", channels)
	}
	switch common {
	case avAudioPCMFloat32, avAudioPCMInt16, avAudioPCMInt32:
	default:
		return 0, fmt.Errorf("unsupported audio sample format %d", common)
	}
	if !st.formatSet {
		st.formatSet = true
		st.sampleRate = sampleRate
		st.channels = channels
		st.common = common
		return format, nil
	}
	if sampleRate != st.sampleRate || channels != st.channels || common != st.common {
		return 0, fmt.Errorf("audio format changed from %d Hz/%d ch/format %d to %d Hz/%d ch/format %d",
			st.sampleRate, st.channels, st.common, sampleRate, channels, common)
	}
	return format, nil
}

// wake stops the run loop owned by this synthesis call so the polling loop
// rechecks the state immediately. When the callback is on another thread it
// must not stop that thread's run loop (which may belong to the host); the
// 50 ms poll covers that case.
func (st *speechState) wake() {
	if st.runLoop != 0 && st.api.cfRunLoopGetCurrent() == st.runLoop {
		st.api.cfRunLoopStop(st.runLoop)
	}
}

// cfString creates a CoreFoundation string. The caller releases it.
func (a *speechAPI) cfString(s string) uintptr {
	b := append([]byte(s), 0)
	ref := a.cfStringCreate(0, &b[0], cfStringEncodingUTF8)
	runtime.KeepAlive(b)
	return ref
}

// nsString builds an autoreleased NSString. The caller must be inside an
// autorelease pool.
func (a *speechAPI) nsString(s string) objc.ID {
	return a.msgID(objc.ID(a.clsString), a.selStringWithUTF8String, s)
}

// goString copies an NSString into Go memory.
func (a *speechAPI) goString(obj objc.ID) string {
	if obj == 0 {
		return ""
	}
	return a.msgString(obj, a.selUTF8String)
}
