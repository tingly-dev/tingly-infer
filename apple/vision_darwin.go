//go:build darwin

package apple

import (
	"context"
	"fmt"
	"image"
	"image/draw"
	"runtime"
	"strings"
	"structs"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
	"github.com/ebitengine/purego/objc"
)

// The frameworks live in the system library and are opened by absolute path.
// Foundation must be loaded before the Objective-C classes below are looked
// up; Vision and CoreGraphics bring their own dependencies.
const (
	foundationPath     = "/System/Library/Frameworks/Foundation.framework/Foundation"
	coreFoundationPath = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
	coreGraphicsPath   = "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
	visionPath         = "/System/Library/Frameworks/Vision.framework/Vision"
)

// CGColorSpace / CGImage constants. The image is RGBA8, premultiplied, with
// the 32-bit words in big-endian order, which is the byte order of Go's
// image.RGBA pixel buffer (R, G, B, A).
const (
	cgImageAlphaPremultipliedLast = 1
	cgBitmapByteOrder32Big        = 4 << 12
)

// cgPoint, cgSize and cgRect mirror CoreGraphics' CGPoint, CGSize and CGRect
// layouts. purego needs the HostLayout marker to skip it when it walks the C
// ABI fields.
type cgPoint struct {
	_    structs.HostLayout
	X, Y float64
}

type cgSize struct {
	_             structs.HostLayout
	Width, Height float64
}

type cgRect struct {
	_      structs.HostLayout
	Origin cgPoint
	Size   cgSize
}

// visionAPI holds every loaded symbol and selector. Load once; it is read-only
// afterwards.
type visionAPI struct {
	autoreleasePoolPush func() unsafe.Pointer
	autoreleasePoolPop  func(pool unsafe.Pointer)
	cfDataCreate        func(allocator uintptr, bytes *byte, length int64) uintptr
	cfRelease           func(ref uintptr)
	cgColorSpaceCreate  func() uintptr
	cgDataProvider      func(data uintptr) uintptr
	cgImageCreate       func(width, height, bitsPerComponent, bitsPerPixel, bytesPerRow uintptr, space uintptr, bitmapInfo uint32, provider uintptr, decode *float64, interpolate bool, intent int32) uintptr
	cgImageRelease      func(image uintptr)
	cgProviderRelease   func(provider uintptr)
	cgColorSpaceRelease func(space uintptr)

	msgID     func(objc.ID, objc.SEL, ...any) objc.ID
	msgVoid   func(objc.ID, objc.SEL, ...any)
	msgBool   func(objc.ID, objc.SEL, ...any) bool
	msgInt    func(objc.ID, objc.SEL, ...any) int64
	msgCount  func(objc.ID, objc.SEL) uint64
	msgFloat  func(objc.ID, objc.SEL) float32
	msgRect   func(objc.ID, objc.SEL) cgRect
	msgString func(objc.ID, objc.SEL) string

	clsHandler, clsRequest, clsMutableArray, clsArray, clsString objc.Class

	selAlloc, selInit                           objc.SEL
	selRelease                                  objc.SEL
	selInitWithCGImageOptions                   objc.SEL
	selSetRecognitionLevel                      objc.SEL
	selSetRecognitionLanguages                  objc.SEL
	selSetUsesLanguageCorrection                objc.SEL
	selSetMinimumTextHeight                     objc.SEL
	selPerformRequests                          objc.SEL
	selResults                                  objc.SEL
	selSupportedLanguages                       objc.SEL
	selRespondsToSelector                       objc.SEL
	selCount, selObjectAtIndex                  objc.SEL
	selTopCandidates, selFirstObject            objc.SEL
	selString, selConfidence, selBoundingBox    objc.SEL
	selUTF8String, selStringWithUTF8String      objc.SEL
	selArray, selAddObject, selArrayWithObject  objc.SEL
	selLocalizedDescription, selDomain, selCode objc.SEL
}

var (
	visionOnce sync.Once
	visionImpl *visionAPI
	visionErr  error
)

func loadVision() (*visionAPI, error) {
	visionOnce.Do(func() { visionImpl, visionErr = openVision() })
	return visionImpl, visionErr
}

func openVision() (*visionAPI, error) {
	for _, path := range []string{foundationPath, coreFoundationPath, coreGraphicsPath, visionPath} {
		if _, err := purego.Dlopen(path, purego.RTLD_NOW|purego.RTLD_GLOBAL); err != nil {
			return nil, fmt.Errorf("%w: %s: %v (macOS 10.15 or later is required)", ErrUnavailable, path, err)
		}
	}
	a := &visionAPI{}
	lib := func(dst any, name string) error {
		sym, err := purego.Dlsym(purego.RTLD_DEFAULT, name)
		if err != nil {
			return fmt.Errorf("%w: symbol %s: %v", ErrUnavailable, name, err)
		}
		purego.RegisterFunc(dst, sym)
		return nil
	}
	libs := []struct {
		dst  any
		name string
	}{
		{&a.autoreleasePoolPush, "objc_autoreleasePoolPush"},
		{&a.autoreleasePoolPop, "objc_autoreleasePoolPop"},
		{&a.cfDataCreate, "CFDataCreate"},
		{&a.cfRelease, "CFRelease"},
		{&a.cgColorSpaceCreate, "CGColorSpaceCreateDeviceRGB"},
		{&a.cgDataProvider, "CGDataProviderCreateWithCFData"},
		{&a.cgImageCreate, "CGImageCreate"},
		{&a.cgImageRelease, "CGImageRelease"},
		{&a.cgProviderRelease, "CGDataProviderRelease"},
		{&a.cgColorSpaceRelease, "CGColorSpaceRelease"},
		{&a.msgID, "objc_msgSend"},
		{&a.msgVoid, "objc_msgSend"},
		{&a.msgBool, "objc_msgSend"},
		{&a.msgInt, "objc_msgSend"},
		{&a.msgCount, "objc_msgSend"},
		{&a.msgFloat, "objc_msgSend"},
		{&a.msgString, "objc_msgSend"},
	}
	for _, entry := range libs {
		if err := lib(entry.dst, entry.name); err != nil {
			return nil, err
		}
	}
	// A cgRect is four doubles: a homogeneous floating-point aggregate that
	// AAPCS64 returns in v0-v3, so objc_msgSend is correct on arm64. System V
	// returns it in memory, through objc_msgSend_stret on amd64.
	rectSymbol := "objc_msgSend"
	if runtime.GOARCH == "amd64" {
		rectSymbol = "objc_msgSend_stret"
	}
	if err := lib(&a.msgRect, rectSymbol); err != nil {
		return nil, err
	}

	a.clsHandler = objc.GetClass("VNImageRequestHandler")
	a.clsRequest = objc.GetClass("VNRecognizeTextRequest")
	a.clsMutableArray = objc.GetClass("NSMutableArray")
	a.clsArray = objc.GetClass("NSArray")
	a.clsString = objc.GetClass("NSString")
	for name, cls := range map[string]objc.Class{
		"VNImageRequestHandler":  a.clsHandler,
		"VNRecognizeTextRequest": a.clsRequest,
		"NSMutableArray":         a.clsMutableArray,
		"NSArray":                a.clsArray,
		"NSString":               a.clsString,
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
		{&a.selInitWithCGImageOptions, "initWithCGImage:options:"},
		{&a.selSetRecognitionLevel, "setRecognitionLevel:"},
		{&a.selSetRecognitionLanguages, "setRecognitionLanguages:"},
		{&a.selSetUsesLanguageCorrection, "setUsesLanguageCorrection:"},
		{&a.selSetMinimumTextHeight, "setMinimumTextHeight:"},
		{&a.selPerformRequests, "performRequests:error:"},
		{&a.selResults, "results"},
		{&a.selSupportedLanguages, "supportedRecognitionLanguagesAndReturnError:"},
		{&a.selRespondsToSelector, "respondsToSelector:"},
		{&a.selCount, "count"},
		{&a.selObjectAtIndex, "objectAtIndex:"},
		{&a.selTopCandidates, "topCandidates:"},
		{&a.selFirstObject, "firstObject"},
		{&a.selString, "string"},
		{&a.selConfidence, "confidence"},
		{&a.selBoundingBox, "boundingBox"},
		{&a.selUTF8String, "UTF8String"},
		{&a.selStringWithUTF8String, "stringWithUTF8String:"},
		{&a.selArray, "array"},
		{&a.selAddObject, "addObject:"},
		{&a.selArrayWithObject, "arrayWithObject:"},
		{&a.selLocalizedDescription, "localizedDescription"},
		{&a.selDomain, "domain"},
		{&a.selCode, "code"},
	} {
		*sel.dst = objc.RegisterName(sel.name)
	}
	return a, nil
}

// vision is the Vision-backed Recognizer. One request object is built per
// call because VNRequest is not safe to share between concurrent performers.
type vision struct {
	api        *visionAPI
	languages  []string
	level      int64
	correction bool
	minHeight  float64
}

func newNative(o Options) (Recognizer, error) {
	api, err := loadVision()
	if err != nil {
		return nil, err
	}
	// Language validation sends messages and creates autoreleased objects, so
	// it needs the same locked thread and pool as a recognition call.
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	pool := api.autoreleasePoolPush()
	defer api.autoreleasePoolPop(pool)
	v := &vision{api: api, correction: !o.DisableLanguageCorrection, minHeight: o.MinimumTextHeight}
	if o.Level == LevelFast {
		v.level = 1
	}
	if len(o.Languages) > 0 {
		languages, err := api.matchLanguages(v.level, o.Languages)
		if err != nil {
			return nil, err
		}
		v.languages = languages
	}
	return v, nil
}

// enumerationSupported reports whether the host can list the languages a
// recognition level supports (macOS 12+). Tests use it to distinguish an old
// host, where validation is impossible, from a regression that accepted a tag
// the framework cannot read.
func enumerationSupported() bool {
	api, err := loadVision()
	if err != nil {
		return false
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	pool := api.autoreleasePoolPush()
	defer api.autoreleasePoolPop(pool)
	req := api.msgID(api.msgID(objc.ID(api.clsRequest), api.selAlloc), api.selInit)
	if req == 0 {
		return false
	}
	defer api.msgVoid(req, api.selRelease)
	api.msgVoid(req, api.selSetRecognitionLevel, int64(0))
	return api.msgBool(req, api.selRespondsToSelector, api.selSupportedLanguages)
}

// supportedLanguages asks the request instance for the identifiers that match
// its current level. The method arrived in macOS 12; older hosts fall back to
// passing the tags through unchanged.
func (a *visionAPI) supportedLanguages(level int64) ([]string, bool, error) {
	req := a.msgID(a.msgID(objc.ID(a.clsRequest), a.selAlloc), a.selInit)
	if req == 0 {
		return nil, false, fmt.Errorf("%w: cannot create VNRecognizeTextRequest", ErrRecognition)
	}
	defer a.msgVoid(req, a.selRelease)
	a.msgVoid(req, a.selSetRecognitionLevel, level)
	if !a.msgBool(req, a.selRespondsToSelector, a.selSupportedLanguages) {
		return nil, false, nil
	}
	var nsErr objc.ID
	arr := a.msgID(req, a.selSupportedLanguages, unsafe.Pointer(&nsErr))
	runtime.KeepAlive(nsErr)
	if arr == 0 {
		return nil, true, a.nsError("supported recognition languages", nsErr)
	}
	n := a.msgCount(arr, a.selCount)
	out := make([]string, 0, n)
	for i := uint64(0); i < n; i++ {
		obj := a.msgID(arr, a.selObjectAtIndex, i)
		if s := a.goString(obj); s != "" {
			out = append(out, s)
		}
	}
	return out, true, nil
}

// matchLanguages rejects a tag the current recognition level cannot read and
// returns the framework's canonical spelling for the accepted ones. The
// framework can silently produce garbage for an unsupported tag, so a caller
// typo is reported instead.
func (a *visionAPI) matchLanguages(level int64, requested []string) ([]string, error) {
	supported, known, err := a.supportedLanguages(level)
	if err != nil {
		return nil, err
	}
	if !known {
		return requested, nil
	}
	canonical := make(map[string]string, len(supported))
	for _, tag := range supported {
		canonical[strings.ToLower(tag)] = tag
	}
	out := make([]string, 0, len(requested))
	for _, tag := range requested {
		match, ok := canonical[strings.ToLower(tag)]
		if !ok {
			return nil, errInvalidParam("recognition language %q is unavailable; supported: %s", tag, strings.Join(supported, ", "))
		}
		out = append(out, match)
	}
	return out, nil
}

// Recognize converts the image, performs one Vision request and copies every
// observation back into Go values before the autorelease pool is drained.
func (v *vision) Recognize(_ context.Context, img image.Image, _ Options) (Result, error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	pool := v.api.autoreleasePoolPush()
	defer v.api.autoreleasePoolPop(pool)

	cgImage, release, err := v.api.image(img)
	if err != nil {
		return Result{}, err
	}
	defer release()

	handler := v.api.msgID(v.api.msgID(objc.ID(v.api.clsHandler), v.api.selAlloc), v.api.selInitWithCGImageOptions, cgImage, objc.ID(0))
	if handler == 0 {
		return Result{}, fmt.Errorf("%w: cannot create VNImageRequestHandler", ErrRecognition)
	}
	defer v.api.msgVoid(handler, v.api.selRelease)
	request := v.api.msgID(v.api.msgID(objc.ID(v.api.clsRequest), v.api.selAlloc), v.api.selInit)
	if request == 0 {
		return Result{}, fmt.Errorf("%w: cannot create VNRecognizeTextRequest", ErrRecognition)
	}
	defer v.api.msgVoid(request, v.api.selRelease)
	v.api.msgVoid(request, v.api.selSetRecognitionLevel, v.level)
	v.api.msgVoid(request, v.api.selSetUsesLanguageCorrection, v.correction)
	if v.minHeight > 0 {
		// The property is a C float, not a CGFloat.
		v.api.msgVoid(request, v.api.selSetMinimumTextHeight, float32(v.minHeight))
	}
	if len(v.languages) > 0 {
		v.api.msgVoid(request, v.api.selSetRecognitionLanguages, v.api.stringArray(v.languages))
	}
	requests := v.api.msgID(objc.ID(v.api.clsArray), v.api.selArrayWithObject, request)

	var nsErr objc.ID
	if !v.api.msgBool(handler, v.api.selPerformRequests, requests, unsafe.Pointer(&nsErr)) {
		runtime.KeepAlive(nsErr)
		return Result{}, v.api.nsError("text recognition", nsErr)
	}
	runtime.KeepAlive(nsErr)

	observations := v.api.msgID(request, v.api.selResults)
	n := v.api.msgCount(observations, v.api.selCount)
	result := Result{Lines: make([]Line, 0, n)}
	for i := uint64(0); i < n; i++ {
		observation := v.api.msgID(observations, v.api.selObjectAtIndex, i)
		candidates := v.api.msgID(observation, v.api.selTopCandidates, uint64(1))
		best := v.api.msgID(candidates, v.api.selFirstObject)
		if best == 0 {
			continue
		}
		text := v.api.goString(v.api.msgID(best, v.api.selString))
		if strings.TrimSpace(text) == "" {
			continue
		}
		rect := v.api.msgRect(observation, v.api.selBoundingBox)
		result.Lines = append(result.Lines, Line{
			Text:       text,
			Confidence: float64(v.api.msgFloat(best, v.api.selConfidence)),
			Box:        Box{X: rect.Origin.X, Y: rect.Origin.Y, Width: rect.Size.Width, Height: rect.Size.Height},
		})
	}
	return result, nil
}

// image builds a CGImage from Go pixels and returns the release function for
// it. The provider and color space are released immediately: CGImageCreate
// retains what it needs.
func (a *visionAPI) image(img image.Image) (uintptr, func(), error) {
	b := img.Bounds()
	if err := checkSize(b.Dx(), b.Dy()); err != nil {
		return 0, func() {}, err
	}
	// image.RGBA is alpha-premultiplied, which matches the bitmap info below.
	rgba := image.NewRGBA(image.Rect(0, 0, b.Dx(), b.Dy()))
	draw.Draw(rgba, rgba.Bounds(), img, b.Min, draw.Src)
	data := a.cfDataCreate(0, &rgba.Pix[0], int64(len(rgba.Pix)))
	if data == 0 {
		return 0, func() {}, fmt.Errorf("%w: cannot copy image pixels", ErrRecognition)
	}
	provider := a.cgDataProvider(data)
	a.cfRelease(data)
	if provider == 0 {
		return 0, func() {}, fmt.Errorf("%w: cannot create image data provider", ErrRecognition)
	}
	space := a.cgColorSpaceCreate()
	if space == 0 {
		a.cgProviderRelease(provider)
		return 0, func() {}, fmt.Errorf("%w: cannot create RGB color space", ErrRecognition)
	}
	bitmapInfo := uint32(cgImageAlphaPremultipliedLast | cgBitmapByteOrder32Big)
	cgImage := a.cgImageCreate(uintptr(b.Dx()), uintptr(b.Dy()), 8, 32, uintptr(b.Dx()*4), space, bitmapInfo, provider, nil, false, 0)
	a.cgColorSpaceRelease(space)
	a.cgProviderRelease(provider)
	if cgImage == 0 {
		return 0, func() {}, fmt.Errorf("%w: cannot create CGImage", ErrRecognition)
	}
	runtime.KeepAlive(rgba)
	return cgImage, func() { a.cgImageRelease(cgImage) }, nil
}

// stringArray builds an autoreleased NSArray of NSStrings. The strings are
// copied by the framework, so the Go values may be collected afterwards.
func (a *visionAPI) stringArray(values []string) objc.ID {
	arr := a.msgID(objc.ID(a.clsMutableArray), a.selArray)
	for _, value := range values {
		a.msgVoid(arr, a.selAddObject, a.msgID(objc.ID(a.clsString), a.selStringWithUTF8String, value))
	}
	return arr
}

// goString copies an NSString into Go memory. Sending to nil is safe in
// Objective-C but reading the resulting NULL pointer is not, so this guards it.
func (a *visionAPI) goString(obj objc.ID) string {
	if obj == 0 {
		return ""
	}
	return a.msgString(obj, a.selUTF8String)
}

// nsError renders an NSError as a Go error. A nil error object means the
// framework failed without one, which is unusual but not a crash.
func (a *visionAPI) nsError(operation string, nsErr objc.ID) error {
	if nsErr == 0 {
		return fmt.Errorf("%w: %s failed without an error", ErrRecognition, operation)
	}
	description := a.goString(a.msgID(nsErr, a.selLocalizedDescription))
	domain := a.goString(a.msgID(nsErr, a.selDomain))
	code := a.msgInt(nsErr, a.selCode)
	if description == "" {
		description = "no description"
	}
	return fmt.Errorf("%w: %s: %s (%s %d)", ErrRecognition, operation, description, domain, code)
}
