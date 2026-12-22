package server

import (
	"context"
	"errors"
	"net/http"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	"github.com/tingly-dev/tingly-infer/protocol"
)

// SpeechRequest is one transcribe call. Audio is the encoded WAV or MP3 file;
// the runtime decodes and resamples it in its worker. Filename is diagnostic
// only and never reaches logs. Language empty detects it, and Prompt
// conditions the decoder. Translate is nil when the request did not set it,
// so the model's own default applies.
type SpeechRequest struct {
	Audio       []byte
	Filename    string
	Language    string
	Prompt      string
	Translate   *bool
	Temperature float64
}

// SpeechSegment is one transcribed span. Times are offsets into the input.
type SpeechSegment struct {
	Text       string
	Start, End time.Duration
}

// SpeechResult is the output of one transcription. Task is "transcribe" or
// "translate", the effective operation after the model and request defaults.
type SpeechResult struct {
	Text     string
	Language string
	Task     string
	Segments []SpeechSegment
	// Audio is the decoded duration after resampling to 16 kHz.
	Audio time.Duration
}

// SpeechRun serves one speech model. The model ID is the route key.
type SpeechRun func(context.Context, SpeechRequest) (SpeechResult, error)

// ErrAudioTooLarge identifies an input over the model's encoded-size limit, so
// the HTTP surface can answer 413 instead of a generic 400.
var ErrAudioTooLarge = errors.New("audio input too large")

// MaxSpeechBytes bounds one encoded upload before the runtime's own limit.
// OpenAI documents 25 MB; matching it keeps the development surface honest.
const MaxSpeechBytes = protocol.MaxSpeechBytes

// writeTranscription renders one successful result in the requested shape.
// verbose_json carries the segment timings the runtime reports; the score
// fields whisper.cpp fills are not exposed, so they are zero.
func writeTranscription(w http.ResponseWriter, result SpeechResult, format string) {
	body, contentType, err := protocol.EncodeTranscription(toProtocolSpeechResult(result), format)
	if err != nil {
		respond(w, 500, errorBody(500, contracts.ErrBackend.Error(), "", ""))
		return
	}
	w.Header().Set("Content-Type", contentType)
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(200)
	if contentType == "application/json" {
		w.Write(append(body, '\n'))
		return
	}
	w.Write(body)
}

// writeTranscriptionError maps a speech failure to the endpoint's status.
// Busy is 429 with Retry-After; a backend fault is 500; anything else is a
// request error, which includes admission and input validation.
func writeTranscriptionError(w http.ResponseWriter, r *http.Request, trace *observe.Trace, err error) {
	fail := func(status int, msg string) { respond(w, status, errorBodyID(status, msg, "", "", trace.ID())) }
	if errors.Is(r.Context().Err(), context.DeadlineExceeded) {
		fail(protocol.StatusGatewayTimeout, "request deadline exceeded")
		return
	}
	if r.Context().Err() != nil {
		return
	}
	if errors.Is(err, ErrAudioTooLarge) {
		fail(protocol.StatusRequestEntityTooLarge, err.Error())
		return
	}
	if errors.Is(err, scheduler.ErrBusy) {
		w.Header().Set("Retry-After", "1")
		fail(429, err.Error())
		return
	}
	if errors.Is(err, contracts.ErrBackend) {
		fail(500, contracts.ErrBackend.Error())
		return
	}
	if pe, ok := protocolError(err); ok {
		fail(pe.Status, pe.Message)
		return
	}
	fail(400, err.Error())
}
