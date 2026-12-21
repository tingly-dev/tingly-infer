package server

import (
	"context"
	"errors"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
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
const MaxSpeechBytes = 25 << 20

// speechFields lists the accepted multipart fields. srt and vtt are
// deliberately absent: they are valid OpenAI response formats this server
// does not render, so response_format rejects them by name.
var speechFields = map[string]bool{
	"file": true, "model": true, "language": true, "prompt": true,
	"response_format": true, "temperature": true, "translate": true,
}

// transcribeForm is one parsed multipart transcription request.
type transcribeForm struct {
	Model          string
	Language       string
	Prompt         string
	ResponseFormat string
	Translate      *bool
	Temperature    float64
	Audio          []byte
	Filename       string
}

// readTranscribeForm streams the multipart body without spooling it to disk.
// The file part is capped before the runtime decodes it, so an oversized
// upload never allocates decoded samples.
func readTranscribeForm(w http.ResponseWriter, r *http.Request) (transcribeForm, error) {
	var out transcribeForm
	r.Body = http.MaxBytesReader(w, r.Body, MaxSpeechBytes+(1<<20))
	mr, err := r.MultipartReader()
	if err != nil {
		return out, invalid("", "expected multipart/form-data: %v", err)
	}
	seen := make(map[string]bool, len(speechFields))
	for {
		p, err := mr.NextPart()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return out, decodeError(err)
		}
		name := p.FormName()
		if !speechFields[name] {
			p.Close()
			return out, &APIError{Status: 400, Message: "unsupported parameter: " + name, Param: name, Code: "unsupported_parameter"}
		}
		if seen[name] {
			p.Close()
			return out, invalid(name, "%s is specified more than once", name)
		}
		seen[name] = true
		if name == "file" {
			data, err := readSpeechFile(p)
			p.Close()
			if err != nil {
				return out, err
			}
			out.Audio, out.Filename = data, p.FileName()
			continue
		}
		text, err := readFormText(p, name)
		p.Close()
		if err != nil {
			return out, err
		}
		switch name {
		case "model":
			out.Model = strings.TrimSpace(text)
		case "language":
			out.Language = strings.TrimSpace(text)
		case "prompt":
			out.Prompt = text
		case "response_format":
			out.ResponseFormat = strings.ToLower(strings.TrimSpace(text))
		case "translate":
			v, err := strconv.ParseBool(strings.TrimSpace(text))
			if err != nil {
				return out, invalid(name, "translate must be true or false")
			}
			out.Translate = &v
		case "temperature":
			v, err := strconv.ParseFloat(strings.TrimSpace(text), 64)
			if err != nil || v < 0 || v > 1 {
				return out, invalid(name, "temperature must be a number in [0,1]")
			}
			out.Temperature = v
		}
	}
	if len(out.Audio) == 0 {
		return out, invalid("file", "file is required")
	}
	if out.Model == "" {
		return out, invalid("model", "model is required")
	}
	switch out.ResponseFormat {
	case "", "json":
		out.ResponseFormat = "json"
	case "text":
	case "verbose_json":
	case "srt", "vtt":
		return out, &APIError{Status: 400, Param: "response_format", Code: "unsupported_parameter",
			Message: fmt.Sprintf("response_format %q is not supported yet; use json, text or verbose_json", out.ResponseFormat)}
	default:
		return out, invalid("response_format", "response_format %q is not supported; use json, text or verbose_json", out.ResponseFormat)
	}
	return out, nil
}

func readSpeechFile(p *multipart.Part) ([]byte, error) {
	b, err := io.ReadAll(io.LimitReader(p, MaxSpeechBytes+1))
	if err != nil {
		return nil, decodeError(err)
	}
	if len(b) > MaxSpeechBytes {
		return nil, &APIError{Status: http.StatusRequestEntityTooLarge, Param: "file",
			Message: fmt.Sprintf("file exceeds %d MiB", MaxSpeechBytes>>20)}
	}
	if len(b) == 0 {
		return nil, invalid("file", "file is empty")
	}
	return b, nil
}

// writeTranscription renders one successful result in the requested shape.
// verbose_json carries the segment timings the runtime reports; the score
// fields whisper.cpp fills are not exposed, so they are zero.
func writeTranscription(w http.ResponseWriter, result SpeechResult, format string) {
	if result.Task == "" {
		result.Task = "transcribe"
	}
	switch format {
	case "text":
		w.Header().Set("Content-Type", "text/plain; charset=utf-8")
		w.Header().Set("X-Content-Type-Options", "nosniff")
		w.WriteHeader(200)
		io.WriteString(w, result.Text)
	case "verbose_json":
		segments := make([]map[string]any, len(result.Segments))
		for i, s := range result.Segments {
			segments[i] = map[string]any{
				"id": i, "seek": 0, "start": s.Start.Seconds(), "end": s.End.Seconds(),
				"text": s.Text, "tokens": []int{}, "temperature": 0,
				"avg_logprob": 0, "compression_ratio": 0, "no_speech_prob": 0,
			}
		}
		respond(w, 200, map[string]any{
			"task": result.Task, "language": result.Language, "duration": result.Audio.Seconds(),
			"text": result.Text, "segments": segments,
		})
	default:
		respond(w, 200, map[string]any{"text": result.Text})
	}
}

// writeTranscriptionError maps a speech failure to the endpoint's status.
// Busy is 429 with Retry-After; a backend fault is 500; anything else is a
// request error, which includes admission and input validation.
func writeTranscriptionError(w http.ResponseWriter, r *http.Request, trace *observe.Trace, err error) {
	fail := func(status int, msg string) { respond(w, status, errorBodyID(status, msg, "", "", trace.ID())) }
	if errors.Is(r.Context().Err(), context.DeadlineExceeded) {
		fail(http.StatusGatewayTimeout, "request deadline exceeded")
		return
	}
	if r.Context().Err() != nil {
		return
	}
	if errors.Is(err, ErrAudioTooLarge) {
		fail(http.StatusRequestEntityTooLarge, err.Error())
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
	var api *APIError
	if errors.As(err, &api) {
		fail(api.Status, api.Message)
		return
	}
	fail(400, err.Error())
}
