package protocol

import (
	"errors"
	"fmt"
	"io"
	"math"
	"mime/multipart"
	"strconv"
	"strings"
)

// TranscribeForm is one parsed multipart transcription request.
type TranscribeForm struct {
	Model          string
	Language       string
	Prompt         string
	ResponseFormat string
	Translate      *bool
	Temperature    float64
	Audio          []byte
	Filename       string
}

// speechFields lists the accepted multipart fields. srt and vtt are
// deliberately absent: they are valid OpenAI response formats this server does
// not render, so response_format rejects them by name.
var speechFields = map[string]bool{
	"file": true, "model": true, "language": true, "prompt": true,
	"response_format": true, "temperature": true, "translate": true,
}

// ParseTranscribeForm streams a multipart transcription body without spooling
// it to disk. The file part is capped before the runtime decodes it, so an
// oversized upload never allocates decoded samples. The caller bounds the whole
// body and supplies the reader.
func ParseTranscribeForm(mr *multipart.Reader) (TranscribeForm, error) {
	var out TranscribeForm
	seen := make(map[string]bool, len(speechFields))
	for {
		p, err := mr.NextPart()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return out, DecodeError(err)
		}
		name := p.FormName()
		if !speechFields[name] {
			p.Close()
			return out, RejectUnknownParameter(name)
		}
		if seen[name] {
			p.Close()
			return out, RejectDuplicate(name)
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
		text, err := ReadFormText(p, name)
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
				return out, Invalid(name, "translate must be true or false")
			}
			out.Translate = &v
		case "temperature":
			v, err := strconv.ParseFloat(strings.TrimSpace(text), 64)
			if err != nil || math.IsNaN(v) || v < 0 || v > 1 {
				return out, Invalid(name, "temperature must be a number in [0,1]")
			}
			out.Temperature = v
		}
	}
	if len(out.Audio) == 0 {
		return out, Invalid("file", "file is required")
	}
	if out.Model == "" {
		return out, Invalid("model", "model is required")
	}
	switch out.ResponseFormat {
	case "", "json":
		out.ResponseFormat = "json"
	case "text":
	case "verbose_json":
	case "srt", "vtt":
		return out, &Error{Status: StatusBadRequest, Param: "response_format", Code: "unsupported_parameter",
			Message: fmt.Sprintf("response_format %q is not supported yet; use json, text or verbose_json", out.ResponseFormat)}
	default:
		return out, Invalid("response_format", "response_format %q is not supported; use json, text or verbose_json", out.ResponseFormat)
	}
	return out, nil
}

func readSpeechFile(p *multipart.Part) ([]byte, error) {
	b, err := io.ReadAll(io.LimitReader(p, MaxSpeechBytes+1))
	if err != nil {
		return nil, DecodeError(err)
	}
	if len(b) > MaxSpeechBytes {
		return nil, &Error{Status: StatusRequestEntityTooLarge, Param: "file",
			Message: fmt.Sprintf("file exceeds %d MiB", MaxSpeechBytes>>20)}
	}
	if len(b) == 0 {
		return nil, Invalid("file", "file is empty")
	}
	return b, nil
}
