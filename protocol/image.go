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

// ImageRequest is the accepted subset of OpenAI image generation inputs.
// Unknown fields are rejected. Size is "WxH"; response_format only b64_json.
type ImageRequest struct {
	Model          string   `json:"model"`
	Prompt         string   `json:"prompt"`
	NegativePrompt string   `json:"negative_prompt"`
	Size           string   `json:"size"`
	ResponseFormat string   `json:"response_format"`
	N              *int     `json:"n"`
	Steps          int      `json:"steps"`
	CFGScale       *float64 `json:"cfg_scale"`
	FlowShift      *float64 `json:"flow_shift"`
	Seed           *int64   `json:"seed"`
	Sampler        string   `json:"sampler"`
	Scheduler      string   `json:"scheduler"`
}

// ParseImageRequest decodes one image generation body.
func ParseImageRequest(r io.Reader) (ImageRequest, error) {
	var req ImageRequest
	if err := DecodeJSON(r, MaxImageBodyBytes, &req); err != nil {
		return ImageRequest{}, err
	}
	return req, nil
}

// ImageParams are the validated values a generation call needs. Zero Width,
// Height, Steps, CFG, FlowShift, Count and Strength take the model defaults.
type ImageParams struct {
	Width, Height, Count int
	CFG, FlowShift       float64
	Strength             float64
}

// Resolve validates the request after the caller has resolved the model and
// returns the runtime parameters. Errors name the offending field.
func (req ImageRequest) Resolve() (ImageParams, error) {
	var p ImageParams
	// Only inline output is offered; there is no URL or object storage.
	format := req.ResponseFormat
	if format == "" {
		format = "b64_json"
	}
	if format != "b64_json" {
		return p, Invalid("response_format", "response_format %q is not supported, use b64_json", format)
	}
	width, height, err := ParseImageSize(req.Size)
	if err != nil {
		return p, err
	}
	count := 1
	if req.N != nil {
		count = *req.N
	}
	if count < 1 {
		return p, Invalid("n", "n must be at least 1")
	}
	if strings.TrimSpace(req.Prompt) == "" {
		return p, Invalid("prompt", "prompt is required")
	}
	if req.CFGScale != nil {
		p.CFG = *req.CFGScale
	}
	if req.FlowShift != nil {
		p.FlowShift = *req.FlowShift
	}
	p.Width, p.Height, p.Count = width, height, count
	return p, nil
}

// ParseImageSize parses the OpenAI "WxH" size string. Empty means model
// defaults.
func ParseImageSize(size string) (int, int, error) {
	if size == "" {
		return 0, 0, nil
	}
	w, h, ok := strings.Cut(size, "x")
	if !ok {
		w, h, ok = strings.Cut(size, "X")
	}
	width, err1 := strconv.Atoi(w)
	height, err2 := strconv.Atoi(h)
	if !ok || err1 != nil || err2 != nil || width < 1 || height < 1 || width > 16384 || height > 16384 {
		return 0, 0, Invalid("size", "size must be WxH with positive dimensions")
	}
	return width, height, nil
}

// ImageEditForm is the multipart form accepted by an image edit request. Image
// and Mask hold the encoded PNG or JPEG bytes.
type ImageEditForm struct {
	Model, Prompt, NegativePrompt, Size, ResponseFormat, Sampler, Scheduler string
	Steps                                                                   int
	N                                                                       *int
	CFGScale, FlowShift, Strength                                           *float64
	Seed                                                                    *int64
	Image, Mask                                                             []byte
}

var imageEditFields = map[string]bool{
	"model": true, "prompt": true, "negative_prompt": true, "size": true,
	"response_format": true, "n": true, "steps": true, "cfg_scale": true,
	"flow_shift": true, "seed": true, "sampler": true, "scheduler": true,
	"strength": true, "image": true, "mask": true,
}

// ParseImageEditForm streams a multipart edit, enforcing the per-image caps
// without spooling request parts to disk. Unknown and duplicate fields are
// rejected, matching the JSON routes. The caller bounds the whole body and
// supplies the reader (for example http.Request.MultipartReader).
func ParseImageEditForm(mr *multipart.Reader) (ImageEditForm, error) {
	var out ImageEditForm
	seen := make(map[string]bool, len(imageEditFields))
	for {
		p, err := mr.NextPart()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return out, DecodeError(err)
		}
		name := p.FormName()
		if !imageEditFields[name] {
			p.Close()
			return out, RejectUnknownParameter(name)
		}
		if seen[name] {
			p.Close()
			return out, RejectDuplicate(name)
		}
		seen[name] = true
		if name == "image" || name == "mask" {
			data, err := readImagePart(p, name)
			p.Close()
			if err != nil {
				return out, err
			}
			if name == "image" {
				out.Image = data
			} else {
				out.Mask = data
			}
			continue
		}
		text, err := ReadFormText(p, name)
		p.Close()
		if err != nil {
			return out, err
		}
		if err := out.set(name, text); err != nil {
			return out, err
		}
	}
	if len(out.Image) == 0 {
		return out, Invalid("image", "image is required")
	}
	return out, nil
}

// ReadFormText reads one text part bounded by MaxTextBytes.
func ReadFormText(p *multipart.Part, name string) (string, error) {
	b, err := io.ReadAll(io.LimitReader(p, MaxTextBytes+1))
	if err != nil {
		return "", DecodeError(err)
	}
	if len(b) > MaxTextBytes {
		return "", Invalid(name, "%s exceeds %d bytes", name, MaxTextBytes)
	}
	return string(b), nil
}

func readImagePart(p *multipart.Part, name string) ([]byte, error) {
	b, err := io.ReadAll(io.LimitReader(p, MaxImageInputBytes+1))
	if err != nil {
		return nil, DecodeError(err)
	}
	if len(b) > MaxImageInputBytes {
		return nil, &Error{Status: StatusRequestEntityTooLarge, Param: name,
			Message: fmt.Sprintf("%s exceeds %d MiB", name, MaxImageInputBytes>>20)}
	}
	if len(b) == 0 {
		return nil, Invalid(name, "%s is empty", name)
	}
	return b, nil
}

func (f *ImageEditForm) set(name, text string) error {
	switch name {
	case "model":
		f.Model = text
	case "prompt":
		f.Prompt = text
	case "negative_prompt":
		f.NegativePrompt = text
	case "size":
		f.Size = text
	case "response_format":
		f.ResponseFormat = text
	case "sampler":
		f.Sampler = text
	case "scheduler":
		f.Scheduler = text
	case "steps":
		v, err := strconv.Atoi(text)
		if err != nil {
			return Invalid(name, "steps must be an integer")
		}
		f.Steps = v
	case "n":
		v, err := strconv.Atoi(text)
		if err != nil {
			return Invalid(name, "n must be an integer")
		}
		f.N = &v
	case "seed":
		v, err := strconv.ParseInt(text, 10, 64)
		if err != nil {
			return Invalid(name, "seed must be an integer")
		}
		f.Seed = &v
	case "cfg_scale", "flow_shift", "strength":
		v, err := strconv.ParseFloat(text, 64)
		if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
			return Invalid(name, "%s must be a finite number", name)
		}
		switch name {
		case "cfg_scale":
			f.CFGScale = &v
		case "flow_shift":
			f.FlowShift = &v
		default:
			f.Strength = &v
		}
	}
	return nil
}

// Resolve validates an edit form after the caller has resolved the model and
// returns the runtime parameters. An edit always produces one image.
func (f ImageEditForm) Resolve() (ImageParams, error) {
	var p ImageParams
	format := f.ResponseFormat
	if format == "" {
		format = "b64_json"
	}
	if format != "b64_json" {
		return p, Invalid("response_format", "response_format %q is not supported, use b64_json", format)
	}
	width, height, err := ParseImageSize(f.Size)
	if err != nil {
		return p, err
	}
	count := 1
	if f.N != nil {
		count = *f.N
	}
	if count < 1 {
		return p, Invalid("n", "n must be at least 1")
	}
	if count != 1 {
		return p, Invalid("n", "n must be 1 when an image is provided")
	}
	if strings.TrimSpace(f.Prompt) == "" {
		return p, Invalid("prompt", "prompt is required")
	}
	if f.CFGScale != nil {
		p.CFG = *f.CFGScale
	}
	if f.FlowShift != nil {
		p.FlowShift = *f.FlowShift
	}
	if f.Strength != nil {
		if *f.Strength <= 0 || *f.Strength > 1 {
			return p, Invalid("strength", "strength must be in (0,1]")
		}
		p.Strength = *f.Strength
	}
	p.Width, p.Height, p.Count = width, height, count
	return p, nil
}
