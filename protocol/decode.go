package protocol

import (
	"encoding/json"
	"errors"
	"io"
	"strings"
)

// LimitedBody wraps r so that reading past limit bytes fails with
// ErrBodyTooLarge. It mirrors http.MaxBytesReader without importing net/http,
// so a transport can bound a body and let the parser report one protocol error.
func LimitedBody(r io.Reader, limit int64) io.Reader { return &maxBytesReader{r: r, n: limit} }

// ErrBodyTooLarge is returned by a LimitedBody reader once its budget is
// exhausted. Parsers translate it to a 413 Error.
var ErrBodyTooLarge = errors.New("request body too large")

// maxBytesReader is http.MaxBytesReader's read behaviour: at most n bytes are
// returned, and the next byte produces ErrBodyTooLarge.
type maxBytesReader struct {
	r   io.Reader
	n   int64
	err error
}

func (l *maxBytesReader) Read(p []byte) (int, error) {
	if l.err != nil {
		return 0, l.err
	}
	if len(p) == 0 {
		return 0, nil
	}
	if int64(len(p)) > l.n+1 {
		p = p[:l.n+1]
	}
	n, err := l.r.Read(p)
	if int64(n) <= l.n {
		l.n -= int64(n)
		return n, err
	}
	n = int(l.n)
	l.n = 0
	l.err = ErrBodyTooLarge
	return n, l.err
}

// DecodeJSON decodes exactly one JSON object from r, rejecting unknown fields
// and any trailing value. limit bounds the body; limit <= 0 means unbounded.
// Decoding and single-value failures become *Error values with the same text
// the HTTP surface has always used.
func DecodeJSON(r io.Reader, limit int64, v any) error {
	if limit > 0 {
		r = LimitedBody(r, limit)
	}
	d := json.NewDecoder(r)
	d.DisallowUnknownFields()
	if err := d.Decode(v); err != nil {
		return DecodeError(err)
	}
	if err := d.Decode(new(any)); err != io.EOF {
		if errors.Is(err, ErrBodyTooLarge) {
			return &Error{Status: StatusRequestEntityTooLarge, Message: "request body too large"}
		}
		return RequestError("expected a single JSON object")
	}
	return nil
}

// DecodeError names the offending field of a JSON decoding failure. It also
// translates an exhausted body limit to 413.
func DecodeError(err error) error {
	var typeErr *json.UnmarshalTypeError
	if errors.As(err, &typeErr) && typeErr.Field != "" {
		return Invalid(typeErr.Field, "invalid type for %s", typeErr.Field)
	}
	msg := err.Error()
	if field, ok := strings.CutPrefix(msg, "json: unknown field "); ok {
		field = strings.Trim(field, `"`)
		return InvalidCode(field, "unsupported_parameter", "unsupported parameter: %s", field)
	}
	if errors.Is(err, ErrBodyTooLarge) {
		return &Error{Status: StatusRequestEntityTooLarge, Message: "request body too large"}
	}
	return RequestError("%s", msg)
}

// RejectUnknownParameter is the shared error for a multipart field that is not
// part of the accepted shape.
func RejectUnknownParameter(name string) *Error {
	return InvalidCode(name, "unsupported_parameter", "unsupported parameter: %s", name)
}

// RejectDuplicate is the shared error for a multipart field given twice.
func RejectDuplicate(name string) *Error {
	return Invalid(name, "%s is specified more than once", name)
}
