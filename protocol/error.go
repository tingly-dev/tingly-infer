package protocol

import "fmt"

// Wire status codes. They are duplicated here, instead of importing net/http,
// so this package stays independent of the HTTP server and can be reused by a
// transport that speaks a different status vocabulary. The numeric values are
// the HTTP ones the OpenAI surface uses.
const (
	StatusBadRequest            = 400
	StatusUnauthorized          = 401
	StatusNotFound              = 404
	StatusMethodNotAllowed      = 405
	StatusConflict              = 409
	StatusRequestEntityTooLarge = 413
	StatusTooManyRequests       = 429
	StatusInternalServerError   = 500
	StatusGatewayTimeout        = 504
)

// Error is a client-visible protocol error. Status is the numeric status the
// HTTP surface answers with; Kind is the OpenAI error type and may be empty to
// derive it from Status; Param names the offending request field, if any; Code
// is the machine-readable code, if any.
//
// The server maps an Error to a response; it never invents messages for it, so
// the text is identical across transports.
type Error struct {
	Status  int
	Kind    string
	Message string
	Param   string
	Code    string
}

func (e *Error) Error() string { return e.Message }

// Type reports the OpenAI error type: Kind when set, otherwise a value derived
// from the status class.
func (e *Error) Type() string {
	if e.Kind != "" {
		return e.Kind
	}
	return KindFor(e.Status)
}

// KindFor derives the OpenAI error type from a status code.
func KindFor(status int) string {
	switch {
	case status >= 500:
		return "server_error"
	case status == StatusTooManyRequests:
		return "rate_limit_error"
	case status == StatusUnauthorized:
		return "authentication_error"
	case status == StatusNotFound:
		return "not_found_error"
	default:
		return "invalid_request_error"
	}
}

// Invalid returns a 400 Error naming the offending parameter.
func Invalid(param, format string, args ...any) *Error {
	return &Error{Status: StatusBadRequest, Message: fmt.Sprintf(format, args...), Param: param}
}

// InvalidCode returns a 400 Error with an explicit machine-readable code.
func InvalidCode(param, code, format string, args ...any) *Error {
	return &Error{Status: StatusBadRequest, Message: fmt.Sprintf(format, args...), Param: param, Code: code}
}

// RequestError wraps an arbitrary request failure that has no parameter name.
func RequestError(format string, args ...any) *Error {
	return &Error{Status: StatusBadRequest, Message: fmt.Sprintf(format, args...)}
}

// PayloadTooLarge returns a 413 Error.
func PayloadTooLarge(format string, args ...any) *Error {
	return &Error{Status: StatusRequestEntityTooLarge, Message: fmt.Sprintf(format, args...)}
}

// ErrorBody renders the OpenAI error object. kind follows Error.Type and code
// is null unless known. requestID, when non-empty, is added at the top level so
// a client can quote it without exposing request content.
func ErrorBody(status int, msg, param, code, requestID string) map[string]any {
	e := map[string]any{"message": msg, "type": KindFor(status), "param": nil, "code": nil}
	if param != "" {
		e["param"] = param
	}
	if code != "" {
		e["code"] = code
	}
	body := map[string]any{"error": e}
	if requestID != "" {
		body["request_id"] = requestID
	}
	return body
}

// ErrorResponse renders err as an error body, carrying its status, parameter
// and code. requestID is echoed as ErrorBody does.
func ErrorResponse(err *Error, requestID string) map[string]any {
	kind := err.Type()
	e := map[string]any{"message": err.Message, "type": kind, "param": nil, "code": nil}
	if err.Param != "" {
		e["param"] = err.Param
	}
	if err.Code != "" {
		e["code"] = err.Code
	}
	body := map[string]any{"error": e}
	if requestID != "" {
		body["request_id"] = requestID
	}
	return body
}
