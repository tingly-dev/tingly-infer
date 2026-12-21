// Package isolate runs a backend in a supervised child process. The host and
// the child exchange gob frames over a pair of inherited anonymous pipes,
// authenticated by a per-child random token. The frames reuse the internal
// contracts types; this is not a public protocol, and both ends always come
// from the same binary.
package isolate

import (
	"bufio"
	"encoding/gob"
	"errors"
	"io"
	"sync"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/observe"
)

// Environment variables a host sets on its child. The child clears both as
// soon as it has read them.
const (
	EnvChannel = "TINGLY_INFER_WORKER"       // "in,out": inherited fd or handle numbers
	EnvToken   = "TINGLY_INFER_WORKER_TOKEN" // hex token sent back in the hello frame
)

// Op identifies a frame.
type Op uint8

const (
	OpHello  Op = iota + 1 // child to host, first frame, carries Token
	OpCall                 // host to child, a control Method or a Chat request
	OpCancel               // host to child, cancels the call with the same ID
	OpEvent                // child to host, a streamed event of a chat call
	OpDone                 // child to host, final reply of a call
	OpPing                 // host to child, liveness probe
	OpPong                 // child to host, carries a status snapshot in Body
)

// Frame is the only wire type. Fields irrelevant to Op are left empty, which
// gob does not transmit.
type Frame struct {
	ID         uint64
	Op         Op
	Method     string
	Token      string
	Body       []byte // JSON payload of control calls and status snapshots
	Chat       *ChatRequest
	Image      *ImageRequest
	Embed      *EmbedRequest
	Transcribe *TranscribeRequest
	Event      *Event
	Reply      *Reply
	Err        *Error
}

// ChatRequest is one native generation call. gob skips the callbacks and
// unexported bindings of ChatOptions; the child installs its own callbacks
// for the ones the host has, as flagged here.
//
// gob omits zero values, so a pointer to a zero value arrives as nil. Fields
// whose pointer-to-zero has its own meaning travel separately: use
// NewChatRequest and ChatRequest.ChatOptions rather than Options directly.
type ChatRequest struct {
	Messages            []contracts.Message
	Options             contracts.ChatOptions
	Key, Owner          string // explicit session handle and namespace
	RequestID           string // host correlation id, for worker logs and traces
	Text, Tools, Blocks bool   // host installed emit, OnToolCall, OnBlock
	// Options.ParallelToolCalls: ParallelSet false means nil.
	ParallelSet, Parallel bool
}

func NewChatRequest(msgs []contracts.Message, opt contracts.ChatOptions) *ChatRequest {
	r := &ChatRequest{Messages: msgs, Options: opt}
	if p := opt.ParallelToolCalls; p != nil {
		r.ParallelSet, r.Parallel = true, *p
	}
	return r
}

// ChatOptions restores the options the host sent.
func (r *ChatRequest) ChatOptions() contracts.ChatOptions {
	o := r.Options
	o.ParallelToolCalls = nil
	if r.ParallelSet {
		v := r.Parallel
		o.ParallelToolCalls = &v
	}
	return o
}

// ImageRequest is one sd.cpp generation call. The host resolves defaults and
// admission limits before sending, so every set field is explicit. SeedSet
// distinguishes an explicit zero seed from a random draw, because gob omits
// zero values and a pointer would arrive nil for both. InitImage and Mask are
// encoded PNG/JPEG inputs, capped by the host before they cross the wire.
type ImageRequest struct {
	Prompt, NegativePrompt string
	Width, Height, Steps   int
	CFG, FlowShift         float64
	SeedSet                bool
	Seed                   int64
	Sampler, Scheduler     string
	Count                  int
	InitImage, Mask        []byte
	Strength               float64
}

// Image is one generated image, already encoded as PNG so the host does not
// decode and re-encode it.
type Image struct {
	PNG           []byte
	Width, Height int
}

// ImageReply completes an image call: the encoded images and the seed the
// child actually used.
type ImageReply struct {
	Images []Image
	Seed   int64
}

// PrefixPassthrough is the only embedding instruction-prefix policy. The host
// forwards the caller's texts byte for byte; any model-specific query
// instruction must already be part of them.
const PrefixPassthrough = "passthrough"

// EmbedRequest is one native embedding call. Texts are encoded verbatim under
// PrefixPassthrough. Pooling is the host descriptor's expectation; Dim is the
// expected vector width and is only sent when the descriptor width is
// authoritative (encoder-only checkpoints). A zero value skips the check; the
// child rejects a mismatch instead of returning vectors of the wrong shape.
type EmbedRequest struct {
	Texts     []string
	Prefix    string
	Pooling   string
	RequestID string // host correlation id, for worker logs and traces
	Dim       int
}

// EmbedReply completes an embedding call. Vectors keep the input order, one
// pooled L2-normalised vector per text. PromptTokens is the encoded input
// token count, and Sample carries the child's own timing of the request.
type EmbedReply struct {
	Vectors      [][]float32
	PromptTokens int
	Sample       observe.Sample
}

// TranscribeRequest is one whole-file transcription. Audio is the encoded
// WAV or MP3 input; decoding and resampling to whisper.cpp's 16 kHz mono
// float32 happen in the child, which already holds the model. The child
// applies the model's encoded-size and duration limits from its load spec.
// Prompt conditions the decoder and Language is an ISO 639-1 code, empty for
// detection. Translate asks for English output.
type TranscribeRequest struct {
	Audio        []byte
	Language     string
	Prompt       string
	Translate    bool
	TranslateSet bool // Translate was set by the request, so false overrides the model default
	Temperature  float64
	RequestID    string // host correlation id, for worker logs and traces
}

// TranscribeSegment is one transcribed span with whisper.cpp's centisecond
// timestamps.
type TranscribeSegment struct {
	Text       string
	Start, End time.Duration
}

// TranscribeReply completes a transcription call. Audio is the decoded length
// after resampling, not the encoded input size.
type TranscribeReply struct {
	Text     string
	Language string
	Task     string
	Segments []TranscribeSegment
	Audio    time.Duration
	Sample   observe.Sample
}

// The per-call event queue on the host needs no bound of its own: a
// generation produces at most a few events per token and its tokens are
// bounded by the context window.

// Event kinds. Progress carries nothing and only feeds the watchdog.
const (
	EventText uint8 = iota + 1
	EventTool
	EventBlock
	EventStart
	EventProgress
	// EventImage reports one image generation stage or sampling step. It
	// feeds the watchdog and the caller's OnProgress.
	EventImage
)

// ImageProgress is one native progress event of an image call. Sampling
// reports Completed of Total steps per pass; Pass counts from 1 across the
// images of a batch.
type ImageProgress struct {
	Stage       string
	Step, Steps int
	Pass        int
	StepSeconds float64
}

type Event struct {
	Kind  uint8
	Text  string
	Index int
	Call  *contracts.ToolCall
	Block *contracts.BlockEvent
	Image *ImageProgress
}

// Reply completes a chat, image, embedding or transcription call, also when it
// failed.
type Reply struct {
	Result     contracts.Result
	Session    string         // handle published by the child's session pool
	Sample     observe.Sample // the child's own timings of the request
	Status     []byte         // status snapshot after the request
	Image      *ImageReply    // output of an image call
	Embed      *EmbedReply    // output of an embedding call
	Transcribe *TranscribeReply
}

// Error carries a failure and a code the host maps back to a sentinel. Detail
// is optional structured data the host interprets by method, such as the
// probe result of a failed image load.
type Error struct {
	Code, Message string
	Detail        []byte
}

// ErrLost reports that the worker process exited, hung or broke its
// channel. Requests that were in flight did not complete and may be retried.
var ErrLost = errors.New("worker process lost")

// ErrClosed reports a call on a worker that was closed by its owner.
var ErrClosed = errors.New("worker closed")

// Conn is one end of the channel. Send is safe for concurrent use; Recv must
// be called from a single goroutine.
type Conn struct {
	r, w io.Closer
	dec  *gob.Decoder
	mu   sync.Mutex
	bw   *bufio.Writer
	enc  *gob.Encoder
}

func NewConn(r io.ReadCloser, w io.WriteCloser) *Conn {
	bw := bufio.NewWriter(w)
	return &Conn{r: r, w: w, dec: gob.NewDecoder(bufio.NewReader(r)), bw: bw, enc: gob.NewEncoder(bw)}
}

func (c *Conn) Send(f *Frame) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.enc.Encode(f); err != nil {
		return err
	}
	return c.bw.Flush()
}

func (c *Conn) Recv() (*Frame, error) {
	f := new(Frame)
	if err := c.dec.Decode(f); err != nil {
		return nil, err
	}
	return f, nil
}

// CloseWrite signals end of input to the peer while replies can still arrive.
func (c *Conn) CloseWrite() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.w.Close()
}

func (c *Conn) Close() error {
	return errors.Join(c.CloseWrite(), c.r.Close())
}
