package runtime

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"sync"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/backend/llamacpp"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/isolate"
	applog "github.com/tingly-dev/tingly-infer/internal/log"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	vdev "github.com/tingly-dev/tingly-infer/internal/vdevice"
)

// workerOpen loads the model of a worker. Tests replace it with a fake.
var workerOpen = openWorkerModel

// workerOpenImage loads the image model of a worker, independently of the
// text fake.
var workerOpenImage = loadImageModel

// workerOpenSpeech loads the whisper model of a worker.
var workerOpenSpeech = openSpeechWorker

// openWorkerModel resolves the file again and refuses a file that changed
// since the host registered it. The projector is re-hashed too, so a swap
// between the host's check and the child's load is caught.
func openWorkerModel(req workerLoad) (*endpoint, error) {
	if req.Timing {
		req.Options.SetTiming(true)
	}
	spec, err := resolveCheckpoint(req.Path, req.Options, false)
	if err != nil {
		return nil, err
	}
	if spec.SHA256 != req.SHA256 || spec.TemplateSHA != req.TemplateSHA || spec.Identity != req.Identity {
		return nil, errors.New("registered model, template or projector changed, reload the configuration")
	}
	if req.Options.VDevice != "" {
		if _, err := vdev.OpenWorker(req.Options.VDevice, req.Life); err != nil {
			return nil, err
		}
		req.Options.simWorker = true
	}
	return loadEndpoint(req.Path, spec, req.Options)
}

// worker is the child side: one endpoint, loaded once.
type worker struct {
	mu      sync.Mutex
	ep      *endpoint
	loading bool
}

func (w *worker) endpoint() *endpoint {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.ep
}

func (w *worker) status() []byte {
	ep := w.endpoint()
	if ep == nil {
		return nil
	}
	b, _ := json.Marshal(ep.status())
	return b
}

func (w *worker) control(ctx context.Context, method string, body []byte) ([]byte, error) {
	switch method {
	case "load":
		var req workerLoad
		if err := json.Unmarshal(body, &req); err != nil {
			return nil, err
		}
		if req.Options.Isolation != nil {
			return nil, errors.New("worker cannot isolate again")
		}
		// Pings read the status while the weights load, so do not hold mu.
		w.mu.Lock()
		busy := w.ep != nil || w.loading
		w.loading = true
		w.mu.Unlock()
		if busy {
			return nil, errors.New("worker already loaded a model")
		}
		var ep *endpoint
		var err error
		switch {
		case req.Image != nil:
			if err := VerifyImageSpec(req.Image.Spec); err != nil {
				w.mu.Lock()
				w.loading = false
				w.mu.Unlock()
				return nil, err
			}
			ep, err = workerOpenImage(req.Image.Spec, req.Image.Options)
		case req.Speech != nil:
			if err := VerifySpeechSpec(req.Speech.Spec); err != nil {
				w.mu.Lock()
				w.loading = false
				w.mu.Unlock()
				return nil, err
			}
			ep, err = workerOpenSpeech(req.Speech.Spec, req.Speech.Options)
		default:
			ep, err = workerOpen(req)
		}
		w.mu.Lock()
		w.ep, w.loading = ep, false
		w.mu.Unlock()
		if err != nil {
			return nil, err
		}
		return json.Marshal(ep.status())
	case "devices":
		var lib string
		if err := json.Unmarshal(body, &lib); err != nil {
			return nil, err
		}
		devices, err := llamacpp.Devices(lib)
		if err != nil {
			return nil, err
		}
		out := make([]probedDevice, len(devices))
		for i, g := range devices {
			out[i] = probedDevice{Name: g.Name, Backend: g.Backend, Description: g.Description, FreeBytes: g.FreeBytes, TotalBytes: g.TotalBytes}
		}
		return json.Marshal(out)
	case "forget":
		var req forgetRequest
		if err := json.Unmarshal(body, &req); err != nil {
			return nil, err
		}
		ep := w.endpoint()
		if ep == nil {
			return nil, nil
		}
		switch req.Kind {
		case "identity":
			return nil, ep.forgetIdentity(req.Identity)
		case "session":
			return nil, ep.forgetSession(req.Owner, req.Key, req.Identity)
		case "prefixes":
			return nil, ep.forgetPrefixes(req.Scope)
		}
	}
	return nil, fmt.Errorf("unknown worker call %q", method)
}

func (w *worker) chat(ctx context.Context, req *isolate.ChatRequest, send func(*isolate.Event) error) (*isolate.Reply, error) {
	ep := w.endpoint()
	if ep == nil {
		return nil, fmt.Errorf("%w: worker has no model", ErrClosed)
	}
	opt := req.ChatOptions()
	var emit func(string) error
	if req.Text {
		emit = func(text string) error { return send(&isolate.Event{Kind: isolate.EventText, Text: text}) }
	}
	if req.Tools {
		opt.OnToolCall = func(i int, c contracts.ToolCall) error {
			return send(&isolate.Event{Kind: isolate.EventTool, Index: i, Call: &c})
		}
	}
	if req.Blocks {
		opt.OnBlock = func(ev contracts.BlockEvent) error { return send(&isolate.Event{Kind: isolate.EventBlock, Block: &ev}) }
	}
	contracts.BindStart(&opt, func() error { return send(&isolate.Event{Kind: isolate.EventStart}) })
	reply := &isolate.Reply{}
	ctx = observe.WithRequestID(ctx, req.RequestID)
	ctx = observe.WithObserver(ctx, func(s observe.Sample) { reply.Sample = s })
	res, err := ep.run(ctx, req.Messages, opt, emit, contracts.SessionRequest{Key: req.Key, Owner: req.Owner, Publish: func(k string) { reply.Session = k }})
	reply.Result, reply.Status = res, w.status()
	return reply, err
}

// image runs one image job on the worker's sd.cpp context. Progress events
// feed the host's callback and its hang watchdog.
func (w *worker) image(ctx context.Context, req *isolate.ImageRequest, send func(*isolate.Event) error) (*isolate.ImageReply, error) {
	ep := w.endpoint()
	if ep == nil {
		return nil, fmt.Errorf("%w: worker has no model", ErrClosed)
	}
	sreq := ImageRequest{
		Prompt: req.Prompt, NegativePrompt: req.NegativePrompt,
		Width: req.Width, Height: req.Height, Steps: req.Steps,
		CFG: req.CFG, FlowShift: req.FlowShift,
		Sampler: req.Sampler, Scheduler: req.Scheduler, Count: req.Count,
		InitImage: req.InitImage, Mask: req.Mask, Strength: req.Strength,
	}
	if req.SeedSet {
		seed := req.Seed
		sreq.Seed = &seed
	}
	sreq.OnProgress = func(p ImageProgress) {
		send(&isolate.Event{Kind: isolate.EventImage, Image: &isolate.ImageProgress{
			Stage: p.Stage, Step: p.Step, Steps: p.Steps, Pass: p.Pass, StepSeconds: p.StepSeconds,
		}})
	}
	res, err := ep.runImage(ctx, sreq)
	if err != nil {
		return nil, err
	}
	reply := &isolate.ImageReply{Seed: res.Seed}
	for _, im := range res.Images {
		reply.Images = append(reply.Images, isolate.Image{PNG: im.PNG, Width: im.Width, Height: im.Height})
	}
	return reply, nil
}

// embed runs one embedding batch on the worker's model. Progress ticks from
// the native path reach the host's watchdog through the handler's send
// channel. Texts cross the wire verbatim under the passthrough policy.
func (w *worker) embed(ctx context.Context, req *isolate.EmbedRequest, _ func(*isolate.Event) error) (*isolate.EmbedReply, error) {
	ep := w.endpoint()
	if ep == nil {
		return nil, fmt.Errorf("%w: worker has no model", ErrClosed)
	}
	if req.Prefix != "" && req.Prefix != isolate.PrefixPassthrough {
		return nil, fmt.Errorf("%w: embedding prefix policy %q", ErrUnsupported, req.Prefix)
	}
	if req.Pooling != "" && ep.spec.Pooling != req.Pooling {
		return nil, fmt.Errorf("%w: worker model pools %q, host expects %q", ErrUnsupported, ep.spec.Pooling, req.Pooling)
	}
	reply := &isolate.EmbedReply{}
	ctx = observe.WithRequestID(ctx, req.RequestID)
	ctx = observe.WithObserver(ctx, func(s observe.Sample) { reply.Sample = s })
	vectors, usage, err := ep.runEmbed(ctx, req.Texts)
	if err != nil {
		return nil, err
	}
	if req.Dim > 0 {
		for i, vec := range vectors {
			if len(vec) != req.Dim {
				return nil, fmt.Errorf("%w: vector %d width %d, host expects %d", contracts.ErrBackend, i, len(vec), req.Dim)
			}
		}
	}
	reply.Vectors, reply.PromptTokens = vectors, usage.InputTokens
	return reply, nil
}

// transcribe runs one whole-file transcription on the worker's whisper
// context. Progress frames are sent only when whisper.cpp polls its abort
// callback (the native liveness signal): an unconditional ticker would keep
// the host watchdog from killing a hung native call or a decoder stuck before
// the native call starts.
func (w *worker) transcribe(ctx context.Context, req *isolate.TranscribeRequest, send func(*isolate.Event) error) (*isolate.TranscribeReply, error) {
	ep := w.endpoint()
	if ep == nil || ep.speech == nil {
		return nil, fmt.Errorf("%w: worker has no speech model", ErrClosed)
	}
	ctx = observe.WithRequestID(ctx, req.RequestID)
	progress := ep.speech.progress
	stop := make(chan struct{})
	defer close(stop)
	go func() {
		if progress == nil {
			return
		}
		t := time.NewTicker(isolate.ProgressEvery)
		defer t.Stop()
		last := progress()
		for {
			select {
			case <-t.C:
				cur := progress()
				if cur == last {
					continue
				}
				last = cur
				if err := send(&isolate.Event{Kind: isolate.EventProgress}); err != nil {
					return
				}
			case <-stop:
				return
			}
		}
	}()
	var translate *bool
	if req.TranslateSet {
		v := req.Translate
		translate = &v
	}
	res, err := ep.transcribe(ctx, SpeechRequest{
		Audio: req.Audio, Language: req.Language, Prompt: req.Prompt,
		Translate: translate, Temperature: req.Temperature,
	})
	if err != nil {
		return nil, err
	}
	out := &isolate.TranscribeReply{Text: res.Text, Language: res.Language, Task: res.Task, Audio: res.Audio}
	for _, s := range res.Segments {
		out.Segments = append(out.Segments, isolate.TranscribeSegment{Text: s.Text, Start: s.Start, End: s.End})
	}
	return out, nil
}

// errorDetail attaches a structured image probe result to a failed load, so
// the host can report it in status and /healthz.
func errorDetail(err error) []byte {
	var pe *imageProbeError
	if errors.As(err, &pe) {
		b, _ := json.Marshal(pe.probe)
		return b
	}
	var overflow *contracts.ContextOverflowError
	if errors.As(err, &overflow) {
		b, _ := json.Marshal(overflow)
		return b
	}
	return nil
}

// serveWorker runs the child until the host closes the channel, then
// releases the model so that offloaded KV files are removed.
func serveWorker() int {
	workerProcess.Store(true)
	_ = applog.SetupFromEnv(os.Stderr)
	conn, token, err := isolate.Open()
	if err != nil {
		applog.Error(context.Background(), "worker_open_failed", "error", err)
		return 2
	}
	w := &worker{}
	err = isolate.Serve(conn, token, isolate.Handler{Control: w.control, Chat: w.chat, Image: w.image, Embed: w.embed, Transcribe: w.transcribe, Status: w.status, Code: errorCode, Detail: errorDetail}, 5*time.Second)
	// The host closes the channel on idle unloading, reload and drain; that
	// EOF is a normal worker exit, not a failure.
	if err != nil && !errors.Is(err, io.EOF) && !errors.Is(err, io.ErrClosedPipe) && !errors.Is(err, os.ErrClosed) {
		applog.Error(context.Background(), "worker_serve_failed", "error", err)
	}
	if ep := w.endpoint(); ep != nil {
		done := make(chan struct{})
		go func() { ep.close(); close(done) }()
		select {
		case <-done:
		case <-time.After(10 * time.Second):
		}
	}
	conn.Close()
	return 0
}
