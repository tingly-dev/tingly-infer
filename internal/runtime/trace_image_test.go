package runtime

import (
	"context"
	"encoding/json"
	"errors"
	"slices"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/backend/sdcpp"
	"github.com/tingly-dev/tingly-infer/internal/observe"
)

// traceImageConfig is an image model with explicit sampling defaults, so the
// recorded numbers do not depend on the defaults of the fixture helper.
func traceImageConfig(t *testing.T, id string, queue, steps int) ModelConfig {
	t.Helper()
	cfg := imageConfig(t, id, 0, queue)
	cfg.Image.Defaults = ImageDefaults{
		Steps: steps, Width: 256, Height: 256, CFG: 2.5,
		MaxCount: 4, MaxWidth: 512, MaxHeight: 512, WorkingSetMiBPerMP: 1000,
	}
	return cfg
}

func newTraceImageManager(t *testing.T, cfg ModelConfig, open func(ImageSpec, CPUOptions) (*endpoint, error)) *Manager {
	t.Helper()
	m, err := newManager([]ModelConfig{cfg}, 0, &Manager{resolveImage: ResolveImageModel, openImage: open})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	return m
}

// captureImageSamples records every sample the request produces.
func captureImageSamples(t *testing.T) (context.Context, func() []observe.Sample) {
	t.Helper()
	var mu sync.Mutex
	var got []observe.Sample
	ctx := observe.WithObserver(t.Context(), func(s observe.Sample) {
		mu.Lock()
		defer mu.Unlock()
		got = append(got, s)
	})
	return ctx, func() []observe.Sample {
		mu.Lock()
		defer mu.Unlock()
		return slices.Clone(got)
	}
}

func solidImage(w, h int) sdcpp.Image {
	im := sdcpp.Image{Width: w, Height: h, Channels: 3, Pix: make([]byte, w*h*3)}
	for i := range im.Pix {
		im.Pix[i] = 128
	}
	return im
}

// A successful image request is one record carrying the queue, load, context,
// aggregated sampling and VAE stages, plus the numeric request parameters.
func TestTraceImageSuccessStages(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		observe.SetRing(observe.NewRing(4))
		defer observe.SetRing(nil)

		gen := func(_ context.Context, r sdcpp.Request, onStep func(sdcpp.Progress)) (sdcpp.Result, error) {
			onStep(sdcpp.Progress{Stage: "conditioning", Completed: 1, Total: 1})
			time.Sleep(3 * time.Millisecond)
			onStep(sdcpp.Progress{Stage: "sampling", Completed: 0, Total: int64(r.Steps)})
			time.Sleep(2 * time.Millisecond)
			onStep(sdcpp.Progress{Stage: "sampling", Completed: int64(r.Steps), Total: int64(r.Steps), StepSeconds: .002})
			time.Sleep(time.Millisecond)
			onStep(sdcpp.Progress{Stage: "vae_decode", Completed: 0, Total: 1})
			time.Sleep(4 * time.Millisecond)
			images := make([]sdcpp.Image, r.Count)
			for i := range images {
				images[i] = solidImage(r.Width, r.Height)
			}
			return sdcpp.Result{Images: images, Seed: 7}, nil
		}
		cfg := traceImageConfig(t, "img", 1, 4)
		m := newTraceImageManager(t, cfg, func(spec ImageSpec, o CPUOptions) (*endpoint, error) {
			return newImageEndpoint(spec, o, "fake", gen, func() error { return nil }), nil
		})
		ctx, samples := captureImageSamples(t)
		ctx = observe.WithRequestID(ctx, "img-ok-1")
		res, err := m.GenerateImage(ctx, "img", ImageRequest{Prompt: "a cat", NegativePrompt: "blurry", Count: 2})
		if err != nil {
			t.Fatal(err)
		}
		if len(res.Images) != 2 {
			t.Fatalf("images: %+v", res)
		}
		got := samples()
		if len(got) != 1 {
			t.Fatalf("samples: %+v", got)
		}
		s := got[0]
		if !s.Image || s.Outcome != "ok" || s.RequestID != "img-ok-1" || s.Model != "img" {
			t.Fatalf("record: %+v", s)
		}
		if s.Width != 256 || s.Height != 256 || s.Steps != 4 || s.CFG != 2.5 || s.Count != 2 || s.Images != 2 {
			t.Fatalf("parameters: %+v", s)
		}
		// synctest advances virtual time only at sleeps, so the boundaries
		// are stable lower bounds: conditioning 3 ms, two steps 2 ms, VAE 4 ms.
		if s.Context < 3 || s.Sampling < 2 || s.VAE < 4 {
			t.Fatalf("stages: %+v", s)
		}
		if s.Total <= 0 || s.Load < 0 || s.Queue < 0 {
			t.Fatalf("totals: %+v", s)
		}
		enabled, _, stored, _, records := observe.Requests()
		if !enabled || stored != 1 || len(records) != 1 || records[0].RequestID != "img-ok-1" {
			t.Fatalf("ring: %v %d %+v", enabled, stored, records)
		}
	})
}

// Cancelling in the middle of sampling still produces one record that keeps
// the context and sampling time already spent and no VAE stage.
func TestTraceImageCancelMidSteps(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		observe.SetRing(observe.NewRing(4))
		defer observe.SetRing(nil)

		started := make(chan struct{})
		gen := func(ctx context.Context, r sdcpp.Request, onStep func(sdcpp.Progress)) (sdcpp.Result, error) {
			onStep(sdcpp.Progress{Stage: "conditioning", Completed: 1, Total: 1})
			time.Sleep(2 * time.Millisecond)
			onStep(sdcpp.Progress{Stage: "sampling", Completed: 1, Total: int64(r.Steps), StepSeconds: .01})
			close(started)
			<-ctx.Done()
			return sdcpp.Result{}, ctx.Err()
		}
		cfg := traceImageConfig(t, "img", 1, 4)
		m := newTraceImageManager(t, cfg, func(spec ImageSpec, o CPUOptions) (*endpoint, error) {
			return newImageEndpoint(spec, o, "fake", gen, func() error { return nil }), nil
		})
		ctx, samples := captureImageSamples(t)
		ctx, cancel := context.WithCancel(ctx)
		done := make(chan error, 1)
		go func() {
			_, err := m.GenerateImage(ctx, "img", ImageRequest{Prompt: "slow"})
			done <- err
		}()
		<-started
		cancel()
		if err := <-done; !errors.Is(err, context.Canceled) {
			t.Fatalf("cancel: %v", err)
		}
		got := samples()
		if len(got) != 1 {
			t.Fatalf("samples: %+v", got)
		}
		s := got[0]
		if s.Outcome != "canceled" || !s.Image || s.Images != 0 || s.VAE != 0 {
			t.Fatalf("record: %+v", s)
		}
		if s.Context < 2 || s.Sampling < 10 {
			t.Fatalf("partial stages: %+v", s)
		}
		enabled, _, stored, _, records := observe.Requests()
		if !enabled || stored != 1 || len(records) != 1 || records[0].Outcome != "canceled" {
			t.Fatalf("ring: %v %d %+v", enabled, stored, records)
		}
	})
}

// A failed cold load records the load wait and the error outcome instead of
// leaving the request invisible.
func TestTraceImageLoadFailure(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		observe.SetRing(observe.NewRing(4))
		defer observe.SetRing(nil)

		cfg := traceImageConfig(t, "img", 1, 2)
		m := newTraceImageManager(t, cfg, func(ImageSpec, CPUOptions) (*endpoint, error) {
			time.Sleep(3 * time.Millisecond)
			return nil, errors.New("reservation refused")
		})
		ctx, samples := captureImageSamples(t)
		ctx = observe.WithRequestID(ctx, "img-load-1")
		// A cold-load rejection happens before runImage normalises the
		// request, so beginImageTrace must still record the effective
		// strength default for an edit.
		initPNG := testPNG(t, 64, 64, nil)
		if _, err := m.GenerateImage(ctx, "img", ImageRequest{Prompt: "cat", InitImage: initPNG}); err == nil {
			t.Fatal("load failure accepted")
		}
		got := samples()
		if len(got) != 1 {
			t.Fatalf("samples: %+v", got)
		}
		s := got[0]
		if s.Outcome != "error" || !s.Image || s.Model != "img" || s.RequestID != "img-load-1" {
			t.Fatalf("record: %+v", s)
		}
		if s.Load < 3 || s.Width != 256 || s.Steps != 2 {
			t.Fatalf("record: %+v", s)
		}
		if !s.InitImage || s.Strength != defaultImageStrength {
			t.Fatalf("edit fields: %+v", s)
		}
		enabled, _, stored, _, records := observe.Requests()
		if !enabled || stored != 1 || len(records) != 1 || records[0].Outcome != "error" {
			t.Fatalf("ring: %v %d %+v", enabled, stored, records)
		}
	})
}

// A queue rejection while another request holds the only slot is recorded as
// busy with the queue wait it spent before being turned away.
func TestTraceImageAdmissionRejected(t *testing.T) {
	observe.SetRing(observe.NewRing(4))
	defer observe.SetRing(nil)

	f := &fakeImage{}
	cfg := traceImageConfig(t, "img", 0, 1)
	m := newFakeImageManager(t, f, cfg)
	gate := make(chan struct{})
	f.mu.Lock()
	f.gate = gate
	f.mu.Unlock()
	var once sync.Once
	release := func() { once.Do(func() { close(gate) }) }
	defer release()

	ctx, samples := captureImageSamples(t)
	first := make(chan error, 1)
	go func() {
		_, err := m.GenerateImage(ctx, "img", ImageRequest{Prompt: "first"})
		first <- err
	}()
	deadline := time.Now().Add(2 * time.Second)
	for f.count() == 0 && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	if f.count() != 1 {
		t.Fatal("first request did not reach the engine")
	}
	if _, err := m.GenerateImage(ctx, "img", ImageRequest{Prompt: "second"}); !errors.Is(err, ErrBusy) {
		t.Fatalf("rejection: %v", err)
	}
	release()
	if err := <-first; err != nil {
		t.Fatal(err)
	}
	got := samples()
	if len(got) != 2 {
		t.Fatalf("samples: %+v", got)
	}
	var busy, ok observe.Sample
	for _, s := range got {
		switch s.Outcome {
		case "busy":
			busy = s
		case "ok":
			ok = s
		}
	}
	if !busy.Image || busy.Images != 0 || busy.Total <= 0 {
		t.Fatalf("busy record: %+v", busy)
	}
	if !ok.Image || ok.Outcome != "ok" || ok.Images != 1 {
		t.Fatalf("ok record: %+v", ok)
	}
	enabled, _, stored, _, records := observe.Requests()
	if !enabled || stored != 2 || len(records) != 2 {
		t.Fatalf("ring: %v %d %+v", enabled, stored, records)
	}
}

// A request rejected before it reaches the endpoint keeps the model defaults
// filled at the Manager entry, so the record still names the effective size.
func TestTraceImagePolicyRejectionKeepsDefaults(t *testing.T) {
	observe.SetRing(observe.NewRing(4))
	defer observe.SetRing(nil)

	f := &fakeImage{}
	m := newFakeImageManager(t, f, traceImageConfig(t, "img", 1, 4))
	ctx, samples := captureImageSamples(t)
	if _, err := m.GenerateImage(ctx, "img", ImageRequest{Prompt: "cat", Width: 17}); !errors.Is(err, ErrPolicy) {
		t.Fatalf("policy rejection: %v", err)
	}
	got := samples()
	if len(got) != 1 {
		t.Fatalf("samples: %+v", got)
	}
	s := got[0]
	if s.Outcome != "error" || !s.Image || s.Width != 17 || s.Height != 256 || s.Steps != 4 || s.CFG != 2.5 || s.Count != 1 {
		t.Fatalf("record: %+v", s)
	}
}

// An unknown model is a pre-route rejection too; it gets one record rather
// than disappearing.
func TestTraceImageUnknownModel(t *testing.T) {
	observe.SetRing(observe.NewRing(4))
	defer observe.SetRing(nil)

	f := &fakeImage{}
	m := newFakeImageManager(t, f, traceImageConfig(t, "img", 1, 2))
	ctx, samples := captureImageSamples(t)
	if _, err := m.GenerateImage(ctx, "missing", ImageRequest{Prompt: "cat"}); err == nil {
		t.Fatal("unknown model accepted")
	}
	got := samples()
	if len(got) != 1 {
		t.Fatalf("samples: %+v", got)
	}
	if s := got[0]; !s.Image || s.Outcome != "error" || s.Model != "missing" {
		t.Fatalf("record: %+v", s)
	}
}

// The image record and ring never carry prompt or negative-prompt text.
func TestTraceImageRedaction(t *testing.T) {
	observe.SetRing(observe.NewRing(4))
	defer observe.SetRing(nil)

	const prompt = "CANARY-IMAGE-PROMPT-do-not-leak"
	const negative = "CANARY-NEGATIVE-do-not-leak"
	f := &fakeImage{}
	m := newFakeImageManager(t, f, traceImageConfig(t, "img", 1, 2))
	ctx, samples := captureImageSamples(t)
	if _, err := m.GenerateImage(ctx, "img", ImageRequest{Prompt: prompt, NegativePrompt: negative}); err != nil {
		t.Fatal(err)
	}
	got := samples()
	if len(got) != 1 {
		t.Fatalf("samples: %+v", got)
	}
	sample, err := json.Marshal(got[0])
	if err != nil {
		t.Fatal(err)
	}
	_, _, _, _, records := observe.Requests()
	ring, err := json.Marshal(records)
	if err != nil {
		t.Fatal(err)
	}
	for _, secret := range []string{prompt, negative} {
		if strings.Contains(string(sample), secret) || strings.Contains(string(ring), secret) {
			t.Fatalf("record leaked %q: %s %s", secret, sample, ring)
		}
	}
	if got[0].Width != 256 || got[0].Steps != 2 || got[0].CFG != 2.5 || got[0].Count != 1 {
		t.Fatalf("numeric parameters lost: %+v", got[0])
	}
}

// An edit request carries its init/mask flags and effective strength in one
// record, without any image bytes.
func TestTraceImageEditFields(t *testing.T) {
	observe.SetRing(observe.NewRing(4))
	defer observe.SetRing(nil)

	f := &fakeImage{}
	m := newFakeImageManager(t, f, traceImageConfig(t, "img", 1, 2))
	ctx, samples := captureImageSamples(t)
	png := testPNG(t, 64, 64, nil)
	if _, err := m.GenerateImage(ctx, "img", ImageRequest{Prompt: "edit", InitImage: png, Strength: .5}); err != nil {
		t.Fatal(err)
	}
	if _, err := m.GenerateImage(ctx, "img", ImageRequest{Prompt: "inpaint", InitImage: png, Mask: png}); err != nil {
		t.Fatal(err)
	}
	got := samples()
	if len(got) != 2 {
		t.Fatalf("samples: %+v", got)
	}
	if !got[0].InitImage || got[0].Inpaint || got[0].Strength != .5 {
		t.Fatalf("edit record: %+v", got[0])
	}
	if !got[1].InitImage || !got[1].Inpaint || got[1].Strength != defaultImageStrength {
		t.Fatalf("inpaint record: %+v", got[1])
	}
	_, _, _, _, records := observe.Requests()
	blob, err := json.Marshal(records)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(blob), string(png[:8])) {
		t.Fatal("ring carries image bytes")
	}
}
