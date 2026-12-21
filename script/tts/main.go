// Command tts is a minimal llama.cpp text-to-speech demo.
//
// It drives the libmtmd audio-generation helper through the self-owned llama
// binding: the backbone samples semantic tokens, the projector turns them into
// codec codes and PCM, and the helper returns a 16-bit WAV file. No Python and
// no CGO are involved at run time.
//
// The workflow assumes a TTS model whose converter wrote no "tts" chat
// template, so the prompt is the text itself. Qwen3-TTS is the reference:
//
//	go run ./script/tts -lib lib/b13368/linux-amd64-cpu \
//	  -m Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf \
//	  -mm mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf \
//	  -speaker benchmark/media/audio-quick-brown-fox.wav \
//	  -speaker-text "The quick brown fox jumps over the lazy dog." \
//	  -p "Hello from tingly infer." -o .local/tts.wav
package main

import (
	"flag"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"runtime"
	"time"

	"github.com/tingly-dev/tingly-infer/llama"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "tts:", err)
		os.Exit(1)
	}
}

func run() error {
	var (
		libPath     = flag.String("lib", "auto", "llama.cpp directory or libllama path (auto resolves lib/<pin>/<host>)")
		modelPath   = flag.String("m", "", "backbone GGUF")
		mmprojPath  = flag.String("mm", "", "mmproj GGUF with the audio generator")
		text        = flag.String("p", "Hello world", "text to speak")
		lang        = flag.String("lang", "english", "language hint")
		voice       = flag.String("voice", "", "predefined voice name")
		speaker     = flag.String("speaker", "", "speaker reference WAV")
		speakerText = flag.String("speaker-text", "", "transcript of the speaker reference")
		out         = flag.String("o", ".local/tts.wav", "output WAV")
		maxFrames   = flag.Int("n", 0, "maximum audio frames (0 = model limit)")
		threads     = flag.Int("threads", 0, "CPU threads (0 = llama.cpp default)")
		ngl         = flag.Int("ngl", 0, "layers to offload to GPU")
		ctxSize     = flag.Int("c", 8192, "context size")
		temp        = flag.Float64("temp", 0.9, "backbone sampling temperature; 0 = greedy")
		topK        = flag.Int("top-k", 50, "backbone top-k")
		topP        = flag.Float64("top-p", 0.9, "backbone top-p")
		seed        = flag.Uint64("seed", 0, "sampling seed (0 = random)")
	)
	flag.Parse()
	explicit := map[string]bool{}
	flag.Visit(func(f *flag.Flag) { explicit[f.Name] = true })

	if *modelPath == "" || *mmprojPath == "" {
		return fmt.Errorf("both -m and -mm are required")
	}
	if *voice != "" && *speaker != "" {
		return fmt.Errorf("-voice and -speaker cannot be used together")
	}
	if *seed > math.MaxUint32 {
		return fmt.Errorf("-seed must fit in uint32")
	}
	lib := *libPath
	if lib == "auto" {
		resolved, err := autoLib()
		if err != nil {
			return err
		}
		lib = resolved
	}

	start := time.Now()
	library, err := llama.New(llama.Options{LibraryPath: lib})
	if err != nil {
		return err
	}
	defer library.Close()

	mp, err := library.DefaultModelParams()
	if err != nil {
		return err
	}
	mp.NGpuLayers = int32(*ngl)
	model, err := library.LoadModel(*modelPath, mp)
	if err != nil {
		return err
	}
	defer model.Free()

	cp, err := library.DefaultContextParams()
	if err != nil {
		return err
	}
	cp.NCtx = uint32(*ctxSize)
	cp.NThreads = int32(*threads)
	cp.NThreadsBatch = int32(*threads)
	cp.Embeddings = true
	ctx, err := library.NewContext(model, cp)
	if err != nil {
		return err
	}
	defer ctx.Free()

	mtmd, err := library.MTMD()
	if err != nil {
		return err
	}
	proj, err := mtmd.LoadProjector(model, *mmprojPath, mtmd.DefaultProjectorParams())
	if err != nil {
		return err
	}
	defer proj.Free()

	info, err := proj.AudioGenInfo()
	if err != nil {
		return err
	}
	if info.Type == llama.MtmdGenAudioTypeNone {
		return fmt.Errorf("mmproj does not support audio generation")
	}

	var speakerBitmap *llama.Bitmap
	switch {
	case *voice != "":
		speakerBitmap, err = proj.Voice(*voice)
	case *speaker != "":
		speakerBitmap, err = proj.BitmapFromFile(*speaker)
	}
	if err != nil {
		return err
	}
	if speakerBitmap != nil {
		defer speakerBitmap.Free()
	}

	gen, err := library.NewAudioGen(ctx, proj)
	if err != nil {
		return err
	}
	defer gen.Free()

	nEmbd, err := model.NEmbd()
	if err != nil {
		return err
	}
	if *seed == 0 {
		*seed = uint64(rand.Uint32())
	}
	seed32 := uint32(*seed)

	sampler, err := library.NewSamplerChain()
	if err != nil {
		return err
	}
	defer sampler.Free()
	for _, part := range []func() (*llama.Sampler, error){
		func() (*llama.Sampler, error) { return library.NewTopKSampler(int32(*topK)) },
		func() (*llama.Sampler, error) { return library.NewTopPSampler(float32(*topP), 1) },
		func() (*llama.Sampler, error) { return library.NewTempSampler(float32(*temp)) },
		func() (*llama.Sampler, error) { return library.NewDistSampler(seed32) },
	} {
		s, err := part()
		if err != nil {
			return err
		}
		if err := sampler.Add(s); err != nil {
			return err
		}
	}

	in := llama.AudioGenInput{
		Prompt:         *text,
		Lang:           *lang,
		SpeakerRef:     speakerBitmap,
		SpeakerRefText: *speakerText,
		Seed:           &seed32,
	}
	if explicit["top-k"] {
		v := int32(*topK)
		in.TopK = &v
	}
	if explicit["top-p"] {
		v := float32(*topP)
		in.TopP = &v
	}
	if err := gen.SetInput(in); err != nil {
		return err
	}

	promptStart := time.Now()
	for {
		remaining, err := gen.StepPrompt(ctx.NBatch())
		if err != nil {
			return err
		}
		if remaining == 0 {
			break
		}
	}
	promptTime := time.Since(promptStart)

	genStart := time.Now()
	sampled, err := ctx.Sample(sampler, -1)
	if err != nil {
		return err
	}
	hState, err := ctx.EmbeddingsIth(-1, nEmbd)
	if err != nil {
		return err
	}
	limit := gen.MaxFrames()
	if *maxFrames > 0 {
		limit = *maxFrames
	} else if limit <= 0 {
		// The pipeline stops by itself; keep a bound only for the loop.
		limit = math.MaxInt32
	}
	frames := 0
	for frames < limit {
		next, stop, err := gen.StepGen(sampled, hState)
		if err != nil {
			return err
		}
		if stop {
			break
		}
		if next == nil {
			break
		}
		frames++
		hState = next
		sampled, err = ctx.Sample(sampler, -1)
		if err != nil {
			return err
		}
	}
	genTime := time.Since(genStart)

	wav, rate, samples, err := gen.Output()
	if err != nil {
		return err
	}
	if len(wav) == 0 {
		return fmt.Errorf("no audio was generated")
	}
	if err := os.MkdirAll(filepath.Dir(*out), 0o755); err != nil {
		return err
	}
	if err := os.WriteFile(*out, wav, 0o644); err != nil {
		return err
	}

	audioSeconds := 0.0
	if rate > 0 {
		audioSeconds = float64(samples) / float64(rate)
	}
	total := time.Since(start)
	fmt.Printf("model: %s (%s, %d Hz, %d ch)\n", *modelPath, info.Type, info.SampleRate, info.Channels)
	fmt.Printf("seed: %d, frames: %d\n", seed32, frames)
	fmt.Printf("prompt: %s, generation: %s, total: %s\n", promptTime.Round(time.Millisecond), genTime.Round(time.Millisecond), total.Round(time.Millisecond))
	fmt.Printf("audio: %.2f s (%.2fx realtime), wrote %s (%d bytes)\n", audioSeconds, ratio(audioSeconds, total.Seconds()), *out, len(wav))
	return nil
}

func ratio(audio, wall float64) float64 {
	if wall <= 0 {
		return math.Inf(1)
	}
	return audio / wall
}

func autoLib() (string, error) {
	root, err := repoRoot()
	if err != nil {
		return "", err
	}
	host, err := hostTarget()
	if err != nil {
		return "", err
	}
	return filepath.Join(root, "lib", llama.LlamaCPPVersion, host), nil
}

func repoRoot() (string, error) {
	dir, err := os.Getwd()
	if err != nil {
		return "", err
	}
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir, nil
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return "", fmt.Errorf("go.mod not found; pass -lib explicitly")
		}
		dir = parent
	}
}

func hostTarget() (string, error) {
	switch runtime.GOOS {
	case "darwin":
		if runtime.GOARCH != "arm64" {
			return "", fmt.Errorf("darwin/%s has no pinned llama.cpp runtime", runtime.GOARCH)
		}
		return "darwin-arm64-metal", nil
	case "windows", "linux":
		return runtime.GOOS + "-" + runtime.GOARCH + "-cpu", nil
	default:
		return "", fmt.Errorf("unsupported host %s/%s", runtime.GOOS, runtime.GOARCH)
	}
}
