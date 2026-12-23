// Command transcribe runs whisper.cpp over one WAV or MP3 file without CGO.
//
// From the repository root:
//
//	go run ./script/transcribe -model models/whisper-small/model.bin audio.wav
//
// The runtime is loaded from -lib, $WHISPER_LIB or the Task-managed
// lib/whisper/<version>/<host> directory. The model comes from -model,
// $WHISPER_MODEL, or a catalog name installed by `tingly-infer setup`.
package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/media"
	"github.com/tingly-dev/tingly-infer/internal/whisperpack"
	"github.com/tingly-dev/tingly-infer/limitread"
	"github.com/tingly-dev/tingly-infer/whisper"
)

// One CLI invocation is bounded so a long local file cannot exhaust memory.
// whisper.cpp itself handles longer audio; the decoded buffer is the limit.
const (
	maxTranscribeSeconds = 30 * 60
	maxTranscribeSamples = maxTranscribeSeconds * whisper.SampleRate
	// A source may be 48 kHz before resampling to 16 kHz.
	maxSourceSamples = maxTranscribeSamples * 3
)

var maxTranscribeDuration = time.Duration(maxTranscribeSeconds) * time.Second

func main() {
	if err := run(os.Args[1:], os.Stdout, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, "transcribe:", err)
		os.Exit(1)
	}
}

func run(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("transcribe", flag.ContinueOnError)
	fs.SetOutput(stderr)
	lib := fs.String("lib", "", "whisper.cpp library file or directory (default lib/whisper/<version>/<host>-cpu, $WHISPER_LIB)")
	model := fs.String("model", "", "ggml model file, or a catalog name installed by setup ($WHISPER_MODEL)")
	lang := fs.String("lang", "", "language code such as en or zh; empty detects it")
	translate := fs.Bool("translate", false, "translate the speech to English")
	threads := fs.Int("threads", 0, "decoder threads; 0 keeps the library default")
	beam := fs.Int("beam", 0, "beam size; 0 uses greedy decoding")
	prompt := fs.String("prompt", "", "initial prompt that conditions the decoder")
	gpu := fs.Bool("gpu", false, "ask whisper.cpp for an accelerated backend")
	plain := fs.Bool("plain", false, "print only the transcript text")
	asJSON := fs.Bool("json", false, "print one JSON object instead of segment lines")
	timing := fs.Bool("timing", false, "print load, encode and decode timing to stderr")
	fs.Usage = func() {
		fmt.Fprintln(stderr, "usage: transcribe [flags] AUDIO")
		fmt.Fprintln(stderr, "AUDIO is a WAV or MP3 file; it is decoded to mono 16 kHz PCM.")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if fs.NArg() != 1 {
		fs.Usage()
		return errors.New("exactly one audio file is required")
	}
	if *plain && *asJSON {
		return errors.New("-plain and -json are mutually exclusive")
	}
	modelPath := resolveModel(firstNonEmpty(*model, os.Getenv("WHISPER_MODEL")))
	if modelPath == "" {
		return errors.New("no model: pass -model or set WHISPER_MODEL")
	}
	libPath := firstNonEmpty(*lib, os.Getenv("WHISPER_LIB"))
	if libPath == "" {
		libPath = whisperpack.Dir(hostTarget())
	}

	start := time.Now()
	library, err := whisper.Load(libPath)
	if err != nil {
		return fmt.Errorf("%w\nrun `task whisper:fetch` to install the pinned runtime, or pass -lib", err)
	}
	defer library.Close()
	loaded := time.Since(start)

	data, err := limitread.File(fs.Arg(0), 512<<20)
	if err != nil {
		return err
	}
	samples, rate, err := decodeAudio(data)
	if err != nil {
		return fmt.Errorf("%s: %w", fs.Arg(0), err)
	}
	if rate != whisper.SampleRate {
		samples = media.ResampleN(samples, rate, whisper.SampleRate, maxTranscribeSamples)
		if len(samples) == 0 {
			return fmt.Errorf("%s: audio cannot be resampled from %d Hz to %d Hz within the %s limit",
				fs.Arg(0), rate, whisper.SampleRate, maxTranscribeDuration)
		}
	}
	if len(samples) > maxTranscribeSamples {
		return fmt.Errorf("%s: audio exceeds the %s transcription limit", fs.Arg(0), maxTranscribeDuration)
	}
	audioDuration := time.Duration(float64(len(samples)) / whisper.SampleRate * float64(time.Second))

	start = time.Now()
	ctx, err := library.NewContext(modelPath, whisper.ContextParams{UseGPU: *gpu})
	if err != nil {
		return err
	}
	defer ctx.Close()
	modelLoaded := time.Since(start)
	params := whisper.Params{
		Language:      *lang,
		Translate:     *translate,
		Threads:       *threads,
		BeamSize:      *beam,
		InitialPrompt: *prompt,
	}
	start = time.Now()
	res, err := ctx.Transcribe(samples, params)
	if err != nil {
		return err
	}
	elapsed := time.Since(start)
	timings := ctx.Timings()

	if *timing {
		rtf := 0.0
		if audioDuration > 0 {
			rtf = elapsed.Seconds() / audioDuration.Seconds()
		}
		fmt.Fprintf(stderr, "library %s; model %s; language %s\n", library.Version(), modelPath, res.Language)
		fmt.Fprintf(stderr, "load library %s; load model %s; audio %s; transcribe %s (real-time factor %.2f)\n",
			loaded.Round(time.Millisecond), modelLoaded.Round(time.Millisecond),
			audioDuration.Round(time.Millisecond), elapsed.Round(time.Millisecond), rtf)
		fmt.Fprintf(stderr, "native timing: sample %s, encode %s, decode %s, batch %s, prompt %s\n",
			timings.Sample, timings.Encode, timings.Decode, timings.Batch, timings.Prompt)
	}

	switch {
	case *asJSON:
		return writeJSON(stdout, res, modelPath, library.Version(), audioDuration, elapsed, timings)
	case *plain:
		_, err := fmt.Fprintln(stdout, res.Text())
		return err
	default:
		for _, s := range res.Segments {
			if _, err := fmt.Fprintf(stdout, "[%s --> %s]  %s\n",
				formatTimestamp(s.Start), formatTimestamp(s.End), strings.TrimSpace(s.Text)); err != nil {
				return err
			}
		}
		if len(res.Segments) == 0 {
			fmt.Fprintln(stderr, "transcribe: no speech detected")
		}
		return nil
	}
}

// decodeAudio accepts the two formats internal/media decodes. A container it
// cannot read gets a direct message instead of an MP3 parser error. The MP3
// decoder's request-path cap is raised for this trusted local input.
func decodeAudio(data []byte) ([]float32, int, error) {
	if len(data) >= 12 && string(data[0:4]) == "RIFF" && string(data[8:12]) == "WAVE" {
		return media.DecodeWAVResampled(data, whisper.SampleRate, maxTranscribeSamples)
	}
	if len(data) >= 4 {
		switch string(data[0:4]) {
		case "fLaC":
			return nil, 0, errors.New("FLAC is not supported; convert to WAV or MP3")
		case "OggS":
			return nil, 0, errors.New("Ogg audio is not supported; convert to WAV or MP3")
		}
	}
	return media.DecodeMP3Limit(data, maxSourceSamples)
}

// resolveModel turns a catalog name into the file setup installs, and leaves
// a path untouched. A path that does not exist is returned so the loader names
// it in the error.
func resolveModel(s string) string {
	if s == "" {
		return ""
	}
	if _, err := os.Stat(s); err == nil {
		return s
	}
	root := os.Getenv("TINGLY_INFER_DIR")
	if root == "" {
		home, err := os.UserHomeDir()
		if err != nil {
			return s
		}
		root = filepath.Join(home, ".tingly-infer")
	}
	candidate := filepath.Join(root, "models", s, "model.bin")
	if _, err := os.Stat(candidate); err == nil {
		return candidate
	}
	return s
}

func hostTarget() string {
	profile := "cpu"
	return runtime.GOOS + "-" + runtime.GOARCH + "-" + profile
}

func firstNonEmpty(values ...string) string {
	for _, v := range values {
		if v != "" {
			return v
		}
	}
	return ""
}

func formatTimestamp(d time.Duration) string {
	if d < 0 {
		d = 0
	}
	h := d / time.Hour
	d -= h * time.Hour
	m := d / time.Minute
	d -= m * time.Minute
	s := d / time.Second
	d -= s * time.Second
	return fmt.Sprintf("%02d:%02d:%02d.%03d", h, m, s, d/time.Millisecond)
}

type jsonSegment struct {
	Start float64 `json:"start"`
	End   float64 `json:"end"`
	Text  string  `json:"text"`
}

type jsonTiming struct {
	SampleMS float64 `json:"sample_ms"`
	EncodeMS float64 `json:"encode_ms"`
	DecodeMS float64 `json:"decode_ms"`
	BatchMS  float64 `json:"batch_ms"`
	PromptMS float64 `json:"prompt_ms"`
}

type jsonResult struct {
	Model          string        `json:"model"`
	LibraryVersion string        `json:"library_version"`
	Language       string        `json:"language"`
	Text           string        `json:"text"`
	Segments       []jsonSegment `json:"segments"`
	AudioSeconds   float64       `json:"audio_seconds"`
	ElapsedSeconds float64       `json:"elapsed_seconds"`
	Timing         jsonTiming    `json:"timing"`
}

func writeJSON(w io.Writer, res whisper.Result, model, library string, audio, elapsed time.Duration, t whisper.Timings) error {
	out := jsonResult{
		Model: model, LibraryVersion: library, Language: res.Language, Text: res.Text(),
		Segments:     make([]jsonSegment, 0, len(res.Segments)),
		AudioSeconds: audio.Seconds(), ElapsedSeconds: elapsed.Seconds(),
		Timing: jsonTiming{
			SampleMS: durationMS(t.Sample), EncodeMS: durationMS(t.Encode), DecodeMS: durationMS(t.Decode),
			BatchMS: durationMS(t.Batch), PromptMS: durationMS(t.Prompt),
		},
	}
	for _, s := range res.Segments {
		out.Segments = append(out.Segments, jsonSegment{Start: s.Start.Seconds(), End: s.End.Seconds(), Text: s.Text})
	}
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(out)
}

func durationMS(d time.Duration) float64 {
	return float64(d) / float64(time.Millisecond)
}
