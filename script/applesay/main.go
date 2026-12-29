//go:build darwin

// Command applesay renders text with Apple AVSpeechSynthesizer into a WAV file
// without any model, library or server. It is the manual counterpart of
// `go test ./apple` for validating a Mac checkout:
//
//	go run ./script/applesay -voices
//	go run ./script/applesay -text "Hello from Tingly Infer" -out hello.wav
//	go run ./script/applesay -text-file speech.txt -lang en-US -rate 0.45 -out speech.wav
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"github.com/tingly-dev/tingly-infer/internal/atomicfile"
	"github.com/tingly-dev/tingly-infer/limitread"
	"os"
	"runtime"

	"github.com/tingly-dev/tingly-infer/apple"
)

// init pins the main goroutine to the process main thread. AVSpeechSynthesizer
// delivers its buffers and didFinish on the main thread, and Synthesize called
// there pumps that run loop itself; a LockOSThread inside main would only hold
// if the goroutine had not yet moved off the main thread.
func init() { runtime.LockOSThread() }

func main() {

	text := flag.String("text", "", "text to synthesize")
	textFile := flag.String("text-file", "", "read the text from this file instead of -text")
	out := flag.String("out", "", "output WAV path")
	voice := flag.String("voice", "", "voice identifier; overrides -lang")
	lang := flag.String("lang", "", "BCP-47 language such as en-US")
	rate := flag.Float64("rate", float64(apple.DefaultSpeechRate), "speech rate in [0,1]")
	pitch := flag.Float64("pitch", float64(apple.DefaultSpeechPitch), "pitch multiplier in [0.5,2]")
	volume := flag.Float64("volume", float64(apple.DefaultSpeechVolume), "volume in [0,1]")
	timeout := flag.Duration("timeout", apple.DefaultSpeechTimeout, "synthesis timeout")
	listVoices := flag.Bool("voices", false, "list installed voices and exit")
	asJSON := flag.Bool("json", false, "print the result as JSON")
	flag.Parse()

	ctx, cancel := context.WithTimeout(context.Background(), *timeout)
	defer cancel()

	if *listVoices {
		engine, err := apple.NewSpeech(apple.SpeechOptions{})
		if err != nil {
			fatal(err)
		}
		voices, err := engine.Voices(ctx)
		if err != nil {
			fatal(err)
		}
		printVoices(voices, *asJSON)
		return
	}

	input := *text
	if *textFile != "" {
		if input != "" {
			fmt.Fprintln(os.Stderr, "applesay: -text and -text-file are mutually exclusive")
			os.Exit(2)
		}
		data, err := limitread.File(*textFile, 64<<10)
		if err != nil {
			fatal(err)
		}
		input = string(data)
	}
	if input == "" {
		fmt.Fprintln(os.Stderr, "applesay: -text or -text-file is required")
		flag.Usage()
		os.Exit(2)
	}
	if *out == "" {
		fmt.Fprintln(os.Stderr, "applesay: -out is required")
		flag.Usage()
		os.Exit(2)
	}

	language := *lang
	if *voice != "" {
		language = "" // -voice overrides -lang, as the flag help says
	}
	engine, err := apple.NewSpeech(apple.SpeechOptions{
		Voice:    *voice,
		Language: language,
		Rate:     float32(*rate),
		Pitch:    float32(*pitch),
		Volume:   float32(*volume),
		Timeout:  *timeout,
	})
	if err != nil {
		fatal(err)
	}
	result, err := engine.Synthesize(ctx, input)
	if err != nil {
		fatal(err)
	}
	wav := result.WAV()
	if wav == nil {
		fmt.Fprintln(os.Stderr, "applesay: result does not fit a WAV file")
		os.Exit(1)
	}
	if err := atomicfile.WriteFile(*out, wav, 0o644); err != nil {
		fatal(err)
	}
	if *asJSON {
		payload := struct {
			Output     string      `json:"output"`
			Bytes      int         `json:"bytes"`
			SampleRate int         `json:"sample_rate"`
			Channels   int         `json:"channels"`
			Frames     int         `json:"frames"`
			DurationMS int64       `json:"duration_ms"`
			Voice      apple.Voice `json:"voice"`
		}{
			Output:     *out,
			Bytes:      len(wav),
			SampleRate: result.SampleRate,
			Channels:   result.Channels,
			Frames:     result.Frames(),
			DurationMS: result.Duration().Milliseconds(),
			Voice:      result.Voice,
		}
		if err := json.NewEncoder(os.Stdout).Encode(payload); err != nil {
			fatal(err)
		}
		return
	}
	fmt.Printf("wrote %s: %.2fs, %d Hz, %d ch, %d frames, voice=%s\n",
		*out, result.Duration().Seconds(), result.SampleRate, result.Channels, result.Frames(), voiceLabel(result.Voice))
}

func printVoices(voices []apple.Voice, asJSON bool) {
	if asJSON {
		if err := json.NewEncoder(os.Stdout).Encode(voices); err != nil {
			fatal(err)
		}
		return
	}
	for _, voice := range voices {
		fmt.Printf("%s\t%s\t%s\t%s\t%s\n", voice.Identifier, voice.Language, voice.Name, voice.Quality, voice.Gender)
	}
}

func voiceLabel(voice apple.Voice) string {
	if voice.Identifier == "" {
		return "(system default)"
	}
	if voice.Name == "" {
		return voice.Identifier
	}
	return voice.Name + " (" + voice.Identifier + ")"
}

func fatal(err error) {
	fmt.Fprintln(os.Stderr, "applesay:", err)
	if errors.Is(err, apple.ErrUnsupported) || errors.Is(err, apple.ErrUnavailable) {
		os.Exit(2)
	}
	os.Exit(1)
}
