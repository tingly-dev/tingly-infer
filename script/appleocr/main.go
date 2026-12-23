//go:build darwin

// Command appleocr runs Apple Vision text recognition on one image without any
// model, library or server. It is the manual counterpart of `go test ./apple`
// for validating a Mac checkout:
//
//	go run ./script/appleocr -image eval/fixtures/ocr-invoice-en.png
//	go run ./script/appleocr -image receipt.png -lang zh-Hans,en-US -json
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"github.com/tingly-dev/tingly-infer/limitread"
	"os"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer/apple"
)

func main() {
	imagePath := flag.String("image", "", "PNG, JPEG or GIF file to recognize")
	languages := flag.String("lang", "", "comma-separated BCP-47 languages, for example en-US,zh-Hans")
	fast := flag.Bool("fast", false, "use the fast recognition level")
	minHeight := flag.Float64("min-height", 0, "ignore text shorter than this fraction of the image height")
	timeout := flag.Duration("timeout", 30*time.Second, "recognition timeout")
	asJSON := flag.Bool("json", false, "print the whole result as JSON")
	capabilities := flag.Bool("capabilities", false, "print native capability availability and exit")
	flag.Parse()

	if *capabilities {
		for _, cap := range apple.Capabilities() {
			fmt.Printf("%s available=%t %s\n", cap.Name, cap.Available, cap.Detail)
		}
		return
	}
	if *imagePath == "" {
		fmt.Fprintln(os.Stderr, "appleocr: -image is required")
		flag.Usage()
		os.Exit(2)
	}
	data, err := limitread.File(*imagePath, 128<<20)
	if err != nil {
		fmt.Fprintln(os.Stderr, "appleocr:", err)
		os.Exit(1)
	}
	opts := apple.Options{MinimumTextHeight: *minHeight}
	if *fast {
		opts.Level = apple.LevelFast
	}
	if *languages != "" {
		opts.Languages = strings.Split(*languages, ",")
	}
	engine, err := apple.New(opts)
	if err != nil {
		fmt.Fprintln(os.Stderr, "appleocr:", err)
		if errors.Is(err, apple.ErrUnsupported) || errors.Is(err, apple.ErrUnavailable) {
			os.Exit(2)
		}
		os.Exit(1)
	}
	ctx, cancel := context.WithTimeout(context.Background(), *timeout)
	defer cancel()
	result, err := engine.RecognizeBytes(ctx, data)
	if err != nil {
		fmt.Fprintln(os.Stderr, "appleocr:", err)
		os.Exit(1)
	}
	if *asJSON {
		if err := json.NewEncoder(os.Stdout).Encode(result); err != nil {
			fmt.Fprintln(os.Stderr, "appleocr:", err)
			os.Exit(1)
		}
		return
	}
	for _, line := range result.Lines {
		fmt.Printf("%.3f\t%.3f,%.3f %.3fx%.3f\t%s\n",
			line.Confidence, line.Box.X, line.Box.Y, line.Box.Width, line.Box.Height, line.Text)
	}
}
