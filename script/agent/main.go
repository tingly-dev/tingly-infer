// Command agent runs a small, self-contained tool-calling agent on a local
// GGUF checkpoint. It uses the runtime's existing tool path (schemas, auto or
// forced calls, tool-result history) and no external service.
//
// Run it from the repository root with task agent:qwen, or directly:
//
//	go run ./script/agent -model .local/qwen.gguf -prompt "先算 23*17，再查一下现在北京几点，最后用一句话总结。"
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"syscall"

	"github.com/tingly-dev/tingly-infer"
	inferlog "github.com/tingly-dev/tingly-infer/internal/log"
	"github.com/tingly-dev/tingly-infer/profile"
)

const defaultPrompt = "先算 23*17，再查一下现在北京几点，最后用一句话总结。"

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "agent:", err)
		os.Exit(1)
	}
}

func run() error {
	fs := flag.NewFlagSet("agent", flag.ExitOnError)
	model := fs.String("model", envOr("TINGLY_QWEN", ".local/qwen.gguf"), "local GGUF checkpoint")
	lib := fs.String("lib", envOr("YZMA_LIB", ""), "llama.cpp library directory; empty or auto uses the managed lib/ pack")
	prompt := fs.String("prompt", defaultPrompt, "user message")
	maxSteps := fs.Int("max-steps", 5, "maximum model turns")
	choice := fs.String("tool-choice", "auto", "tool_choice mode: auto or required")
	maxTokens := fs.Int("max-tokens", 512, "generation budget per step")
	seed := fs.Int64("seed", 0, "sampling seed for repeatable runs")
	notes := fs.String("notes", ".local/agent-notes", "scratch note directory used by the note tool")
	quiet := fs.Bool("quiet", false, "plain transcript without headers, colors or summary styling")
	verbose := fs.Bool("verbose", false, "keep the runtime's per-request info logs on stderr")
	list := fs.Bool("list-tools", false, "print the declared tools and exit")
	dryRun := fs.Bool("dry-run", false, "print the resolved configuration and exit without loading the model")
	fs.Parse(os.Args[1:])

	if *maxSteps < 1 {
		return errors.New("-max-steps must be at least 1")
	}
	if *maxTokens < 1 {
		return errors.New("-max-tokens must be at least 1")
	}
	if *choice != "auto" && *choice != "required" {
		return fmt.Errorf("-tool-choice must be auto or required, got %q", *choice)
	}
	tools := newToolbox(*notes)
	if *list {
		describeTools(os.Stdout, tools.Definitions())
		return nil
	}

	libDir := *lib
	if libDir == "" {
		libDir = "auto"
	}
	backend := "llama.cpp (" + libDir + ")"
	if *dryRun {
		fmt.Printf("model:   %s\n", *model)
		fmt.Printf("backend: %s\n", backend)
		fmt.Printf("prompt:  %s\n", *prompt)
		fmt.Printf("steps:   %d (max %d tokens per step, seed %d, tool_choice %s)\n",
			*maxSteps, *maxTokens, *seed, *choice)
		fmt.Printf("notes:   %s\n", *notes)
		fmt.Println("tools:   calculator, clock, weather (mock), note")
		return nil
	}

	path, err := resolveModel(*model)
	if err != nil {
		return err
	}
	// There is no pure-Go engine: the demo runs on llama.cpp.
	resolved, err := profile.Library("cpu", libDir, true)
	if err != nil {
		return err
	}
	opts := infer.CPUOptions{Backend: "llama", Library: resolved}
	// The runtime logs one record per request at info. A demo transcript is
	// easier to read without it; warnings and errors still reach stderr.
	if !*verbose {
		if err := inferlog.Setup(os.Stderr, "text", "warn"); err != nil {
			return err
		}
	}
	runtime, err := infer.Open(path, opts)
	if err != nil {
		return fmt.Errorf("open %s: %w", path, err)
	}
	defer runtime.Close()

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	out := os.Stdout
	a := &agent{
		model:     runtime,
		tools:     tools,
		out:       out,
		quiet:     *quiet,
		color:     !*quiet && isTerminal(out) && os.Getenv("NO_COLOR") == "",
		choice:    *choice,
		maxSteps:  *maxSteps,
		maxTokens: *maxTokens,
		seed:      *seed,
	}
	_, err = a.run(ctx, *prompt)
	return err
}

func resolveModel(path string) (string, error) {
	info, err := os.Stat(path)
	if os.IsNotExist(err) {
		return "", fmt.Errorf("model %s not found: run task example:qwen:fetch, or pass -model / set MODEL", path)
	}
	if err != nil {
		return "", err
	}
	if info.IsDir() {
		return "", fmt.Errorf("model %s is a directory", path)
	}
	return path, nil
}

func describeTools(out io.Writer, defs []infer.Tool) {
	for _, def := range defs {
		fmt.Fprintf(out, "%s\n  %s\n  %s\n\n",
			def.Function.Name, def.Function.Description, compactJSON(string(def.Function.Parameters)))
	}
}

func envOr(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}

func isTerminal(f *os.File) bool {
	info, err := f.Stat()
	return err == nil && info.Mode()&os.ModeCharDevice != 0
}
