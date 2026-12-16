package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer"
)

// chatModel is the slice of Runtime.Chat the loop uses; tests replace it with
// a scripted model.
type chatModel interface {
	Chat(context.Context, []infer.Message, infer.ChatOptions, func(string) error) (infer.Result, error)
	Close() error
}

var (
	// errMaxSteps means the model kept calling tools until the budget ran out.
	errMaxSteps = errors.New("stopped at the step limit without a final answer")
	// errLoop means the model repeated a call even after one nudge.
	errLoop = errors.New("model repeated a tool call after one nudge")
)

type agent struct {
	model     chatModel
	tools     *toolbox
	out       io.Writer
	quiet     bool
	color     bool
	choice    string // "auto" or "required"
	maxSteps  int
	maxTokens int
	seed      int64
}

type stats struct {
	Steps            int
	ToolCalls        int
	Executions       int
	Duplicates       int
	Nudges           int
	PromptTokens     int
	CompletionTokens int
	Duration         time.Duration
	Answered         bool
}

// run drives the tool loop: ask the model, execute every call it returns, feed
// the results back, and stop at the first answer, the step limit, or a loop.
func (a *agent) run(ctx context.Context, prompt string) (s stats, err error) {
	started := time.Now()
	defer func() {
		s.Duration = time.Since(started)
		a.summary(s)
	}()

	msgs := []infer.Message{
		{Role: "system", Content: systemPrompt},
		{Role: "user", Content: prompt},
	}
	if a.quiet {
		fmt.Fprintf(a.out, "[user] %s\n", prompt)
	} else {
		fmt.Fprintln(a.out, a.paint("2", "user> "+prompt))
	}
	seen := map[string]bool{}
	nudged := false

	for step := 1; step <= a.maxSteps; step++ {
		s.Steps = step
		a.header(step)
		begin := time.Now()
		var streamed bool
		emit := func(text string) error {
			if text == "" {
				return nil
			}
			if a.quiet && !streamed {
				fmt.Fprint(a.out, a.paint("36", "[assistant] "))
			}
			streamed = true
			_, err := io.WriteString(a.out, text)
			return err
		}
		res, err := a.model.Chat(ctx, msgs, infer.ChatOptions{
			Tools:      a.tools.Definitions(),
			ToolChoice: json.RawMessage(`"` + a.choice + `"`),
			MaxTokens:  a.maxTokens,
			Seed:       a.seed,
		}, emit)
		if err != nil {
			return s, fmt.Errorf("step %d: %w", step, err)
		}
		if streamed {
			fmt.Fprintln(a.out)
		}
		s.PromptTokens += res.PromptTokens
		s.CompletionTokens += res.CompletionTokens

		if len(res.ToolCalls) == 0 {
			if strings.TrimSpace(res.Text) == "" {
				if res.FinishReason == "length" {
					return s, fmt.Errorf("step %d: model hit the -max-tokens budget (%d) before producing an answer; raise -max-tokens", step, a.maxTokens)
				}
				return s, fmt.Errorf("step %d: model returned neither text nor a tool call", step)
			}
			if res.FinishReason == "length" {
				return s, fmt.Errorf("step %d: answer was cut off at the -max-tokens budget (%d); raise -max-tokens", step, a.maxTokens)
			}
			s.Answered = true
			a.stepStats(step, time.Since(begin), res)
			return s, nil
		}

		msgs = append(msgs, infer.Message{Role: "assistant", Content: res.Text, ToolCalls: res.ToolCalls})
		for _, call := range res.ToolCalls {
			s.ToolCalls++
			a.toolCall(call)
			sig := callSignature(call)
			if seen[sig] {
				s.Duplicates++
				text := fmt.Sprintf("duplicate call ignored: %s was already called with the same arguments; reuse that earlier result and continue.",
					call.Function.Name)
				if nudged {
					return s, fmt.Errorf("%w (%s %s)", errLoop, call.Function.Name, oneLine(call.Function.Arguments, 80))
				}
				nudged = true
				s.Nudges++
				a.toolResult(text)
				msgs = append(msgs, infer.Message{Role: "tool", ToolCallID: call.ID, Content: text})
				continue
			}
			seen[sig] = true
			s.Executions++
			text, err := a.tools.Run(call.Function.Name, call.Function.Arguments)
			if err != nil {
				text = "error: " + err.Error()
				// A failed call is not a result to reuse; let the model retry
				// the same arguments with a correction instead of nudging it.
				delete(seen, sig)
			}
			a.toolResult(text)
			msgs = append(msgs, infer.Message{Role: "tool", ToolCallID: call.ID, Content: text})
		}
		a.stepStats(step, time.Since(begin), res)
	}
	return s, fmt.Errorf("%w (%d steps)", errMaxSteps, a.maxSteps)
}

func (a *agent) header(step int) {
	if a.quiet {
		return
	}
	line := fmt.Sprintf("── step %d/%d ──", step, a.maxSteps)
	fmt.Fprintln(a.out, a.paint("2", line))
}

func (a *agent) stepStats(step int, took time.Duration, res infer.Result) {
	if a.quiet {
		return
	}
	fmt.Fprintf(a.out, "%s\n", a.paint("2", fmt.Sprintf(
		"   step %d: %s · %d prompt → %d completion tok",
		step, took.Round(time.Millisecond), res.PromptTokens, res.CompletionTokens)))
}

func (a *agent) toolCall(call infer.ToolCall) {
	args := oneLine(compactJSON(call.Function.Arguments), 120)
	if args == "" {
		args = "{}"
	}
	line := fmt.Sprintf("→ %s %s", call.Function.Name, args)
	if a.quiet {
		fmt.Fprintf(a.out, "%s %s %s\n", a.paint("36", "[tool]"), call.Function.Name, args)
		return
	}
	fmt.Fprintln(a.out, a.paint("33", line))
}

func (a *agent) toolResult(text string) {
	if a.quiet {
		fmt.Fprintf(a.out, "%s %s\n", a.paint("36", "[result]"), oneLine(text, 240))
		return
	}
	fmt.Fprintln(a.out, a.paint("32", "← "+oneLine(text, 240)))
}

func (a *agent) summary(s stats) {
	line := fmt.Sprintf("summary: %d steps · %d tool calls (%d executed, %d duplicate, %d nudge) · %d prompt + %d completion tok · %s",
		s.Steps, s.ToolCalls, s.Executions, s.Duplicates, s.Nudges,
		s.PromptTokens, s.CompletionTokens, s.Duration.Round(time.Millisecond))
	if !s.Answered {
		line += " · no final answer"
	}
	if a.quiet {
		fmt.Fprintln(a.out, line)
		return
	}
	fmt.Fprintln(a.out, a.paint("2", strings.Repeat("─", 46)))
	fmt.Fprintln(a.out, a.paint("1", line))
}

func (a *agent) paint(code, text string) string {
	if !a.color || a.quiet {
		return text
	}
	return "\x1b[" + code + "m" + text + "\x1b[0m"
}

// compactJSON minifies a call's arguments for the one-line render, falling
// back to the raw text when it is not valid JSON.
func compactJSON(raw string) string {
	var b bytes.Buffer
	if json.Compact(&b, []byte(raw)) != nil {
		return raw
	}
	return b.String()
}

// callSignature identifies a call for duplicate detection. Arguments are
// canonicalised through encoding/json so a reordered object still matches.
func callSignature(call infer.ToolCall) string {
	args := call.Function.Arguments
	var v any
	if json.Unmarshal([]byte(args), &v) == nil {
		if b, err := json.Marshal(v); err == nil {
			args = string(b)
		}
	}
	return call.Function.Name + "\x00" + args
}

// oneLine folds whitespace and truncates long text for terminal output; the
// model still receives the full tool result.
func oneLine(text string, limit int) string {
	text = strings.Join(strings.Fields(text), " ")
	runes := []rune(text)
	if len(runes) <= limit {
		return text
	}
	return string(runes[:limit]) + "…"
}
