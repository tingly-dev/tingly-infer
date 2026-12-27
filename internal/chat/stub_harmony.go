package chat

import "time"

// Placeholder until the Harmony (gpt-oss) dialect lands.

// Harmony is gpt-oss's template with the default reasoning effort, medium.
func Harmony() *Template {
	t := newTemplate("harmony", []string{"<|return|>", "<|call|>", "<|endoftext|>"}, func(t *Template, system string, turns []Turn) []Segment {
		return harmonySegments(timeNow(), t.effort, system, turns, nil)
	})
	t.effort = "medium"
	return t
}

func harmonySegments(now time.Time, effort, system string, turns []Turn, tools []Tool) []Segment {
	return nil
}

func parseHarmonyTools(out string) ([]ToolCall, string) { return nil, out }

func newHarmonySplitter() replyCore { return stubCore{} }

// stubCore passes every chunk through as answer text.
type stubCore struct{}

func (stubCore) Push(c string) (string, string) { return "", c }
func (stubCore) Flush() (string, string)        { return "", "" }
func (stubCore) InReasoning() bool              { return false }
