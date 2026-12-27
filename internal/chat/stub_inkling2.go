package chat

// Placeholder until the Inkling 2 dialect lands.

const (
	ikModel = "<|message_model|>"
	ikText  = "<|content_text|>"
	ikEnd   = "<|end_message|>"
	ikEOS   = "<|content_model_end_sampling|>"
)

var inklingEfforts = map[string]float64{}

// Inkling2 is Inkling 2's template with its default reasoning effort.
func Inkling2() *Template {
	return newTemplate("inkling2", []string{ikEOS}, func(t *Template, system string, turns []Turn) []Segment {
		return inkling2Segments(t.inklingEffort(), system, turns, nil)
	})
}

func (t *Template) inklingEffort() string {
	switch {
	case t.think == ThinkOff:
		return "0"
	case t.effort != "":
		return t.effort
	}
	return "0.9"
}

func inkling2Segments(effort, system string, turns []Turn, tools []Tool) []Segment { return nil }

func parseInklingTools(out string) ([]ToolCall, string) { return nil, out }

func newInklingSplitter() replyCore { return stubCore{} }

// stubCore passes every chunk through as answer text.
type stubCore struct{}

func (stubCore) Push(c string) (string, string) { return "", c }
func (stubCore) Flush() (string, string)        { return "", "" }
func (stubCore) InReasoning() bool              { return false }
