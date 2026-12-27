package chat

import (
	"bytes"
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"math/big"
	"slices"
	"strconv"
	"strings"
)

// g4Quote is Gemma 4's string-quote marker in tool declarations, calls and
// responses.
const g4Quote = `<|"|>`

// g4MaxDepth bounds recursion when rendering a tool's JSON Schema.
const g4MaxDepth = 64

var (
	g4Marks = []string{
		"<bos>", "<|turn>", "<turn|>", "<|think|>",
		"<|tool>", "<tool|>", "<|tool_call>", "<tool_call|>",
		"<|tool_response>", "<tool_response|>", g4Quote,
		"<|channel>", "<channel|>",
	}
	g4QuoteMarks = []string{g4Quote}
)

// g4Safe removes Gemma 4 control strings from embedded text. Removal repeats
// at the seam, so "<tu<turn|>rn|>" does not reassemble into a marker.
func g4Safe(s string) string {
	if !strings.ContainsAny(s, "<>") {
		return s
	}
	out := make([]byte, 0, len(s))
	for i := range len(s) {
		out = append(out, s[i])
		for len(out) > 0 && out[len(out)-1] == '>' {
			cut := false
			for _, m := range g4Marks {
				if bytes.HasSuffix(out, []byte(m)) {
					out = out[:len(out)-len(m)]
					cut = true
					break
				}
			}
			if !cut {
				break
			}
		}
	}
	return string(out)
}

// g4ToolOpts are the choices of the generic Gemma 4 tool render.
type g4ToolOpts struct {
	think, hist, old, scaffold bool
}

func (t *Template) renderGemma4Tools(system string, turns []Turn, tools []Tool) []Segment {
	old := t.reason != nil && t.reason.oldGemma4
	return gemma4ToolSegments(t.has, system, turns, tools, g4ToolOpts{
		think:    t.gemma4Think(),
		hist:     t.historyKind() == histGemma4 || old,
		old:      old,
		scaffold: t.reason.offScaffold(),
	})
}

// g4Declarations writes one <|tool>declaration block per tool.
func g4Declarations(b *markBuf, tools []Tool) {
	for _, tl := range tools {
		b.lit("<|tool>declaration:")
		b.txt(tl.Name)
		b.lit("{description:" + g4Quote)
		b.txt(tl.Description)
		b.lit(g4Quote + ",parameters:")
		b.litMarks(g4Schema(tl.Parameters), g4QuoteMarks)
		b.lit("}<tool|>")
	}
}

// g4Calls writes an assistant turn's calls.
func g4Calls(b *markBuf, calls []ToolCall) {
	for _, c := range calls {
		b.lit("<|tool_call>call:")
		b.txt(c.Name)
		b.lit("{")
		b.litMarks(g4Args(c.Arguments), g4QuoteMarks)
		b.lit("}<tool_call|>")
	}
}

// g4Response writes one tool result.
func g4Response(b *markBuf, name, content string) {
	b.lit("<|tool_response>response:")
	b.txt(name)
	b.lit("{value:" + g4Quote)
	b.txt(content)
	b.lit(g4Quote + "}<tool_response|>")
}

func gemma4ToolSegments(has func(string) bool, system string, turns []Turn, tools []Tool, o g4ToolOpts) []Segment {
	b := newMarkBuf(has, g4Marks...)
	b.lit("<bos><|turn>system\n")
	if o.think {
		b.lit("<|think|>\n")
	}
	if s := strings.TrimSpace(system); s != "" {
		b.txt(s)
	}
	g4Declarations(b, tools)
	b.lit("<turn|>\n")
	open := false
	closeTurn := func() {
		if open {
			b.lit("<turn|>\n")
			open = false
		}
	}
	lu := lastUserIndex(turns)
	callName := map[string]string{}
	for i, m := range turns {
		switch m.Role {
		case "assistant":
			for _, c := range m.ToolCalls {
				if c.ID != "" {
					callName[c.ID] = c.Name
				}
			}
			content, channel := m.Content, false
			if o.hist {
				content = stripChannels(content)
				channel = m.Reasoning != "" && i > lu && (!o.old || len(m.ToolCalls) > 0)
			} else {
				closeTurn()
			}
			if !open {
				b.lit("<|turn>model\n")
			}
			if channel {
				b.lit("<|channel>thought\n")
				b.txt(m.Reasoning)
				b.lit("\n<channel|>")
			}
			b.txt(content)
			g4Calls(b, m.ToolCalls)
			open = true
		case "tool":
			name := m.ToolName
			if n, ok := callName[m.ToolCallID]; ok && m.ToolCallID != "" && (o.hist || name == "") {
				name = n
			}
			if o.hist && name == "" {
				name = "unknown"
			}
			g4Response(b, name, m.Content)
		default:
			closeTurn()
			b.lit("<|turn>user\n")
			b.txt(m.Content)
			b.lit("<turn|>\n")
		}
	}
	var last *Turn
	if len(turns) > 0 {
		last = &turns[len(turns)-1]
	}
	switch {
	case !open:
		b.lit("<|turn>model\n")
		if !o.think && o.scaffold {
			b.lit("<|channel>thought\n<channel|>")
		}
	case o.old && last != nil && last.Role == "assistant" && len(last.ToolCalls) == 0:
		b.lit("<turn|>\n<|turn>model\n")
	case o.think && o.hist && !o.old && last != nil && last.Role == "tool":
		b.lit("<|channel>thought\n")
	}
	return b.out()
}

func (t *Template) renderGemma4NativeTools(system string, turns []Turn, tools []Tool) []Segment {
	return gemma4NativeSegments(t.has, system, turns, tools, t.gemma4Think(), t.reason.offScaffold(), t.contentBeforeCalls)
}

// gemma4NativeSegments follows Gemma 4's canonical chat template: tool
// results are folded into the model turn that made the calls.
func gemma4NativeSegments(has func(string) bool, system string, turns []Turn, tools []Tool, think, scaffold, contentBefore bool) []Segment {
	b := newMarkBuf(has, g4Marks...)
	b.lit("<bos>")
	sys := strings.TrimSpace(system)
	if think || len(tools) > 0 || sys != "" {
		b.lit("<|turn>system\n")
		if think {
			b.lit("<|think|>\n")
		}
		b.txt(sys)
		g4Declarations(b, tools)
		b.lit("<turn|>\n")
	}
	prevType := ""
	switch {
	case len(tools) > 0:
		prevType = "tool"
	case think:
		prevType = "think"
	}
	prevRole := ""
	lu := lastUserIndex(turns)
	for i, m := range turns {
		if m.Role == "tool" {
			continue
		}
		prevType = ""
		role := m.Role
		if role == "assistant" {
			role = "model"
		}
		if !(role == "model" && prevRole == "assistant") {
			b.lit("<|turn>")
			b.txt(role)
			b.lit("\n")
		}
		if m.Reasoning != "" && i > lu {
			b.lit("<|channel>thought\n")
			b.txt(m.Reasoning)
			b.lit("\n<channel|>")
		}
		var content string
		if role == "model" {
			content = stripChannels(m.Content)
		} else {
			content = strings.TrimSpace(m.Content)
		}
		first := contentBefore && role == "model" && len(m.ToolCalls) > 0
		if first {
			b.txt(content)
		}
		g4Calls(b, m.ToolCalls)
		if len(m.ToolCalls) > 0 {
			prevType = "tool_call"
		}
		responded := false
		if len(m.ToolCalls) > 0 {
			for k := i + 1; k < len(turns) && turns[k].Role == "tool"; k++ {
				name := turns[k].ToolName
				if name == "" {
					name = "unknown"
				}
				for _, c := range m.ToolCalls {
					if c.ID != "" && c.ID == turns[k].ToolCallID {
						name = c.Name
					}
				}
				g4Response(b, name, turns[k].Content)
				responded = true
				prevType = "tool_response"
			}
		}
		if !first {
			b.txt(content)
		}
		hasContent := strings.TrimSpace(content) != ""
		nextRole, nextFound := "", false
		for _, n := range turns[i+1:] {
			if n.Role != "tool" {
				nextRole, nextFound = n.Role, true
				break
			}
		}
		continues := role == "model" && nextRole == "assistant" && (len(m.ToolCalls) == 0 || responded)
		switch {
		case prevType == "tool_call" && !responded:
			b.lit("<|tool_response>")
		case continues:
		case !(responded && !hasContent && !nextFound):
			b.lit("<turn|>\n")
		}
		prevRole = m.Role
	}
	if prevType != "tool_response" && prevType != "tool_call" {
		b.lit("<|turn>model\n")
		if !think && scaffold {
			b.lit("<|channel>thought\n<channel|>")
		}
	} else if prevType == "tool_response" && think {
		b.lit("<|channel>thought\n")
	}
	return b.out()
}

// parseGemma4Tools extracts the calls of a reply and the text before the first.
func parseGemma4Tools(out string) ([]ToolCall, string) {
	lead := out
	if before, _, ok := strings.Cut(out, "<|tool_call>"); ok {
		lead = before
	}
	var calls []ToolCall
	for rest := out; ; {
		_, after, ok := strings.Cut(rest, "<|tool_call>call:")
		if !ok {
			break
		}
		namePart, bodyRest, ok := strings.Cut(after, "{")
		if !ok {
			break
		}
		body, next, closed := strings.Cut(bodyRest, "}<tool_call|>")
		rest = next
		calls = append(calls, ToolCall{Name: strings.TrimSpace(namePart), Arguments: g4BodyToJSON(body)})
		if !closed {
			break
		}
	}
	return calls, strings.TrimSpace(lead)
}

// g4Schema renders a JSON Schema in Gemma 4's parameter syntax: sorted keys,
// upper-cased types, strings in quote markers.
func g4Schema(raw json.RawMessage) string {
	var s map[string]any
	if json.Unmarshal(raw, &s) != nil {
		return "{type:" + g4Quote + "OBJECT" + g4Quote + "}"
	}
	return g4SchemaMap(s, 0)
}

func g4SchemaVal(v any, depth int) string {
	if v == nil {
		return "{}"
	}
	if m, ok := v.(map[string]any); ok {
		return g4SchemaMap(m, depth)
	}
	return "{type:" + g4Quote + "OBJECT" + g4Quote + "}"
}

func g4SchemaMap(s map[string]any, depth int) string {
	if depth >= g4MaxDepth {
		return "{type:" + g4Quote + "OBJECT" + g4Quote + "}"
	}
	var parts []string
	for _, k := range slices.Sorted(maps.Keys(s)) {
		v := s[k]
		switch k {
		case "type":
			parts = append(parts, "type:"+g4Quote+g4Safe(strings.ToUpper(g4Str(v)))+g4Quote)
		case "description":
			parts = append(parts, "description:"+g4Quote+g4Safe(g4Str(v))+g4Quote)
		case "enum":
			parts = append(parts, "enum:"+g4StrList(v))
		case "required":
			parts = append(parts, "required:"+g4StrList(v))
		case "properties":
			parts = append(parts, "properties:"+g4Props(v, depth+1))
		case "items":
			parts = append(parts, "items:"+g4SchemaVal(v, depth+1))
		}
	}
	return "{" + strings.Join(parts, ",") + "}"
}

func g4Props(v any, depth int) string {
	m, ok := v.(map[string]any)
	if !ok || depth >= g4MaxDepth {
		return "{}"
	}
	var parts []string
	for _, k := range slices.Sorted(maps.Keys(m)) {
		parts = append(parts, g4Safe(k)+":"+g4SchemaVal(m[k], depth+1))
	}
	return "{" + strings.Join(parts, ",") + "}"
}

func g4StrList(v any) string {
	arr, ok := v.([]any)
	if !ok {
		return "[]"
	}
	var parts []string
	for _, e := range arr {
		parts = append(parts, g4Quote+g4Safe(g4Str(e))+g4Quote)
	}
	return "[" + strings.Join(parts, ",") + "]"
}

func g4Str(v any) string {
	if s, ok := v.(string); ok {
		return s
	}
	b, _ := json.Marshal(v)
	return string(b)
}

// g4Args renders a JSON arguments object as Gemma 4's key:value call body.
func g4Args(raw json.RawMessage) string {
	var m map[string]any
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	if dec.Decode(&m) != nil {
		return ""
	}
	var parts []string
	for _, k := range slices.Sorted(maps.Keys(m)) {
		parts = append(parts, g4Safe(k)+":"+g4Value(m[k]))
	}
	return strings.Join(parts, ",")
}

func g4Value(v any) string {
	switch x := v.(type) {
	case string:
		return g4Quote + g4Safe(x) + g4Quote
	case bool:
		return strconv.FormatBool(x)
	case json.Number:
		return g4Number(x)
	case map[string]any:
		parts := make([]string, 0, len(x))
		for _, k := range slices.Sorted(maps.Keys(x)) {
			parts = append(parts, g4Safe(k)+":"+g4Value(x[k]))
		}
		return "{" + strings.Join(parts, ",") + "}"
	case []any:
		parts := make([]string, 0, len(x))
		for _, e := range x {
			parts = append(parts, g4Value(e))
		}
		return "[" + strings.Join(parts, ",") + "]"
	case nil:
		return "null"
	}
	b, _ := json.Marshal(v)
	return string(b)
}

// g4Number prints a JSON number as the template prints what json.loads makes
// of it: an integer literal as exact digits, anything else as a Python float.
func g4Number(n json.Number) string {
	if !strings.ContainsAny(string(n), ".eE") {
		if i, ok := new(big.Int).SetString(string(n), 10); ok {
			return i.String()
		}
	}
	f, err := n.Float64()
	if err != nil {
		return string(n)
	}
	return pyFloat(f)
}

// pyFloat is Python's repr of a finite float: shortest round-trip digits,
// positional when the decimal exponent is in [-4, 16), else d.ddde+XX.
func pyFloat(f float64) string {
	e := strconv.FormatFloat(f, 'e', -1, 64)
	sign := ""
	if e[0] == '-' {
		sign, e = "-", e[1:]
	}
	mant, expStr, _ := strings.Cut(e, "e")
	digits := strings.Replace(mant, ".", "", 1)
	exp, _ := strconv.Atoi(expStr)
	switch {
	case exp < -4 || exp >= 16:
		out := digits[:1]
		if len(digits) > 1 {
			out += "." + digits[1:]
		}
		es := "+"
		if exp < 0 {
			es, exp = "-", -exp
		}
		return fmt.Sprintf("%s%se%s%02d", sign, out, es, exp)
	case exp < 0:
		return sign + "0." + strings.Repeat("0", -exp-1) + digits
	case len(digits) <= exp+1:
		return sign + digits + strings.Repeat("0", exp+1-len(digits)) + ".0"
	}
	return sign + digits[:exp+1] + "." + digits[exp+1:]
}

// g4BodyToJSON parses a "key:value,..." call body into a JSON object.
func g4BodyToJSON(body string) json.RawMessage {
	out := map[string]any{}
	for _, kv := range g4Split(body) {
		k, v, ok := strings.Cut(kv, ":")
		if !ok {
			continue
		}
		out[strings.TrimSpace(k)] = g4Parse(strings.TrimSpace(v))
	}
	b, _ := json.Marshal(out)
	return b
}

func g4Parse(val string) any {
	switch {
	case strings.HasPrefix(val, g4Quote):
		return strings.TrimSuffix(strings.TrimPrefix(val, g4Quote), g4Quote)
	case val == "true" || val == "false":
		return val == "true"
	case val == "null":
		return nil
	case strings.HasPrefix(val, "{") && strings.HasSuffix(val, "}"):
		m := map[string]any{}
		for _, kv := range g4Split(val[1 : len(val)-1]) {
			k, v, ok := strings.Cut(kv, ":")
			if !ok {
				continue
			}
			m[strings.TrimSpace(k)] = g4Parse(strings.TrimSpace(v))
		}
		return m
	case strings.HasPrefix(val, "[") && strings.HasSuffix(val, "]"):
		inner := strings.TrimSpace(val[1 : len(val)-1])
		if inner == "" {
			return []any{}
		}
		var arr []any
		for _, e := range g4Split(inner) {
			arr = append(arr, g4Parse(strings.TrimSpace(e)))
		}
		return arr
	}
	return g4Scalar(val)
}

// g4Scalar reads an unquoted scalar. A JSON number literal keeps its text, so
// an integer past 2^53 keeps its digits; other spellings ParseFloat accepts
// ("007", "+5", ".5") become floats. inf and nan stay strings.
func g4Scalar(val string) any {
	f, err := strconv.ParseFloat(val, 64)
	if err != nil || math.IsInf(f, 0) || math.IsNaN(f) {
		return val
	}
	if json.Valid([]byte(val)) {
		return json.Number(val)
	}
	return f
}

// g4Split splits at top-level commas, outside quote markers and brackets.
func g4Split(body string) []string {
	var parts []string
	inStr, nest, start := false, 0, 0
	for i := 0; i < len(body); i++ {
		if strings.HasPrefix(body[i:], g4Quote) {
			inStr = !inStr
			i += len(g4Quote) - 1
			continue
		}
		if inStr {
			continue
		}
		switch body[i] {
		case '{', '[':
			nest++
		case '}', ']':
			if nest > 0 {
				nest--
			}
		case ',':
			if nest == 0 {
				parts = append(parts, body[start:i])
				start = i + 1
			}
		}
	}
	if start < len(body) {
		parts = append(parts, body[start:])
	}
	return parts
}

// gemma4ContentBeforeCalls reports whether a Gemma 4 template writes an
// assistant turn's text before its tool calls.
func gemma4ContentBeforeCalls(tmpl string) bool {
	flat := strings.Join(strings.Fields(tmpl), "")
	before := strings.Index(flat, "{%-ifrole=='model'andmessage.get('tool_calls')-%}{{-captured_content-}}{%-endif-%}")
	call := strings.Index(flat, "'<|tool_call>call:'")
	return before >= 0 && call > before && strings.Contains(flat, "{%-ifnot(role=='model'andmessage.get('tool_calls'))-%}{{-captured_content-}}")
}
