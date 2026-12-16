package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"hash/fnv"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/tingly-dev/tingly-infer"
)

// The demo declares four small local tools. Their results are plain text and
// are fed back to the model as tool messages; nothing here talks to the
// network or starts a shell.
const systemPrompt = `你是一个必须使用工具的本地演示智能体。规则：
1. 只要涉及算术，就必须调用 calculator，不要自己计算。
2. 只要涉及当前日期或时间，就必须调用 clock，不要猜测。
3. 用户列出多个步骤时，按顺序一步一步执行：每次只调用一个工具，拿到结果后再继续；全部完成后才能用一句话总结。
4. 引用工具结果时必须保持准确，不能编造工具没有返回的内容。
直接回答而不调用工具会被视为错误。`

const (
	calculatorSchema = `{"type":"object","properties":{"expression":{"type":"string","description":"Arithmetic expression with numbers, + - * / % ^ and parentheses"}},"required":["expression"],"additionalProperties":false}`
	clockSchema      = `{"type":"object","properties":{"timezone":{"type":"string","description":"IANA time zone name such as Asia/Shanghai, Europe/London or UTC"}},"required":["timezone"],"additionalProperties":false}`
	weatherSchema    = `{"type":"object","properties":{"city":{"type":"string","description":"City name, for example Beijing"}},"required":["city"],"additionalProperties":false}`
	noteSchema       = `{"type":"object","properties":{"action":{"type":"string","enum":["write","read"],"description":"write stores text in the note, read returns it"},"name":{"type":"string","pattern":"^[a-z0-9_-]{1,32}$","description":"Note name: lowercase letters, digits, _ and -"},"text":{"type":"string","description":"Text to store; required for write"}},"required":["action","name"],"additionalProperties":false}`
)

// noteName guards the note tool's path: no separators, no traversal.
var noteName = regexp.MustCompile(`^[a-z0-9_-]{1,32}$`)

type toolbox struct {
	notesDir string
	// now is injectable so clock and the mock weather stay deterministic in
	// tests; main uses time.Now.
	now func() time.Time
}

func newToolbox(notesDir string) *toolbox {
	return &toolbox{notesDir: notesDir, now: time.Now}
}

// Definitions is the tool list handed to Runtime.Chat. The schemas stay inside
// the GBNF subset so llama.cpp can constrain forced calls.
func (t *toolbox) Definitions() []infer.Tool {
	return []infer.Tool{
		function("calculator", "Evaluate a safe arithmetic expression (+ - * / % ^, parentheses, decimal numbers). Use it instead of doing arithmetic yourself.", calculatorSchema),
		function("clock", "Return the current date and time in an IANA time zone. Use it instead of guessing the time.", clockSchema),
		function("weather", "Return clearly labelled MOCK weather sample data for a city. This is simulated demo data, never a real forecast.", weatherSchema),
		function("note", "Write or read a short scratch note in the demo's local notes directory.", noteSchema),
	}
}

func function(name, description, schema string) infer.Tool {
	t := infer.Tool{Type: "function"}
	t.Function.Name = name
	t.Function.Description = description
	t.Function.Parameters = json.RawMessage(schema)
	return t
}

// Run executes one tool call. Malformed arguments and tool failures become an
// "error: ..." result so the model can correct itself instead of aborting the
// whole run.
func (t *toolbox) Run(name, rawArgs string) (string, error) {
	if !json.Valid([]byte(rawArgs)) {
		return "", fmt.Errorf("arguments are not valid JSON: %s", oneLine(rawArgs, 80))
	}
	switch name {
	case "calculator":
		var args struct {
			Expression string `json:"expression"`
		}
		if err := json.Unmarshal([]byte(rawArgs), &args); err != nil {
			return "", fmt.Errorf("calculator arguments: %w", err)
		}
		if strings.TrimSpace(args.Expression) == "" {
			return "", errors.New("calculator needs a non-empty expression")
		}
		return evaluate(args.Expression)
	case "clock":
		var args struct {
			Timezone string `json:"timezone"`
		}
		if err := json.Unmarshal([]byte(rawArgs), &args); err != nil {
			return "", fmt.Errorf("clock arguments: %w", err)
		}
		zone := strings.TrimSpace(args.Timezone)
		if zone == "" {
			return "", errors.New("clock needs a timezone such as Asia/Shanghai")
		}
		loc, err := time.LoadLocation(zone)
		if err != nil {
			return "", fmt.Errorf("unknown time zone %q (%v)", zone, err)
		}
		return t.now().In(loc).Format("2006-01-02 15:04:05 -0700 MST") + " (" + zone + ")", nil
	case "weather":
		var args struct {
			City string `json:"city"`
		}
		if err := json.Unmarshal([]byte(rawArgs), &args); err != nil {
			return "", fmt.Errorf("weather arguments: %w", err)
		}
		city := strings.TrimSpace(args.City)
		if city == "" {
			return "", errors.New("weather needs a city")
		}
		if city = strings.ToValidUTF8(city, ""); utf8.RuneCountInString(city) > 64 {
			city = string([]rune(city)[:64])
		}
		return t.mockWeather(city), nil
	case "note":
		var args struct {
			Action string `json:"action"`
			Name   string `json:"name"`
			Text   string `json:"text"`
		}
		if err := json.Unmarshal([]byte(rawArgs), &args); err != nil {
			return "", fmt.Errorf("note arguments: %w", err)
		}
		return t.runNote(args.Action, args.Name, args.Text)
	default:
		return "", fmt.Errorf("unknown tool %q", name)
	}
}

// mockWeather is deterministic per city and UTC day. It is labelled as mock in
// every result so the model cannot present it as a real forecast.
func (t *toolbox) mockWeather(city string) string {
	day := t.now().UTC().Format("2006-01-02")
	h := fnv.New32a()
	_, _ = h.Write([]byte(strings.ToLower(city) + "|" + day))
	sum := h.Sum32()
	conditions := []string{"sunny", "partly cloudy", "cloudy", "light rain", "windy"}
	temp := int(sum%36) - 5
	return fmt.Sprintf("[mock] %s: %d°C, %s. Simulated sample data for this agent demo; not a real weather forecast.",
		city, temp, conditions[(sum/36)%uint32(len(conditions))])
}

func (t *toolbox) runNote(action, name, text string) (string, error) {
	if !noteName.MatchString(name) {
		return "", errors.New("note name must match ^[a-z0-9_-]{1,32}$")
	}
	path := filepath.Join(t.notesDir, name+".txt")
	switch action {
	case "write":
		if strings.TrimSpace(text) == "" {
			return "", errors.New("note write needs non-empty text")
		}
		if err := os.MkdirAll(t.notesDir, 0o700); err != nil {
			return "", fmt.Errorf("create notes directory: %w", err)
		}
		if err := os.WriteFile(path, []byte(text), 0o600); err != nil {
			return "", fmt.Errorf("write note: %w", err)
		}
		return fmt.Sprintf("saved %q (%d bytes)", name, len(text)), nil
	case "read":
		b, err := os.ReadFile(path)
		if os.IsNotExist(err) {
			return "", fmt.Errorf("note %q does not exist", name)
		}
		if err != nil {
			return "", fmt.Errorf("read note: %w", err)
		}
		return string(b), nil
	default:
		return "", fmt.Errorf("note action must be write or read, got %q", action)
	}
}

// evaluate computes a small arithmetic grammar with a recursive-descent parser.
// It never evaluates code: only numbers, operators, parentheses and whitespace
// are accepted, so no shell or expression engine is involved.
//
//	expr  := term (('+'|'-') term)*
//	term  := unary (('*'|'/'|'%') unary)*
//	unary := ('+'|'-') unary | power
//	power := primary ('^' unary)?
//	primary := number | '(' expr ')'
func evaluate(src string) (string, error) {
	if len(src) > 200 {
		return "", errors.New("expression is longer than 200 bytes")
	}
	p := &parser{src: src}
	v, err := p.expr()
	if err != nil {
		return "", err
	}
	p.space()
	if p.pos != len(p.src) {
		return "", fmt.Errorf("unexpected %q at position %d", p.src[p.pos:], p.pos)
	}
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return "", errors.New("result is not a finite number")
	}
	if math.Abs(v) > 1e15 {
		return "", errors.New("result is out of range (limit 1e15)")
	}
	// 15 significant digits hide binary floating-point noise (0.1+0.2 prints
	// as 0.3) without rounding exact large integers into wrong values.
	return strconv.FormatFloat(v, 'g', 15, 64), nil
}

type parser struct {
	src string
	pos int
}

func (p *parser) space() {
	for p.pos < len(p.src) {
		switch p.src[p.pos] {
		case ' ', '\t', '\r', '\n':
			p.pos++
		default:
			return
		}
	}
}

func (p *parser) peek() byte {
	p.space()
	if p.pos >= len(p.src) {
		return 0
	}
	return p.src[p.pos]
}

func (p *parser) expr() (float64, error) {
	v, err := p.term()
	if err != nil {
		return 0, err
	}
	for {
		switch p.peek() {
		case '+':
			p.pos++
			r, err := p.term()
			if err != nil {
				return 0, err
			}
			v += r
		case '-':
			p.pos++
			r, err := p.term()
			if err != nil {
				return 0, err
			}
			v -= r
		default:
			return v, nil
		}
	}
}

func (p *parser) term() (float64, error) {
	v, err := p.unary()
	if err != nil {
		return 0, err
	}
	for {
		switch p.peek() {
		case '*':
			p.pos++
			r, err := p.unary()
			if err != nil {
				return 0, err
			}
			v *= r
		case '/':
			p.pos++
			r, err := p.unary()
			if err != nil {
				return 0, err
			}
			if r == 0 {
				return 0, errors.New("division by zero")
			}
			v /= r
		case '%':
			p.pos++
			r, err := p.unary()
			if err != nil {
				return 0, err
			}
			if r == 0 {
				return 0, errors.New("division by zero")
			}
			v = math.Mod(v, r)
		default:
			return v, nil
		}
	}
}

func (p *parser) unary() (float64, error) {
	switch p.peek() {
	case '+':
		p.pos++
		return p.unary()
	case '-':
		p.pos++
		v, err := p.unary()
		return -v, err
	}
	return p.power()
}

func (p *parser) power() (float64, error) {
	v, err := p.primary()
	if err != nil {
		return 0, err
	}
	if p.peek() == '^' {
		p.pos++
		e, err := p.unary()
		if err != nil {
			return 0, err
		}
		if math.Abs(e) > 64 && math.Abs(v) > 1 {
			return 0, errors.New("exponent is too large")
		}
		return math.Pow(v, e), nil
	}
	return v, nil
}

func (p *parser) primary() (float64, error) {
	if p.peek() == '(' {
		p.pos++
		v, err := p.expr()
		if err != nil {
			return 0, err
		}
		if p.peek() != ')' {
			return 0, errors.New("missing closing parenthesis")
		}
		p.pos++
		return v, nil
	}
	start := p.pos
	for p.pos < len(p.src) {
		c := p.src[p.pos]
		if (c >= '0' && c <= '9') || c == '.' {
			p.pos++
			continue
		}
		break
	}
	if start == p.pos {
		if p.pos >= len(p.src) {
			return 0, errors.New("unexpected end of expression")
		}
		return 0, fmt.Errorf("unexpected character %q at position %d", p.src[p.pos], p.pos)
	}
	v, err := strconv.ParseFloat(p.src[start:p.pos], 64)
	if err != nil {
		return 0, fmt.Errorf("invalid number %q", p.src[start:p.pos])
	}
	return v, nil
}
