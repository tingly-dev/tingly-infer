package observe

import (
	"bufio"
	"fmt"
	"io"
	"strconv"
	"strings"
)

// Parsed is one sample line of a text exposition.
type Parsed struct {
	Name   string
	Labels map[string]string
	Value  float64
}

// ParseText strictly reads the subset of the Prometheus text format that
// Exposition writes. It checks that every sample belongs to the family
// announced by the preceding TYPE line and that families are not repeated.
// It exists to verify the output in tests and by embedding callers.
func ParseText(r io.Reader) (samples []Parsed, types map[string]string, err error) {
	types = map[string]string{}
	sc := bufio.NewScanner(r)
	sc.Buffer(nil, 1<<20)
	current, line := "", 0
	for sc.Scan() {
		line++
		text := sc.Text()
		fail := func(msg string) error { return fmt.Errorf("line %d: %s: %q", line, msg, text) }
		if rest, ok := strings.CutPrefix(text, "# "); ok {
			kind, rest, _ := strings.Cut(rest, " ")
			name, arg, _ := strings.Cut(rest, " ")
			switch kind {
			case "HELP":
			case "TYPE":
				if _, dup := types[name]; dup {
					return nil, nil, fail("repeated family")
				}
				switch arg {
				case "counter", "gauge", "histogram":
				default:
					return nil, nil, fail("unknown type")
				}
				types[name], current = arg, name
			default:
				return nil, nil, fail("unknown comment")
			}
			if !validName(name) {
				return nil, nil, fail("invalid metric name")
			}
			continue
		}
		s, err := parseSample(text)
		if err != nil {
			return nil, nil, fail(err.Error())
		}
		base := s.Name
		if types[current] == "histogram" {
			for _, suffix := range []string{"_bucket", "_sum", "_count"} {
				if b, ok := strings.CutSuffix(s.Name, suffix); ok && b == current {
					base = b
				}
			}
		}
		if base != current {
			return nil, nil, fail("sample outside its family")
		}
		samples = append(samples, s)
	}
	return samples, types, sc.Err()
}

func validName(s string) bool {
	for i, c := range s {
		if !(c == '_' || c == ':' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || i > 0 && c >= '0' && c <= '9') {
			return false
		}
	}
	return s != ""
}

func parseSample(text string) (Parsed, error) {
	p := Parsed{Labels: map[string]string{}}
	i := strings.IndexAny(text, "{ ")
	if i <= 0 {
		return p, fmt.Errorf("missing value")
	}
	p.Name, text = text[:i], text[i:]
	if !validName(p.Name) {
		return p, fmt.Errorf("invalid metric name")
	}
	if strings.HasPrefix(text, "{") {
		text = text[1:]
		for !strings.HasPrefix(text, "}") {
			eq := strings.Index(text, `="`)
			if eq <= 0 {
				return p, fmt.Errorf("malformed label")
			}
			name := text[:eq]
			if !validName(name) || strings.Contains(name, ":") {
				return p, fmt.Errorf("invalid label name")
			}
			text = text[eq+2:]
			var v strings.Builder
			for {
				if text == "" {
					return p, fmt.Errorf("unterminated label value")
				}
				c := text[0]
				text = text[1:]
				if c == '"' {
					break
				}
				if c == '\n' {
					return p, fmt.Errorf("raw newline in label")
				}
				if c == '\\' {
					if text == "" {
						return p, fmt.Errorf("dangling escape")
					}
					switch text[0] {
					case '\\', '"':
						v.WriteByte(text[0])
					case 'n':
						v.WriteByte('\n')
					default:
						return p, fmt.Errorf("invalid escape")
					}
					text = text[1:]
					continue
				}
				v.WriteByte(c)
			}
			if _, dup := p.Labels[name]; dup {
				return p, fmt.Errorf("repeated label")
			}
			p.Labels[name] = v.String()
			text = strings.TrimPrefix(text, ",")
		}
		text = text[1:]
	}
	value, ok := strings.CutPrefix(text, " ")
	if !ok {
		return p, fmt.Errorf("missing value separator")
	}
	v, err := strconv.ParseFloat(value, 64)
	if err != nil {
		return p, err
	}
	p.Value = v
	return p, nil
}
