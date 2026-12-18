package eval

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"regexp"
	"strconv"
	"strings"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
)

// Sample is one request result before checks are applied. For chat cases Text
// is the visible answer; for embed and image cases Text is the JSON
// observation of the result (see runner.go).
type Sample struct {
	Text             string
	ToolCalls        []contracts.ToolCall
	FinishReason     string
	PromptTokens     int
	CompletionTokens int
	Error            string
	DurationMS       int64
}

// CheckResult is one check outcome recorded in reports and baselines.
type CheckResult struct {
	Name   string `json:"name"`
	Type   string `json:"type"`
	Passed bool   `json:"passed"`
	Detail string `json:"detail,omitempty"`
}

func pass(c *Check) CheckResult {
	return CheckResult{Name: c.Name, Type: c.Type, Passed: true}
}

func fail(c *Check, format string, args ...any) CheckResult {
	return CheckResult{Name: c.Name, Type: c.Type, Passed: false, Detail: truncate(fmt.Sprintf(format, args...), 300)}
}

// Evaluate applies one check to the case samples. Ordinary checks inspect the
// first sample; seed_hash compares every sample. A sample with a request error
// fails every check.
func Evaluate(c *Check, samples []Sample) CheckResult {
	if len(samples) == 0 {
		return fail(c, "no samples were produced")
	}
	for i, s := range samples {
		if s.Error != "" {
			if len(samples) > 1 {
				return fail(c, "run %d request failed: %s", i+1, s.Error)
			}
			return fail(c, "request failed: %s", s.Error)
		}
	}
	if c.Type == CheckSeedHash {
		return evalSeedHash(c, samples)
	}
	base := samples[0]
	res := evalSingle(c, base)
	if !res.Passed {
		return res
	}
	// -count > 1: every repetition must pass.
	for i := 1; i < len(samples); i++ {
		r := evalSingle(c, samples[i])
		if !r.Passed {
			return fail(c, "run %d failed: %s", i+1, r.Detail)
		}
	}
	return res
}

func evalSingle(c *Check, s Sample) CheckResult {
	switch c.Type {
	case CheckExact:
		subject, err := checkSubject(s.Text, c.Field)
		if err != nil {
			return fail(c, "%v", err)
		}
		want := trimSpacePtr(c.Value)
		got := strings.TrimSpace(subject)
		if c.CaseSensitiveValue() {
			if got != want {
				return fail(c, "got %q, want %q", truncate(got, 120), truncate(want, 120))
			}
		} else if !strings.EqualFold(got, want) {
			return fail(c, "got %q, want %q (case-insensitive)", truncate(got, 120), truncate(want, 120))
		}
		return pass(c)
	case CheckContains:
		subject := s.Text
		want := ""
		if c.Value != nil {
			want = *c.Value
		}
		if c.CaseSensitiveValue() {
			if !strings.Contains(subject, want) {
				return fail(c, "output does not contain %q: %q", truncate(want, 80), truncate(subject, 120))
			}
		} else if !strings.Contains(strings.ToLower(subject), strings.ToLower(want)) {
			return fail(c, "output does not contain %q (case-insensitive): %q", truncate(want, 80), truncate(subject, 120))
		}
		return pass(c)
	case CheckRegex:
		subject, err := checkSubject(s.Text, c.Field)
		if err != nil {
			return fail(c, "%v", err)
		}
		if !c.regexCompiled().MatchString(subject) {
			return fail(c, "output %q does not match %q", truncate(subject, 120), c.regexCompiled().String())
		}
		return pass(c)
	case CheckJSONSchema:
		schema := c.schemaCompiled()
		var v any
		var ok bool
		if schema.objectExtractionAllowed() {
			shape := schema.extractionShape()
			v, ok = extractJSONShape(s.Text, shape)
			if !ok {
				return fail(c, "%s", noJSONDetail(shape, s.Text))
			}
		} else {
			// Scalar and other non-object schemas must match the whole
			// trimmed answer so trailing prose like "42 because ..." cannot
			// pass an integer schema.
			v, ok = parseWholeJSON(s.Text)
			if !ok {
				return fail(c, "output is not a single JSON value: %q", truncate(s.Text, 120))
			}
		}
		if err := schema.Validate(v); err != nil {
			return fail(c, "%v", err)
		}
		return pass(c)
	case CheckToolCall:
		return evalToolCall(c, s)
	case CheckNumeric:
		v, err := numericValue(c, s.Text)
		if err != nil {
			return fail(c, "%v", err)
		}
		diff := math.Abs(v - *c.Target)
		if diff > *c.Tolerance {
			return fail(c, "got %s, want %s ± %s (off by %s)", formatFloat(v), formatFloat(*c.Target), formatFloat(*c.Tolerance), formatFloat(diff))
		}
		return pass(c)
	case CheckMaxTokens:
		if c.FinishReason != "" && s.FinishReason != c.FinishReason {
			return fail(c, "finish_reason %q, want %q", s.FinishReason, c.FinishReason)
		}
		if c.MinTokens != nil && s.CompletionTokens < *c.MinTokens {
			return fail(c, "completion tokens %d, want at least %d", s.CompletionTokens, *c.MinTokens)
		}
		if c.MaxTokens != nil && s.CompletionTokens > *c.MaxTokens {
			return fail(c, "completion tokens %d, want at most %d", s.CompletionTokens, *c.MaxTokens)
		}
		return pass(c)
	default:
		return fail(c, "unknown check type %q", c.Type)
	}
}

func evalSeedHash(c *Check, samples []Sample) CheckResult {
	count := 2
	if c.Count != nil {
		count = *c.Count
	}
	if len(samples) < count {
		return fail(c, "seed_hash needs at least %d runs, got %d", count, len(samples))
	}
	hashes := make([]string, len(samples))
	for i, s := range samples {
		hashes[i] = OutputHash(s.Text, s.ToolCalls)
	}
	for i := 1; i < len(hashes); i++ {
		if hashes[i] != hashes[0] {
			return fail(c, "runs differ: run 1 hash %s, run %d hash %s", hashes[0], i+1, hashes[i])
		}
	}
	if c.Value != nil && hashes[0] != *c.Value {
		return fail(c, "output hash %s, want %s", hashes[0], *c.Value)
	}
	return pass(c)
}

func evalToolCall(c *Check, s Sample) CheckResult {
	if len(s.ToolCalls) == 0 {
		return fail(c, "no tool calls returned (text %q)", truncate(s.Text, 100))
	}
	var seen []string
	var mismatch string
	for _, call := range s.ToolCalls {
		name := call.Function.Name
		seen = append(seen, name+"("+truncate(call.Function.Arguments, 80)+")")
		if name != c.Tool {
			continue
		}
		var actual any
		raw := strings.TrimSpace(call.Function.Arguments)
		if raw == "" {
			actual = map[string]any{}
		} else if err := decodeJSONInto(raw, &actual); err != nil {
			mismatch = fmt.Sprintf("tool %s arguments are not valid JSON: %v", name, err)
			continue
		}
		obj, ok := actual.(map[string]any)
		if !ok {
			mismatch = fmt.Sprintf("tool %s arguments are not a JSON object: %s", name, truncate(raw, 100))
			continue
		}
		if c.toolSchema != nil {
			if err := c.toolSchema.Validate(obj); err != nil {
				mismatch = fmt.Sprintf("tool %s arguments do not match schema: %v", name, err)
				continue
			}
			if c.StrictArgsValue() {
				if err := validateStrictArgs(c.toolSchema.root, obj, "$"); err != nil {
					mismatch = fmt.Sprintf("tool %s arguments are not strict: %v", name, err)
					continue
				}
			}
		}
		if len(c.Args) == 0 || subsetMatch(c.Args, obj) {
			return pass(c)
		}
		for key, want := range c.Args {
			got, present := obj[key]
			if !present {
				mismatch = fmt.Sprintf("tool %s is missing argument %q (got %s)", name, key, truncate(jsonCompact(actual), 100))
				break
			}
			if !subsetMatch(want, got) {
				mismatch = fmt.Sprintf("tool %s argument %q is %s, want %s", name, key, jsonCompact(got), jsonCompact(want))
				break
			}
		}
	}
	if mismatch != "" {
		return fail(c, "%s", mismatch)
	}
	return fail(c, "no tool call named %q; called %s", c.Tool, strings.Join(seen, ", "))
}

func numericValue(c *Check, text string) (float64, error) {
	if c.Field != "" {
		shape := fieldRootShape(c.Field)
		v, ok := extractJSONShape(text, shape)
		if !ok {
			return 0, fmt.Errorf("%s", noJSONDetail(shape, text))
		}
		found, ok := lookupField(v, c.Field)
		if !ok {
			return 0, fmt.Errorf("field %q not found in output JSON: %s", c.Field, truncate(jsonCompact(v), 120))
		}
		if f, ok := toFloatAny(found); ok {
			if isFinite(f) {
				return f, nil
			}
			return 0, fmt.Errorf("field %q is not a finite number: %s", c.Field, jsonCompact(found))
		}
		if s, ok := found.(string); ok {
			f, err := strconv.ParseFloat(strings.TrimSpace(s), 64)
			if err == nil {
				if !isFinite(f) {
					return 0, fmt.Errorf("field %q is not a finite number: %s", c.Field, jsonCompact(found))
				}
				return f, nil
			}
		}
		return 0, fmt.Errorf("field %q is not a number: %s", c.Field, jsonCompact(found))
	}
	loc, ok := selectStandaloneNumber(text)
	if !ok {
		return 0, fmt.Errorf("no number found in output: %q", truncate(text, 100))
	}
	f, err := strconv.ParseFloat(loc, 64)
	if err != nil || !isFinite(f) {
		return 0, fmt.Errorf("numeric literal %q is out of range for float64 (no finite number found in output): %q", loc, truncate(text, 100))
	}
	return f, nil
}

func isFinite(f float64) bool {
	return !math.IsNaN(f) && !math.IsInf(f, 0)
}

func toFloatAny(v any) (float64, bool) {
	switch x := v.(type) {
	case json.Number:
		f, err := x.Float64()
		return f, err == nil
	case float64:
		return x, true
	case int:
		return float64(x), true
	}
	return 0, false
}

var numberRE = regexp.MustCompile(`-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?`)

// answerCueRE matches common words that introduce a final numeric answer.
// The first standalone number after the last cue wins, so reasoning before an
// "answer:" or "= 42" does not beat the result while numbers in trailing
// parentheticals do not replace it.
var answerCueRE = regexp.MustCompile(`(?i)(?:answer|result|results|equals|total)\b|答案|结果|等于`)

// selectStandaloneNumber returns the numeric literal to use for a field-less
// numeric check. Only standalone tokens count: not embedded in an ASCII
// identifier (letters, digits, underscore), not the suffix of a hyphenated
// name like GPT-4, and not part of a dotted version or address like 1.2.3.
// When the output contains an answer cue, the first standalone token after the
// last cue is used (letting the final answer after reasoning win); otherwise
// the first standalone token is used (so trailing auxiliary numbers do not
// replace a leading answer).
func selectStandaloneNumber(text string) (string, bool) {
	matches := numberRE.FindAllStringIndex(text, -1)
	standalone := make([][]int, 0, len(matches))
	for _, loc := range matches {
		if isStandaloneNumberToken(text, loc[0], loc[1]) {
			standalone = append(standalone, loc)
		}
	}
	if len(standalone) == 0 {
		return "", false
	}
	cueEnd := -1
	for _, loc := range answerCueRE.FindAllStringIndex(text, -1) {
		cueEnd = loc[1]
	}
	if cueEnd < 0 {
		if idx := strings.LastIndexByte(text, '='); idx >= 0 {
			cueEnd = idx + 1
		}
	}
	if cueEnd >= 0 {
		for _, loc := range standalone {
			if loc[0] >= cueEnd {
				return text[loc[0]:loc[1]], true
			}
		}
	}
	return text[standalone[0][0]:standalone[0][1]], true
}

func isStandaloneNumberToken(text string, start, end int) bool {
	if start > 0 {
		prev := text[start-1]
		if isASCIIWordByte(prev) {
			return false
		}
		if prev == '-' && start >= 2 && isASCIIWordByte(text[start-2]) {
			return false
		}
		if prev == '.' && start >= 2 && isASCIIDigit(text[start-2]) {
			return false
		}
	}
	if end < len(text) {
		next := text[end]
		if isASCIIWordByte(next) {
			return false
		}
		if next == '.' && end+1 < len(text) && isASCIIDigit(text[end+1]) {
			return false
		}
	}
	return true
}

func checkSubject(text, field string) (string, error) {
	if field == "" {
		return text, nil
	}
	shape := fieldRootShape(field)
	v, ok := extractJSONShape(text, shape)
	if !ok {
		return "", fmt.Errorf("%s", noJSONDetail(shape, text))
	}
	found, ok := lookupField(v, field)
	if !ok {
		return "", fmt.Errorf("field %q not found in output JSON: %s", field, truncate(jsonCompact(v), 120))
	}
	return fieldString(found), nil
}

// fieldRootShape picks the root JSON shape a dot-separated field path expects:
// a numeric first segment indexes an array, anything else names an object key.
func fieldRootShape(field string) jsonShape {
	first := field
	if i := strings.IndexByte(field, '.'); i >= 0 {
		first = field[:i]
	}
	if idx, err := strconv.Atoi(first); err == nil && idx >= 0 {
		return shapeArray
	}
	return shapeObject
}

func fieldString(v any) string {
	switch x := v.(type) {
	case string:
		return x
	case nil:
		return "null"
	case bool:
		return strconv.FormatBool(x)
	case json.Number:
		return x.String()
	default:
		return jsonCompact(v)
	}
}

// lookupField walks a dot-separated path over decoded JSON. Array segments are
// non-negative decimal indexes.
func lookupField(v any, field string) (any, bool) {
	cur := v
	for _, seg := range strings.Split(field, ".") {
		switch x := cur.(type) {
		case map[string]any:
			next, ok := x[seg]
			if !ok {
				return nil, false
			}
			cur = next
		case []any:
			idx, err := strconv.Atoi(seg)
			if err != nil || idx < 0 || idx >= len(x) {
				return nil, false
			}
			cur = x[idx]
		default:
			return nil, false
		}
	}
	return cur, true
}

// subsetMatch checks that every key present in expected exists in actual and
// matches; nested objects match recursively as subsets, while arrays and
// scalars must be equal.
func subsetMatch(expected, actual any) bool {
	switch e := expected.(type) {
	case map[string]any:
		a, ok := actual.(map[string]any)
		if !ok {
			return false
		}
		for k, ev := range e {
			av, ok := a[k]
			if !ok || !subsetMatch(ev, av) {
				return false
			}
		}
		return true
	default:
		return jsonValuesEqual(expected, actual)
	}
}

func decodeJSONInto(raw string, dst *any) error {
	dec := json.NewDecoder(strings.NewReader(raw))
	dec.UseNumber()
	if err := dec.Decode(dst); err != nil {
		return err
	}
	if err := dec.Decode(new(any)); err != io.EOF {
		if err == nil {
			return errors.New("unexpected trailing data")
		}
		return err
	}
	return nil
}

// jsonShape is a bitmask of acceptable top-level JSON value shapes.
type jsonShape uint8

const (
	shapeObject jsonShape = 1 << iota
	shapeArray
	shapeScalar // string, number, boolean or null
	shapeAny    = shapeObject | shapeArray | shapeScalar
)

func valueJSONShape(v any) jsonShape {
	switch v.(type) {
	case map[string]any:
		return shapeObject
	case []any:
		return shapeArray
	default:
		return shapeScalar
	}
}

func matchesJSONShape(v any, shape jsonShape) bool {
	return shape&valueJSONShape(v) != 0
}

func noJSONDetail(shape jsonShape, text string) string {
	objects := shape&shapeObject != 0
	arrays := shape&shapeArray != 0
	switch {
	case objects && !arrays:
		return fmt.Sprintf("no complete JSON object found in output: %q", truncate(text, 120))
	case arrays && !objects:
		return fmt.Sprintf("no complete JSON array found in output: %q", truncate(text, 120))
	default:
		return fmt.Sprintf("no complete JSON object or array found in output: %q", truncate(text, 120))
	}
}

// extractJSON finds the first complete JSON object or array in a model answer
// for object schemas: a whole-document answer, a fenced ```json block, or a
// JSON object/array embedded in surrounding prose. The whole answer must parse
// as a complete document before scanning; scalar/non-object schemas are checked
// with parseWholeJSON instead so trailing prose is rejected.
func extractJSON(text string) (any, bool) {
	return extractJSONShape(text, shapeAny)
}

// extractJSONShape extracts the first complete JSON value matching shape. A
// strict whole-document value is taken as-is when it matches (or rejected when
// it does not, rather than scanning inside it). In prose, a mismatched
// container is skipped as a whole and a malformed or unterminated container is
// not entered, so nested values are not mistaken for the answer.
func extractJSONShape(text string, shape jsonShape) (any, bool) {
	trimmed := strings.TrimSpace(text)
	if strings.HasPrefix(trimmed, "```") {
		if nl := strings.IndexByte(trimmed, '\n'); nl >= 0 {
			body := trimmed[nl+1:]
			if end := strings.Index(body, "```"); end >= 0 {
				body = body[:end]
			}
			trimmed = strings.TrimSpace(body)
		}
	}
	if v, ok := decodeJSONValueStringStrict(trimmed); ok {
		if matchesJSONShape(v, shape) {
			return v, true
		}
		return nil, false
	}
	for i := 0; i < len(trimmed); {
		if trimmed[i] != '{' && trimmed[i] != '[' {
			i++
			continue
		}
		end := jsonContainerEnd(trimmed[i:])
		if end < 1 {
			end = 1
		}
		candidate := trimmed[i : i+end]
		if v, ok := decodeJSONValueStringStrict(candidate); ok && matchesJSONShape(v, shape) {
			return v, true
		}
		i += end
	}
	return nil, false
}

// jsonContainerEnd returns the index just past the closing delimiter matching
// the '{' or '[' at s[0]. An unterminated container consumes the rest of s so
// values nested inside a malformed container are never scanned.
func jsonContainerEnd(s string) int {
	var stack []byte
	inString := false
	escaped := false
	for i := 0; i < len(s); i++ {
		c := s[i]
		if inString {
			if escaped {
				escaped = false
				continue
			}
			switch c {
			case '\\':
				escaped = true
			case '"':
				inString = false
			}
			continue
		}
		switch c {
		case '"':
			inString = true
		case '{', '[':
			stack = append(stack, c)
		case '}', ']':
			if len(stack) == 0 {
				return i + 1
			}
			open := stack[len(stack)-1]
			if (open == '{' && c == '}') || (open == '[' && c == ']') {
				stack = stack[:len(stack)-1]
				if len(stack) == 0 {
					return i + 1
				}
			} else {
				// Mismatched delimiter: end this malformed candidate here so
				// later well-formed candidates can still be considered.
				return i + 1
			}
		}
	}
	return len(s)
}

// parseWholeJSON parses the entire trimmed output as one JSON value. Any
// trailing non-whitespace text is rejected.
func parseWholeJSON(text string) (any, bool) {
	return decodeJSONValueStringStrict(strings.TrimSpace(text))
}

func decodeJSONValueStringStrict(s string) (any, bool) {
	dec := json.NewDecoder(strings.NewReader(s))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return nil, false
	}
	if err := dec.Decode(new(any)); err != io.EOF {
		return nil, false
	}
	return v, true
}

// canonicalArguments normalizes tool arguments so key order and whitespace do
// not affect output hashes. Invalid JSON is hashed as trimmed raw text.
func canonicalArguments(raw string) string {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return "{}"
	}
	dec := json.NewDecoder(strings.NewReader(raw))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return raw
	}
	if err := dec.Decode(new(any)); err != io.EOF {
		return raw
	}
	out, err := json.Marshal(v)
	if err != nil {
		return raw
	}
	return string(out)
}

// OutputHash is the canonical SHA-256 of a structured output: the visible
// answer followed by each tool call's name and canonical arguments. Tool call
// IDs are excluded because they are generated per request.
func OutputHash(text string, calls []contracts.ToolCall) string {
	h := sha256.New()
	h.Write([]byte(text))
	for _, call := range calls {
		h.Write([]byte{0})
		h.Write([]byte(call.Function.Name))
		h.Write([]byte{0})
		h.Write([]byte(canonicalArguments(call.Function.Arguments)))
	}
	return hex.EncodeToString(h.Sum(nil))
}

func trimSpacePtr(p *string) string {
	if p == nil {
		return ""
	}
	return strings.TrimSpace(*p)
}

func formatFloat(f float64) string {
	return strconv.FormatFloat(f, 'g', -1, 64)
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	runes := []rune(s)
	if len(runes) <= n {
		return s
	}
	return string(runes[:n]) + "…"
}

// MatchError reports whether an error message matches a case's expect_error
// substring (case-insensitive).
func MatchError(errText, expect string) bool {
	return strings.Contains(strings.ToLower(errText), strings.ToLower(expect))
}
