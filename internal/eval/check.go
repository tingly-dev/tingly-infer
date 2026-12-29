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
	"unicode"
	"unicode/utf8"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/textmatch"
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
	// Skipped marks a host-pinned check that was not compared on this host
	// (see Check.Host); it counts as passed.
	Skipped bool `json:"skipped,omitempty"`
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
		if schema.containerExtractionAllowed() {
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
	case CheckEcho:
		subject, err := checkSubject(s.Text, c.Field)
		if err != nil {
			return fail(c, "%v", err)
		}
		values := c.EchoValues()
		if c.Whole != nil && *c.Whole {
			if !textmatch.Equals(subject, values...) {
				return fail(c, "output %q is not %q (tolerant)", truncate(subject, 120), strings.Join(values, `" or "`))
			}
		} else if !textmatch.Echoes(subject, values...) {
			return fail(c, "output %q does not echo %q (tolerant)", truncate(subject, 120), strings.Join(values, `" or "`))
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

// EvaluateOnHost applies one check on host (BaselineHost form; "" means
// unknown). A check pinned to another host is skipped, except that seed_hash
// still requires every run to produce the same output.
func EvaluateOnHost(c *Check, samples []Sample, host string) CheckResult {
	if c.Host == "" || host == "" || c.Host == host {
		return Evaluate(c, samples)
	}
	note := fmt.Sprintf("value recorded on %s, not compared on %s", c.Host, host)
	if c.Type == CheckSeedHash {
		loose := *c
		loose.Value = nil
		res := Evaluate(&loose, samples)
		if res.Passed {
			res.Detail, res.Skipped = "runs agree; "+note, true
		}
		return res
	}
	return CheckResult{Name: c.Name, Type: c.Type, Passed: true, Skipped: true, Detail: note}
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
	var schemaMismatch string
	var argsMatched bool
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
			if c.toolSchema != nil {
				schemaMismatch = fmt.Sprintf("tool %s arguments are not valid JSON: %v", name, err)
			} else {
				mismatch = fmt.Sprintf("tool %s arguments are not valid JSON: %v", name, err)
			}
			continue
		}
		obj, ok := actual.(map[string]any)
		if !ok {
			if c.toolSchema != nil {
				schemaMismatch = fmt.Sprintf("tool %s arguments are not a JSON object: %s", name, truncate(raw, 100))
			} else {
				mismatch = fmt.Sprintf("tool %s arguments are not a JSON object: %s", name, truncate(raw, 100))
			}
			continue
		}
		if c.toolSchema != nil {
			if err := c.toolSchema.Validate(obj); err != nil {
				schemaMismatch = fmt.Sprintf("tool %s arguments do not match schema: %v", name, err)
				continue
			}
			if c.StrictArgsValue() {
				if err := validateStrictArgs(c.toolSchema.root, obj, "$"); err != nil {
					schemaMismatch = fmt.Sprintf("tool %s arguments are not strict: %v", name, err)
					continue
				}
			}
		}
		if len(c.Args) == 0 || subsetMatch(c.Args, obj) {
			if c.toolSchema == nil {
				return pass(c)
			}
			// With schema validation every matching call must be valid, so
			// remember the args match and finish validating the rest.
			argsMatched = true
			continue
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
	if schemaMismatch != "" {
		return fail(c, "%s", schemaMismatch)
	}
	if argsMatched {
		return pass(c)
	}
	if mismatch != "" {
		return fail(c, "%s", mismatch)
	}
	return fail(c, "no tool call named %q; called %s", c.Tool, strings.Join(seen, ", "))
}

func numericValue(c *Check, text string) (float64, error) {
	if c.Field != "" {
		found, root, ok := extractJSONFieldValue(text, c.Field)
		if !ok {
			if root == nil {
				return 0, fmt.Errorf("%s", noJSONDetail(fieldRootShape(c.Field), text))
			}
			return 0, fmt.Errorf("field %q not found in output JSON: %s", c.Field, truncate(jsonCompact(root), 120))
		}
		if f, isNum, err := toFloatAny(found); isNum {
			if err != nil {
				if errors.Is(err, strconv.ErrRange) {
					return 0, fmt.Errorf("field %q is out of range for float64: %s", c.Field, jsonCompact(found))
				}
				return 0, fmt.Errorf("field %q is not a number: %s", c.Field, jsonCompact(found))
			}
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
			if errors.Is(err, strconv.ErrRange) {
				return 0, fmt.Errorf("field %q is out of range for float64: %s", c.Field, jsonCompact(found))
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

func toFloatAny(v any) (float64, bool, error) {
	switch x := v.(type) {
	case json.Number:
		f, err := x.Float64()
		return f, true, err
	case float64:
		return x, true, nil
	case int:
		return float64(x), true, nil
	}
	return 0, false, nil
}

var numberRE = regexp.MustCompile(`-?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?`)

// primaryAnswerCueRE matches explicit "answer" cues. Underscore-prefixed or
// -suffixed labels such as final_answer and answer_value count as word
// separators, while identifiers like unanswered do not.
var primaryAnswerCueRE = regexp.MustCompile(`(?i)(?:^|[^A-Za-z0-9])answer(?:\b|_)|答案`)

// answerCueRE matches secondary answer cues. Underscore labels are accepted,
// while identifiers like subtotal do not match. Explicit answer cues are
// preferred over these so a trailing total/result does not replace the answer.
var answerCueRE = regexp.MustCompile(`(?i)(?:^|[^A-Za-z0-9])(?:result|results|total)(?:\b|_)|结果`)

// equalsCueRE matches equation cues; their answer is whichever side of the
// equation has fewer standalone numbers (a lone result), so both "17 + 25 = 42"
// and "42 = 6 * 7" select 42. Comparison operators are filtered separately.
var equalsCueRE = regexp.MustCompile(`(?i)\bequals\b|等于|=`)

// selectStandaloneNumber returns the numeric literal to use for a field-less
// numeric check. Only standalone tokens count: not embedded in an ASCII
// identifier before the literal (letters, digits, underscore), not the suffix
// of a hyphenated name like GPT-4, and not part of a dotted version or address
// like 1.2.3. Trailing unit letters (42ms, 3.5s) are allowed, while radix
// prefixes (0x2A), incomplete exponents (1e) and ordinals (2nd) are not.
// Cues are considered from right to left: an answer word cue uses the first
// standalone token after it; an equation cue picks the lone-result side;
// otherwise the first standalone token is used (so trailing auxiliary numbers
// do not replace a leading answer).
func selectStandaloneNumber(text string) (string, bool) {
	matches := numberRE.FindAllStringIndex(text, -1)
	standalone := make([][]int, 0, len(matches))
	for _, loc := range matches {
		start, end := loc[0], loc[1]
		dotIdx := start
		if text[dotIdx] == '-' && dotIdx+1 < end {
			dotIdx++
		}
		if text[dotIdx] == '.' && !leadingDecimalContext(text, dotIdx) {
			// The dot is sentence punctuation or an ellipsis; retry the digits
			// after it as the numeric token.
			start = dotIdx + 1
			if start >= end {
				continue
			}
		}
		if isStandaloneNumberToken(text, start, end) {
			standalone = append(standalone, []int{start, end})
		}
	}
	if len(standalone) == 0 {
		return "", false
	}
	primaryCues := primaryAnswerCueRE.FindAllStringIndex(text, -1)
	for i := len(primaryCues) - 1; i >= 0; i-- {
		if tok, ok := firstStandaloneAtOrAfter(text, standalone, primaryCues[i][1]); ok {
			return tok, true
		}
	}
	wordCues := answerCueRE.FindAllStringIndex(text, -1)
	eqCues := equalsCueRE.FindAllStringIndex(text, -1)
	wi, ei := len(wordCues)-1, len(eqCues)-1
	for wi >= 0 || ei >= 0 {
		for ei >= 0 && !isEquationCue(text, eqCues[ei]) {
			ei--
		}
		if wi < 0 && ei < 0 {
			break
		}
		if wi >= 0 && (ei < 0 || wordCues[wi][0] > eqCues[ei][0] ||
			hasSentenceBoundaryBetween(text, wordCues[wi][1], eqCues[ei][0])) {
			if tok, ok := firstStandaloneAtOrAfter(text, standalone, wordCues[wi][1]); ok {
				return tok, true
			}
			wi--
			continue
		}
		if tok, ok := selectEquationSide(text, standalone, eqCues[ei][0], eqCues[ei][1]); ok {
			return tok, true
		}
		ei--
	}
	return text[standalone[0][0]:standalone[0][1]], true
}

func hasSentenceBoundaryBetween(text string, start, end int) bool {
	if start < 0 {
		start = 0
	}
	if end > len(text) {
		end = len(text)
	}
	for i := start; i < end; {
		r, size := utf8.DecodeRuneInString(text[i:])
		if isSentenceBoundaryRune(r) && !(r == '.' && dotBetweenDigits(text, i, i+size)) {
			return true
		}
		i += size
	}
	return false
}

func isEquationCue(text string, loc []int) bool {
	if loc[1]-loc[0] != 1 || text[loc[0]] != '=' {
		return true // equals / 等于
	}
	if loc[0] > 0 && strings.IndexByte("=!<>", text[loc[0]-1]) >= 0 {
		return false
	}
	if loc[1] < len(text) && strings.IndexByte("=><", text[loc[1]]) >= 0 {
		return false
	}
	return true
}

func firstStandaloneAtOrAfter(text string, standalone [][]int, pos int) (string, bool) {
	for _, loc := range standalone {
		if loc[0] < pos {
			continue
		}
		if hasCueSentenceBoundaryBetween(text, pos, loc[0]) {
			return "", false
		}
		return text[loc[0]:loc[1]], true
	}
	return "", false
}

// hasCueSentenceBoundaryBetween reports whether a cue-to-token span crosses a
// sentence boundary. A span consisting only of whitespace, label punctuation
// and simple connector words (for example "Answer:\n" or "is ") is a cue
// label followed by its value, not a sentence break. Dots in decimals and
// common abbreviations such as "approx." are not sentence ends.
func hasCueSentenceBoundaryBetween(text string, start, end int) bool {
	if start < 0 {
		start = 0
	}
	if end > len(text) {
		end = len(text)
	}
	if isCueValueSeparator(text[start:end]) {
		return false
	}
	for i := start; i < end; {
		r, size := utf8.DecodeRuneInString(text[i:])
		if r == '.' {
			if dotBetweenDigits(text, i, i+size) || dotStartsDecimal(text, i, i+size) || isAbbreviationDot(text, start, i) {
				i += size
				continue
			}
			return true
		}
		if r == '\n' || r == '\r' {
			if !isCueValueSeparator(text[start:i]) {
				return true
			}
			i += size
			continue
		}
		if isSentenceBoundaryRune(r) {
			return true
		}
		i += size
	}
	return false
}

func dotStartsDecimal(text string, start, end int) bool {
	return end < len(text) && isASCIIDigit(text[end])
}

// leadingDecimalContext reports whether a dot starting a numeric token can be
// a leading-dot decimal (for example " .5" or "Answer:.5") rather than
// sentence punctuation or an ellipsis before a number ("Result.42", "...42").
func leadingDecimalContext(text string, dot int) bool {
	if dot <= 0 {
		return true
	}
	prev := text[dot-1]
	if prev == '-' {
		return dot == 1 || !isASCIIWordByte(text[dot-2])
	}
	if isASCIIWordByte(prev) || prev == '.' || prev == ')' || prev == ']' || prev == '}' || prev == '"' || prev == '\'' {
		return false
	}
	return true
}

func isAbbreviationDot(text string, start, dot int) bool {
	j := dot
	for j > start && isASCIILetter(text[j-1]) {
		j--
	}
	if j == dot {
		return false
	}
	word := strings.ToLower(text[j:dot])
	switch word {
	case "approx", "approximately", "eg", "ie", "etc", "vs", "fig", "figs", "eq", "eqs", "dr", "mr", "mrs", "ms", "prof", "st", "inc", "ltd", "co", "jr", "sr", "dept", "est":
		return true
	}
	if len(word) == 1 && dot+1 < len(text) && isASCIILetter(text[dot+1]) {
		return true // e.g. / i.e. first dot
	}
	if len(word) == 1 && j > 0 && text[j-1] == '.' {
		return true // second dot of e.g. / i.e.
	}
	return false
}

func isCueValueSeparator(s string) bool {
	connectors := map[string]bool{"is": true, "are": true, "was": true, "were": true, "be": true, "equal": true, "equals": true, "to": true, "the": true, "a": true, "an": true}
	for i := 0; i < len(s); {
		r, size := utf8.DecodeRuneInString(s[i:])
		if unicode.IsSpace(r) {
			i += size
			continue
		}
		switch r {
		case ':', '：', '=', '-', '—', '–', '_', '*', '>', '|', '(', ')', '[', ']':
			i += size
			continue
		}
		if isASCIILetter(s[i]) {
			j := i
			for j < len(s) && isASCIILetter(s[j]) {
				j++
			}
			if connectors[strings.ToLower(s[i:j])] {
				i = j
				continue
			}
		}
		return false
	}
	return true
}

// selectEquationSide picks the lone result side of an equation cue, preferring
// the side with fewer standalone tokens (ties prefer the right side). Sentence
// punctuation bounds both sides; trailing clause punctuation (comma/colon)
// bounds only the right side so an explanation after an equation does not
// unbalance it while a label before the equation can still carry the result.
func selectEquationSide(text string, standalone [][]int, cueStart, cueEnd int) (string, bool) {
	if boundary, aside := equationAsideBoundary(text, cueStart); aside {
		for i := len(standalone) - 1; i >= 0; i-- {
			if standalone[i][1] <= boundary {
				return text[standalone[i][0]:standalone[i][1]], true
			}
		}
		// No answer precedes the explanatory clause (for example a bare
		// parenthetical equation); fall through to normal side selection.
	}
	segStart := equationSegmentStart(text, cueStart)
	segEnd := equationSegmentEnd(text, cueEnd)
	before := standaloneInRange(standalone, segStart, cueStart)
	after := standaloneInRange(standalone, cueEnd, segEnd)
	if len(before) == 0 && len(after) == 0 {
		return "", false
	}
	if len(before) > 0 && (len(after) == 0 || len(before) < len(after)) {
		return text[before[0][0]:before[0][1]], true
	}
	return text[after[0][0]:after[0][1]], true
}

func equationSegmentStart(text string, pos int) int {
	for end := pos; end > 0; {
		r, size := utf8.DecodeLastRuneInString(text[:end])
		start := end - size
		if isSentenceBoundaryRune(r) && !(r == '.' && dotBetweenDigits(text, start, end)) {
			return end
		}
		end = start
	}
	return 0
}

// equationAsideBoundary reports whether an equation cue starting at cueStart
// sits in an explanatory clause after a comma/colon or opening parenthesis
// whose text before the cue contains prose words (for example "answer 42,
// check 10 - 8 = 2"). The returned boundary is just past that punctuation.
func equationAsideBoundary(text string, cueStart int) (int, bool) {
	sentenceStart := equationSegmentStart(text, cueStart)
	var bounds []int
	for i := sentenceStart; i < cueStart; {
		r, size := utf8.DecodeRuneInString(text[i:])
		if isClauseBoundaryRune(r) || r == '(' || r == '[' || r == '（' || r == '【' {
			bounds = append(bounds, i+size)
		}
		i += size
	}
	for i := len(bounds) - 1; i >= 0; i-- {
		if hasProseLetters(text, bounds[i], cueStart) {
			return bounds[i], true
		}
	}
	return 0, false
}

func hasProseLetters(text string, start, end int) bool {
	for i := start; i < end; {
		r, size := utf8.DecodeRuneInString(text[i:])
		if (r == 'e' || r == 'E') && i > start && isASCIIDigit(text[i-1]) {
			if i+1 < end && isASCIIDigit(text[i+1]) {
				i += size
				continue
			}
			if i+2 < end && (text[i+1] == '+' || text[i+1] == '-') && isASCIIDigit(text[i+2]) {
				i += size
				continue
			}
		}
		if unicode.IsLetter(r) {
			return true
		}
		i += size
	}
	return false
}

func equationSegmentEnd(text string, pos int) int {
	for i := pos; i < len(text); {
		r, size := utf8.DecodeRuneInString(text[i:])
		if (isSentenceBoundaryRune(r) || isClauseBoundaryRune(r)) && !(r == '.' && dotBetweenDigits(text, i, i+size)) {
			return i
		}
		i += size
	}
	return len(text)
}

func dotBetweenDigits(text string, start, end int) bool {
	return start > 0 && end < len(text) && isASCIIDigit(text[start-1]) && isASCIIDigit(text[end])
}

func isSentenceBoundaryRune(r rune) bool {
	switch r {
	case '!', '?', ';', '\n', '.', '。', '！', '？', '；':
		return true
	}
	return false
}

func isClauseBoundaryRune(r rune) bool {
	switch r {
	case ',', ':', '，', '：', '、':
		return true
	}
	return false
}

func standaloneInRange(standalone [][]int, lo, hi int) [][]int {
	var out [][]int
	for _, loc := range standalone {
		if loc[0] < lo {
			continue
		}
		if loc[0] >= hi {
			break
		}
		out = append(out, loc)
	}
	return out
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
		if next == '_' || isASCIIDigit(next) {
			return false
		}
		if next == '.' && end+1 < len(text) && isASCIIDigit(text[end+1]) {
			return false
		}
		if (next == 'e' || next == 'E') &&
			(end+1 >= len(text) || !isASCIILetter(text[end+1])) {
			return false // incomplete exponent such as "1e"
		}
		literal := text[start:end]
		unsigned := strings.TrimPrefix(literal, "-")
		if strings.Trim(unsigned, "0.") == "" && strings.IndexByte("xXbBoO", next) >= 0 {
			return false // radix literal prefix such as 0x2A or -0b101
		}
		if hasOrdinalSuffix(text[end:]) {
			return false
		}
	}
	return true
}

func isASCIILetter(c byte) bool {
	return c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z'
}

func hasOrdinalSuffix(rest string) bool {
	if len(rest) < 2 {
		return false
	}
	a, b := rest[0], rest[1]
	if a >= 'A' && a <= 'Z' {
		a += 'a' - 'A'
	}
	if b >= 'A' && b <= 'Z' {
		b += 'a' - 'A'
	}
	ordinal := (a == 's' && b == 't') || (a == 'n' && b == 'd') ||
		(a == 'r' && b == 'd') || (a == 't' && b == 'h')
	return ordinal && (len(rest) == 2 || !isASCIIWordByte(rest[2]))
}

func checkSubject(text, field string) (string, error) {
	if field == "" {
		return text, nil
	}
	found, root, ok := extractJSONFieldValue(text, field)
	if !ok {
		if root == nil {
			return "", fmt.Errorf("%s", noJSONDetail(fieldRootShape(field), text))
		}
		return "", fmt.Errorf("field %q not found in output JSON: %s", field, truncate(jsonCompact(root), 120))
	}
	return fieldString(found), nil
}

// fieldRootShape picks the root JSON shape a dot-separated field path expects:
// a numeric first segment may index an array or name an object key, so both
// shapes are accepted; anything else names an object key.
func fieldRootShape(field string) jsonShape {
	first := field
	if i := strings.IndexByte(field, '.'); i >= 0 {
		first = field[:i]
	}
	if idx, err := strconv.Atoi(first); err == nil && idx >= 0 {
		return shapeArray | shapeObject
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
	scalars := shape&shapeScalar != 0
	switch {
	case objects && !arrays && !scalars:
		return fmt.Sprintf("no complete JSON object found in output: %q", truncate(text, 120))
	case arrays && !objects && !scalars:
		return fmt.Sprintf("no complete JSON array found in output: %q", truncate(text, 120))
	case scalars && !objects && !arrays:
		return fmt.Sprintf("output is not a single JSON value: %q", truncate(text, 120))
	case objects && arrays && !scalars:
		return fmt.Sprintf("no complete JSON object or array found in output: %q", truncate(text, 120))
	}
	var accepted []string
	if objects {
		accepted = append(accepted, "object")
	}
	if arrays {
		accepted = append(accepted, "array")
	}
	accepted = append(accepted, "whole-document scalar")
	return fmt.Sprintf("no accepted JSON value found in output (want %s): %q", strings.Join(accepted, " or "), truncate(text, 120))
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
	return extractJSONCandidate(text, shape, nil)
}

// extractJSONFieldValue extracts the first JSON container matching the field's
// root shape and containing the field. For a numeric first segment (where both
// array and object roots are valid) a container that lacks the field is skipped
// so a later container of the other shape can satisfy it. When no candidate
// contains the field, root is the first matching candidate for error messages.
func extractJSONFieldValue(text, field string) (found any, root any, ok bool) {
	rootShape := fieldRootShape(field)
	if rootShape != shapeArray|shapeObject {
		// Non-numeric paths keep the historical rule: the first matching root
		// is authoritative and a missing field is an error.
		v, ok := extractJSONShape(text, rootShape)
		if !ok {
			return nil, nil, false
		}
		f, ok := lookupField(v, field)
		if !ok {
			return nil, v, false
		}
		return f, v, true
	}
	var first any
	var selected any
	_, matched := extractJSONCandidate(text, rootShape, func(v any) bool {
		if first == nil {
			first = v
		}
		if f, ok := lookupField(v, field); ok {
			found = f
			selected = v
			return true
		}
		return false
	})
	if !matched {
		return nil, first, false
	}
	return found, selected, true
}

func extractJSONCandidate(text string, shape jsonShape, accept func(any) bool) (any, bool) {
	trimmed := strings.TrimSpace(text)
	matches := func(v any) bool {
		return matchesJSONShape(v, shape) && (accept == nil || accept(v))
	}
	// Whole-document values (including scalars) are checked before stripping a
	// code fence so scalar answers match scalar schemas consistently.
	if v, ok := decodeJSONValueStringStrict(trimmed); ok {
		if matches(v) {
			return v, true
		}
		return nil, false
	}
	if shape&(shapeObject|shapeArray) == 0 {
		return nil, false
	}
	fencedBody := ""
	hasFencedBody := false
	if strings.HasPrefix(trimmed, "```") {
		if nl := strings.IndexByte(trimmed, '\n'); nl >= 0 {
			bodyRaw := trimmed[nl+1:]
			rest := ""
			if end := strings.Index(bodyRaw, "```"); end >= 0 {
				rest = bodyRaw[end+3:]
				bodyRaw = bodyRaw[:end]
			}
			body := strings.TrimSpace(bodyRaw)
			if v, ok := decodeJSONValueStringStrict(body); ok {
				// Fences may wrap object/array answers, but scalar candidates
				// must be the whole trimmed answer (matching pure scalar
				// schemas). A wrong-shape or unaccepted fenced value must not
				// stop extraction of a later candidate.
				if matches(v) && valueJSONShape(v)&(shapeObject|shapeArray) != 0 {
					return v, true
				}
				trimmed = rest
			} else {
				// Scan the fenced block and the text after the closing fence as
				// separate candidates so a malformed or truncated container in
				// the fence cannot consume a valid value after it.
				fencedBody = bodyRaw
				hasFencedBody = true
				trimmed = rest
			}
		}
	}
	scanContainers := func(text string) (any, bool) {
		// Bound total scan work: malformed candidates used to rescan the whole
		// remaining suffix at each opener, making extraction quadratic on a
		// short repeated pattern from model output.
		work := 8*len(text) + 64<<10
		for i := 0; i < len(text); {
			if text[i] != '{' && text[i] != '[' {
				i++
				continue
			}
			if !looksLikeJSONContainerStart(text[i:]) {
				// A stray prose brace/bracket that does not begin JSON is noisy
				// text, not a container attempt; skip only the character.
				i++
				continue
			}
			end, closed := jsonContainerEnd(text[i:])
			if closed {
				work -= end
			} else {
				work -= len(text) - i
			}
			if work < 0 {
				return nil, false
			}
			if !closed {
				// The container never closes. If it is a truncated valid JSON
				// prefix, do not enter it and stop so nested values inside a
				// truncated container are never returned. If it fails JSON syntax
				// early (for example a stray "{ " in prose), resume at the syntax
				// error so a later complete value can still be found.
				advance, resume := resumeAfterMalformedContainer(text[i:])
				work -= len(text) - i
				if work < 0 {
					return nil, false
				}
				if !resume {
					return nil, false
				}
				i += advance
				continue
			}
			if end < 1 {
				end = 1
			}
			candidate := text[i : i+end]
			if v, ok := decodeJSONValueStringStrict(candidate); ok && matches(v) {
				return v, true
			}
			i += end
		}
		return nil, false
	}
	if hasFencedBody {
		if v, ok := scanContainers(fencedBody); ok {
			return v, true
		}
	}
	return scanContainers(trimmed)
}

// looksLikeJSONContainerStart reports whether s begins with a brace or
// bracket that plausibly starts a JSON container rather than a stray symbol in
// prose. A malformed object key such as "{ broken: ..." is still treated as a
// container attempt so values nested in it are not extracted.
func looksLikeJSONContainerStart(s string) bool {
	if len(s) < 2 {
		return false
	}
	i := 1
	for i < len(s) && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r') {
		i++
	}
	if i >= len(s) {
		return false
	}
	switch s[0] {
	case '{':
		if s[i] == '"' || s[i] == '}' {
			return true
		}
		return looksLikeMalformedField(s[i:])
	case '[':
		c := s[i]
		return c == '"' || c == '{' || c == '[' || c == ']' || c == '-' ||
			isASCIIDigit(c) || c == 't' || c == 'f' || c == 'n'
	}
	return false
}

func looksLikeMalformedField(s string) bool {
	if s == "" {
		return false
	}
	if s[0] == '{' || s[0] == '[' {
		return true
	}
	inQuote := false
	escaped := false
	for i := 0; i < len(s); {
		r, size := utf8.DecodeRuneInString(s[i:])
		if inQuote {
			if escaped {
				escaped = false
			} else if r == '\\' {
				escaped = true
			} else if r == '"' {
				inQuote = false
			}
			i += size
			continue
		}
		if r == '"' {
			inQuote = true
			i += size
			continue
		}
		if r == ':' || r == '：' {
			return startsLikeJSONValue(s[i+size:])
		}
		if r == '.' {
			if i > 0 && i+size < len(s) && isASCIIWordByte(s[i-1]) && isASCIIWordByte(s[i+size]) {
				i += size
				continue
			}
			return false
		}
		switch r {
		case '{', '[', '}', ']':
			return false
		}
		if isSentenceBoundaryRune(r) {
			return false
		}
		i += size
		if i > 1024 {
			// Real JSON field names and prose keys are short; bounding this
			// lookahead keeps a repeated brace pattern from rescanning the
			// whole suffix at every candidate.
			return false
		}
	}
	return inQuote
}

func startsLikeJSONValue(s string) bool {
	i := 0
	for i < len(s) && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r') {
		i++
	}
	if i >= len(s) {
		return false
	}
	switch s[i] {
	case '{', '[', '"':
		return true
	}
	if isASCIIDigit(s[i]) || s[i] == '-' {
		return startsLikeJSONNumber(s[i:])
	}
	for _, kw := range []string{"true", "false", "null"} {
		if strings.HasPrefix(s[i:], kw) {
			rest := s[i+len(kw):]
			if rest == "" || rest[0] == ' ' || rest[0] == '\t' || rest[0] == '\n' || rest[0] == '\r' || rest[0] == ',' || rest[0] == '}' || rest[0] == ']' {
				return true
			}
		}
	}
	return false
}

func startsLikeJSONNumber(s string) bool {
	i := 0
	if i < len(s) && s[i] == '-' {
		i++
	}
	if i >= len(s) || !isASCIIDigit(s[i]) {
		return false
	}
	for i < len(s) && isASCIIDigit(s[i]) {
		i++
	}
	if i < len(s) && s[i] == '.' {
		i++
		if i >= len(s) || !isASCIIDigit(s[i]) {
			return false
		}
		for i < len(s) && isASCIIDigit(s[i]) {
			i++
		}
	}
	if i < len(s) && (s[i] == 'e' || s[i] == 'E') {
		i++
		if i < len(s) && (s[i] == '+' || s[i] == '-') {
			i++
		}
		if i >= len(s) || !isASCIIDigit(s[i]) {
			return false
		}
		for i < len(s) && isASCIIDigit(s[i]) {
			i++
		}
	}
	for i < len(s) && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r') {
		i++
	}
	if i >= len(s) {
		return true
	}
	return s[i] == ',' || s[i] == '}' || s[i] == ']'
}

// resumeAfterMalformedContainer decides whether scanning can recover from an
// unterminated container starting at s[0]. The only recovery is a later
// container opener swallowed by the malformed candidate's unfinished string
// state (for example a quoted "{" in prose); otherwise the malformed container
// is not entered, so structurally nested openers are never treated as
// top-level candidates. An unexpected EOF (a truncated valid JSON prefix)
// also stops scanning.
func resumeAfterMalformedContainer(s string) (int, bool) {
	dec := json.NewDecoder(strings.NewReader(s))
	dec.UseNumber()
	var v any
	err := dec.Decode(&v)
	if err == nil {
		return 1, true
	}
	var syntaxErr *json.SyntaxError
	if errors.As(err, &syntaxErr) && syntaxErr.Offset > 0 {
		errIdx := int(syntaxErr.Offset) - 1
		if errIdx < 0 {
			errIdx = 0
		}
		if opener := firstOpenerInsideString(s, errIdx); opener >= 0 {
			return opener, true
		}
	}
	return 0, false
}

// firstOpenerInsideString finds the earliest '{' or '[' before limit that lies
// inside a JSON string started by the malformed candidate. Such an opener was
// swallowed as string content (for example a quoted "{" in prose) and should
// be reconsidered as a new candidate.
func firstOpenerInsideString(s string, limit int) int {
	if limit > len(s) {
		limit = len(s)
	}
	inString := false
	escaped := false
	for i := 1; i < limit; i++ {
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
			case '{', '[':
				return i
			}
			continue
		}
		if c == '"' {
			inString = true
		}
	}
	return -1
}

// jsonContainerEnd returns the index just past the closing delimiter matching
// the '{' or '[' at s[0], and whether a closing or mismatched delimiter was
// reached. If the stack is still open at the end of s, closed is false.
func jsonContainerEnd(s string) (int, bool) {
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
				return i + 1, true
			}
			open := stack[len(stack)-1]
			if (open == '{' && c == '}') || (open == '[' && c == ']') {
				stack = stack[:len(stack)-1]
				if len(stack) == 0 {
					return i + 1, true
				}
			} else {
				// Mismatched delimiter: end this malformed candidate here so
				// later well-formed candidates can still be considered.
				return i + 1, true
			}
		}
	}
	return len(s), false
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
