package template

import (
	"errors"
	"fmt"
	"reflect"
	"strings"

	"github.com/nikolalohinski/gonja/v2"
	"github.com/nikolalohinski/gonja/v2/builtins"
	controlStructures "github.com/nikolalohinski/gonja/v2/builtins/control_structures"
	"github.com/nikolalohinski/gonja/v2/config"
	"github.com/nikolalohinski/gonja/v2/exec"
	"github.com/nikolalohinski/gonja/v2/nodes"
	"github.com/nikolalohinski/gonja/v2/parser"
	"github.com/nikolalohinski/gonja/v2/tokens"
)

// Chat templates come from GGUF metadata or local override files. They are
// semi-trusted: a hostile template must not be able to exhaust memory or CPU
// with a few bytes of source. gonja evaluates expressions eagerly, so output
// is only bounded by the writer after a value already exists. The sandbox
// therefore removes or bounds every builtin that grows a value by an amount
// the template chooses (repetition, padding, fill and generator functions).
// Padding and fill builtins stay available with bounded widths and counts.
//
// Concatenation (`~`, `+`) cannot be hooked in gonja's evaluator. Repeated
// self-concatenation needs state, so every `set` checks the size of what it
// assigned (see sizedSet), and compile caps the number of concatenation
// operators. One expression can therefore build at most maxConcat+1 copies
// of values that each fit in MaxBytes.

// maxRange bounds the total items produced by range() in one render, so
// nested loops over range cannot run for an unbounded time. gonja allocates
// roughly 1.8 KiB per loop iteration, so the bound also keeps a small hostile
// template (a loop over range with one literal byte) to tens of MiB rather
// than hundreds. Chat templates loop over messages, not range().
const maxRange = 1 << 14

// maxConcat bounds the `~` and `+` operators in one template.
const maxConcat = 256

// maxFill bounds batch and slice counts and the indent width.
const maxFill = 1024

// Filters without a template-controlled amplification factor. center,
// indent, format, batch and slice are added below with bounds. Excluded:
// wordwrap (wrapstring per line), random, urlize, xmlattr, filesizeformat,
// pprint.
var safeFilters = []string{"abs", "attr", "capitalize", "count", "d", "default", "dictsort", "e", "escape",
	"first", "float", "forceescape", "groupby", "int", "items", "join", "last", "length", "list", "lower",
	"map", "max", "min", "reject", "rejectattr", "reverse", "round", "safe", "select", "selectattr", "sort",
	"string", "striptags", "sum", "title", "trim", "truncate", "unique", "upper", "urlencode", "wordcount"}

// String methods without padding or format widths. center, ljust, rjust,
// zfill and format are added below with bounds. Excluded: expandtabs,
// format_map.
var safeStrMethods = []string{"capitalize", "capwords", "casefold", "count", "encode", "endswith", "find",
	"isalnum", "isalpha", "isascii", "isdecimal", "isdigit", "islower", "isnumeric", "isprintable", "isspace",
	"istitle", "isupper", "join", "lower", "lstrip", "partition", "removeprefix", "removesuffix", "rfind",
	"rpartition", "rsplit", "rstrip", "split", "splitlines", "startswith", "strip", "swapcase", "title", "upper"}

var errAmplify = errors.New("chat template value exceeds the render limit")

// sandbox returns a private environment. gonja's process-wide defaults stay
// unchanged for applications embedding Infer.
func sandbox() *exec.Environment {
	env := *gonja.DefaultEnvironment
	filters := map[string]exec.FilterFunction{}
	for _, name := range safeFilters {
		if fn, ok := builtins.Filters.Get(name); ok {
			filters[name] = fn
		}
	}
	if fn, ok := builtins.Filters.Get("replace"); ok {
		filters["replace"] = func(e *exec.Evaluator, in *exec.Value, params *exec.VarArgs) *exec.Value {
			if !replaceFits(in.String(), params) {
				return exec.AsValue(errAmplify)
			}
			return fn(e, in, params)
		}
	}
	if fn, ok := builtins.Filters.Get("tojson"); ok {
		filters["tojson"] = func(e *exec.Evaluator, in *exec.Value, params *exec.VarArgs) *exec.Value {
			if n := params.KwArgs["indent"]; n != nil && n.IsInteger() && (n.Integer() < 0 || n.Integer() > 8) {
				return exec.AsValue(errAmplify)
			}
			return fn(e, in, params)
		}
	}
	bound := func(name string, fits func(in *exec.Value, params *exec.VarArgs) bool) {
		if fn, ok := builtins.Filters.Get(name); ok {
			filters[name] = func(e *exec.Evaluator, in *exec.Value, params *exec.VarArgs) *exec.Value {
				if !fits(in, params) {
					return exec.AsValue(errAmplify)
				}
				return fn(e, in, params)
			}
		}
	}
	bound("center", func(_ *exec.Value, p *exec.VarArgs) bool { return intAtMost(p, 0, "width", MaxBytes) })
	bound("batch", func(_ *exec.Value, p *exec.VarArgs) bool { return intAtMost(p, 0, "linecount", maxFill) })
	bound("slice", func(_ *exec.Value, p *exec.VarArgs) bool { return intAtMost(p, 0, "slices", maxFill) })
	bound("format", func(in *exec.Value, _ *exec.VarArgs) bool { return narrowFormat(in.String()) })
	bound("indent", func(in *exec.Value, p *exec.VarArgs) bool {
		width := 4
		if v := arg(p, 0, "width"); v != nil {
			if v.IsInteger() {
				width = v.Integer()
			} else {
				width = len(v.String())
			}
		}
		s := in.String()
		return width <= 16 && len(s)+(strings.Count(s, "\n")+1)*max(width, 0) <= MaxBytes
	})
	env.Filters = exec.NewFilterSet(filters)

	str := map[string]exec.Method[string]{}
	for _, name := range safeStrMethods {
		if fn, ok := builtins.Methods.Str.Get(name); ok {
			str[name] = fn
		}
	}
	if fn, ok := builtins.Methods.Str.Get("replace"); ok {
		str["replace"] = func(self string, v *exec.Value, params *exec.VarArgs) (any, error) {
			if !replaceFits(self, params) {
				return nil, errAmplify
			}
			return fn(self, v, params)
		}
	}
	boundStr := func(name string, fits func(self string, params *exec.VarArgs) bool) {
		if fn, ok := builtins.Methods.Str.Get(name); ok {
			str[name] = func(self string, v *exec.Value, params *exec.VarArgs) (any, error) {
				if !fits(self, params) {
					return nil, errAmplify
				}
				return fn(self, v, params)
			}
		}
	}
	for _, name := range []string{"center", "ljust", "rjust", "zfill"} {
		boundStr(name, func(_ string, p *exec.VarArgs) bool { return intAtMost(p, 0, "width", MaxBytes) })
	}
	boundStr("format", func(self string, _ *exec.VarArgs) bool { return narrowFormat(self) })
	env.Methods.Str = exec.NewMethodSet(str)

	// range is bound per render with its own budget; lipsum and gettext are
	// not needed by chat templates.
	globals := map[string]any{}
	for _, name := range []string{"cycler", "dict", "joiner", "namespace"} {
		if v, ok := builtins.GlobalFunctions.Get(name); ok {
			globals[name] = v
		}
	}
	env.Context = exec.NewContext(globals)
	return &env
}

// arg returns a keyword or positional argument, or nil.
func arg(params *exec.VarArgs, i int, name string) *exec.Value {
	if v := params.KwArgs[name]; v != nil {
		return v
	}
	if i < len(params.Args) {
		return params.Args[i]
	}
	return nil
}

// intAtMost accepts a missing or non-integer argument (the builtin rejects
// it) and an integer up to limit.
func intAtMost(params *exec.VarArgs, i int, name string, limit int) bool {
	v := arg(params, i, name)
	return v == nil || !v.IsInteger() || v.Integer() <= limit
}

// narrowFormat rejects format strings whose field widths could be large:
// widths of four or more digits, and widths taken from arguments.
func narrowFormat(f string) bool {
	run := 0
	for i := 0; i < len(f); i++ {
		if c := f[i]; c >= '0' && c <= '9' {
			if run++; run > 3 {
				return false
			}
		} else {
			run = 0
		}
	}
	return !strings.Contains(f, "*") && !strings.Contains(f, ":{")
}

// replaceFits bounds the result of replace(old, new[, count]) before it is
// built: every occurrence of old (every rune boundary when old is empty)
// may grow by len(new)-len(old) bytes.
func replaceFits(s string, params *exec.VarArgs) bool {
	old, repl := arg(params, 0, "old"), arg(params, 1, "new")
	if old == nil || repl == nil || len(repl.String()) <= len(old.String()) {
		return true
	}
	n := len(s) + 1
	if o := old.String(); o != "" {
		n = strings.Count(s, o)
	}
	if c := arg(params, 2, "count"); c != nil && c.IsInteger() && c.Integer() >= 0 {
		n = min(n, c.Integer())
	}
	return len(s)+n*(len(repl.String())-len(old.String())) <= MaxBytes
}

// boundedRange replaces gonja's range, which streams from a goroutine that
// leaks when a loop breaks early and has no upper bound.
func boundedRange(budget *int) func(*exec.Evaluator, *exec.VarArgs) ([]int, error) {
	return func(_ *exec.Evaluator, params *exec.VarArgs) ([]int, error) {
		start, stop, step := 0, 0, 1
		args := params.Args
		for _, a := range args {
			if !a.IsInteger() {
				return nil, errors.New("range expects integers")
			}
		}
		switch len(args) {
		case 1:
			stop = args[0].Integer()
		case 2:
			start, stop = args[0].Integer(), args[1].Integer()
		case 3:
			start, stop, step = args[0].Integer(), args[1].Integer(), args[2].Integer()
		default:
			return nil, errors.New("range expects [start, ]stop[, step]")
		}
		if step == 0 {
			return nil, errors.New("range step cannot be 0")
		}
		var out []int
		for i := start; (step > 0 && i < stop) || (step < 0 && i > stop); {
			if *budget <= 0 {
				return nil, errors.New("chat template range budget exhausted")
			}
			*budget--
			out = append(out, i)
			next := i + step
			if (step > 0) != (next > i) {
				break // overflow
			}
			i = next
		}
		return out, nil
	}
}

// amplifies rejects a multiplication or power operator inside a tag or
// expression, more than maxConcat concatenations, and the two block tags
// whose gonja implementations buffer their body before any output limit can
// apply (block-form `{% set x %}...{% endset %}` and `{% filter %}...{%
// endfilter %}`). In gonja `str * n` builds the whole string before any output
// limit applies, and `*` cannot be limited to numbers before evaluation.
func amplifies(src string, cfg *config.Config) error {
	concat := 0
	inTag := false
	first := false
	tagName := ""
	hasAssign := false
	blockSet := false
	// A lexer error ends the stream; the parser then reports it.
	for s := tokens.LexAll(src, cfg); !s.End(); s.Next() {
		tok := s.Current()
		switch tok.Type {
		case tokens.BlockBegin:
			inTag, first, tagName, hasAssign, blockSet = true, true, "", false, false
		case tokens.BlockEnd:
			if inTag && blockSet && !hasAssign {
				return errors.New("chat template block-form set is not supported: its body is buffered without the render limit")
			}
			inTag = false
		default:
			if inTag {
				if first {
					tagName = tok.Val
					first = false
					if tagName == "set" {
						blockSet = true
					}
					if tagName == "filter" {
						return errors.New("chat template filter blocks are not supported: their body is buffered without the render limit")
					}
				} else if tok.Type == tokens.Assign {
					hasAssign = true
				}
			}
		}
		switch tok.Type {
		case tokens.Multiply, tokens.Power:
			return errors.New("chat template uses * or **, which gonja would evaluate as unbounded string repetition")
		case tokens.Addition, tokens.Tilde:
			if concat++; concat > maxConcat {
				return fmt.Errorf("chat template has more than %d concatenations", maxConcat)
			}
		}
	}
	return nil
}

// sizedSet checks the variable a set tag assigned. Self-concatenation in a
// loop doubles a value per iteration; the check stops it after one step
// past MaxBytes instead of letting it grow geometrically.
type sizedSet struct {
	exec.ControlStructure
	name string
}

func (s sizedSet) Execute(r *exec.Renderer, tag *nodes.ControlStructureBlock) error {
	if err := s.ControlStructure.Execute(r, tag); err != nil {
		return err
	}
	if v, ok := r.Environment.Context.Get(s.name); ok {
		budget := MaxBytes
		if !fits(reflect.ValueOf(v), &budget, 0) {
			return errAmplify
		}
	}
	return nil
}

// boundSet wraps gonja's set parser. The target's root name (x in x, x.a or
// x[k]) is the first token of the tag arguments.
func boundSet(inner parser.ControlStructureParser) parser.ControlStructureParser {
	return func(p *parser.Parser, args *parser.Parser) (nodes.ControlStructure, error) {
		name := ""
		if t := args.Current(); t != nil && t.Type == tokens.Name {
			name = t.Val
		}
		cs, err := inner(p, args)
		if err != nil {
			return nil, err
		}
		exe, ok := cs.(exec.ControlStructure)
		if !ok || name == "" {
			return nil, errors.New("unsupported set target")
		}
		return sizedSet{exe, name}, nil
	}
}

// maxMacroDepth bounds nested macro calls. Chat templates use small helper
// macros (GLM-OCR renders message content through one); a template that
// recurses must fail with a render error instead of exhausting the Go stack.
const maxMacroDepth = 64

// boundedMacroParser wraps gonja's macro parser so every macro invocation is
// checked against a depth budget and its body writes through a bounded
// writer. Macros remain available to templates, unlike imports, includes and
// inheritance, which the sandbox still removes.
func boundedMacroParser(inner parser.ControlStructureParser) parser.ControlStructureParser {
	return func(p *parser.Parser, args *parser.Parser) (nodes.ControlStructure, error) {
		cs, err := inner(p, args)
		if err != nil {
			return nil, err
		}
		macro, ok := cs.(*controlStructures.MacroControlStructure)
		if !ok {
			return nil, errors.New("unsupported macro control structure")
		}
		return &boundedMacro{MacroControlStructure: macro}, nil
	}
}

// boundedMacro reimplements the macro tag's Execute with the sandbox guards.
// The wrapper is installed in the renderer context under the macro's name,
// which is what the builtin does; nested calls resolve to the same wrapper.
type boundedMacro struct {
	*controlStructures.MacroControlStructure
}

func (m *boundedMacro) Execute(r *exec.Renderer, tag *nodes.ControlStructureBlock) error {
	fn, err := boundedMacroFunc(m.MacroControlStructure.Macro, r)
	if err != nil {
		return fmt.Errorf("unable to parse macro %q: %w", m.Name, err)
	}
	r.Environment.Context.Set(m.Name, fn)
	return nil
}

// fits subtracts the bytes of strings reachable from v from budget. It
// counts every container element so deep or wide structures also stop.
func fits(v reflect.Value, budget *int, depth int) bool {
	if *budget < 0 || depth > 32 {
		return false
	}
	for v.Kind() == reflect.Interface || v.Kind() == reflect.Pointer {
		if v.IsNil() {
			return true
		}
		if val, ok := v.Interface().(*exec.Value); ok {
			v = val.Val
			continue
		}
		v = v.Elem()
	}
	switch v.Kind() {
	case reflect.String:
		*budget -= v.Len()
	case reflect.Slice, reflect.Array:
		*budget -= v.Len()
		for i := 0; i < v.Len() && *budget >= 0; i++ {
			if !fits(v.Index(i), budget, depth+1) {
				return false
			}
		}
	case reflect.Map:
		*budget -= v.Len()
		for it := v.MapRange(); it.Next() && *budget >= 0; {
			if !fits(it.Key(), budget, depth+1) || !fits(it.Value(), budget, depth+1) {
				return false
			}
		}
	}
	return *budget >= 0
}
