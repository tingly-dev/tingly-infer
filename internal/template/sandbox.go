package template

import (
	"errors"
	"strings"

	"github.com/nikolalohinski/gonja/v2"
	"github.com/nikolalohinski/gonja/v2/builtins"
	"github.com/nikolalohinski/gonja/v2/config"
	"github.com/nikolalohinski/gonja/v2/exec"
	"github.com/nikolalohinski/gonja/v2/tokens"
)

// Chat templates come from GGUF metadata or local override files. They are
// semi-trusted: a hostile template must not be able to exhaust memory or CPU
// with a few bytes of source. gonja evaluates expressions eagerly, so output
// is only bounded by the writer after a value already exists. The sandbox
// therefore removes or bounds every builtin that grows a value by an amount
// the template chooses (repetition, padding, fill and generator functions).
// Concatenation (`~`, `+`) and list appends remain; they grow linearly with
// the template size, the messages and the bounded range budget.

// maxRange bounds the total items produced by range() in one render, so
// nested loops over range cannot run for an unbounded time.
const maxRange = 1 << 16

// Filters without a template-controlled amplification factor. Excluded:
// batch and slice (fill and partition counts), center, indent, wordwrap and
// format (padding widths), random, urlize, xmlattr, filesizeformat, pprint.
var safeFilters = []string{"abs", "attr", "capitalize", "count", "d", "default", "dictsort", "e", "escape",
	"first", "float", "forceescape", "groupby", "int", "items", "join", "last", "length", "list", "lower",
	"map", "max", "min", "reject", "rejectattr", "reverse", "round", "safe", "select", "selectattr", "sort",
	"string", "striptags", "sum", "title", "trim", "truncate", "unique", "upper", "urlencode", "wordcount"}

// String methods without padding or format widths. Excluded: center, ljust,
// rjust, zfill, expandtabs, format, format_map.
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

// replaceFits bounds the result of replace(old, new[, count]) before it is
// built: every occurrence of old (every rune boundary when old is empty)
// may grow by len(new)-len(old) bytes.
func replaceFits(s string, params *exec.VarArgs) bool {
	arg := func(i int, name string) (string, bool) {
		if v := params.KwArgs[name]; v != nil {
			return v.String(), true
		}
		if i < len(params.Args) {
			return params.Args[i].String(), true
		}
		return "", false
	}
	old, ok1 := arg(0, "old")
	repl, ok2 := arg(1, "new")
	if !ok1 || !ok2 || len(repl) <= len(old) {
		return true
	}
	n := len(s) + 1
	if old != "" {
		n = strings.Count(s, old)
	}
	return len(s)+n*(len(repl)-len(old)) <= MaxBytes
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

// amplifies reports a multiplication or power operator inside a tag or
// expression. In gonja `str * n` builds the whole string before any output
// limit applies. Chat templates do not need arithmetic beyond + - / % //.
func amplifies(src string, cfg *config.Config) bool {
	// A lexer error ends the stream; the parser then reports it.
	for s := tokens.LexAll(src, cfg); !s.End(); s.Next() {
		if t := s.Current().Type; t == tokens.Multiply || t == tokens.Power {
			return true
		}
	}
	return false
}
