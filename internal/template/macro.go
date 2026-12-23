package template

import (
	"fmt"
	"sync/atomic"

	"github.com/nikolalohinski/gonja/v2/exec"
	"github.com/nikolalohinski/gonja/v2/nodes"
)

// macroDepthKey names the per-render macro call-depth counter. It is placed in
// the render context (not shared by the compiled program) so concurrent
// renders do not add their nesting together.
const macroDepthKey = "__tingly_macro_depth"

// execDepth is the per-render macro call-depth counter.
type execDepth struct{ n atomic.Int32 }

func (d *execDepth) enter() int32 { return d.n.Add(1) }
func (d *execDepth) leave()       { d.n.Add(-1) }

// boundedMacroFunc is gonja's exec.MacroNodeToFunc with two sandbox guards:
// the macro body writes through the same MaxBytes-bounded writer as the
// top-level render (gonja's version collects into an unbounded
// strings.Builder, so a loop inside a macro could allocate far past the
// render limit before the caller saw a byte), and calls share a per-render
// depth budget so recursion becomes an error instead of a stack overflow.
func boundedMacroFunc(node *nodes.Macro, r *exec.Renderer) (exec.Macro, error) {
	return func(params *exec.VarArgs) *exec.Value {
		// The counter is stored in the render context under macroDepthKey. A
		// template must not be able to shadow or overwrite it ({% set %}, a
		// macro parameter or loop variable with the same name): replacing it
		// with a non-counter value used to start a fresh counter on every call,
		// which removed the depth guard and let recursion overflow the Go
		// stack. A wrong-typed value is therefore a render error.
		depth := new(execDepth)
		if v, ok := r.Environment.Context.Get(macroDepthKey); ok {
			d, ok := v.(*execDepth)
			if !ok {
				return exec.AsValue(fmt.Errorf("macro '%s' shadowed the template depth counter", node.Name))
			}
			depth = d
		} else {
			r.Environment.Context.Set(macroDepthKey, depth)
		}
		if depth.enter() > maxMacroDepth {
			depth.leave()
			return exec.AsValue(fmt.Errorf("macro '%s' exceeded the %d-call template depth budget", node.Name, maxMacroDepth))
		}
		defer depth.leave()

		var out bounded
		sub := r.Inherit()
		sub.Output = &out

		macroArguments := make([]*exec.Pair, len(node.Kwargs))
		positionalCount := len(params.Args)
		boundPositional := positionalCount
		if boundPositional > len(node.Kwargs) {
			boundPositional = len(node.Kwargs)
		}
		for i := 0; i < boundPositional; i++ {
			key := r.Eval(node.Kwargs[i].Key)
			if key.IsError() {
				return exec.AsValue(fmt.Errorf("macro '%s' failed to evaluate positional argument named '%s': %s", node.Name, node.Kwargs[i].Key.String(), key))
			}
			macroArguments[i] = &exec.Pair{Value: params.Args[i], Key: key}
		}

		var varArgsList []any
		if positionalCount > len(node.Kwargs) {
			if node.VarArgsName == "" {
				return exec.AsValue(fmt.Errorf("macro '%s' received %d arguments but expected only %d", node.Name, positionalCount, len(node.Kwargs)))
			}
			for i := len(node.Kwargs); i < positionalCount; i++ {
				varArgsList = append(varArgsList, params.Args[i].Interface())
			}
		}

		extraKwargs := map[string]any{}
	kwargs:
		for keyword, argument := range params.KwArgs {
			for i, validArgument := range node.Kwargs {
				validKeyword := r.Eval(validArgument.Key)
				if validKeyword.IsError() {
					return exec.AsValue(fmt.Errorf("macro '%s' failed to evaluate argument named '%s': %s", node.Name, node.Kwargs[i].Key.String(), validKeyword))
				}
				if validKeyword.String() == keyword {
					if macroArguments[i] != nil {
						return exec.AsValue(fmt.Errorf("macro '%s' received '%s' argument twice", node.Name, keyword))
					}
					macroArguments[i] = &exec.Pair{Value: argument, Key: validKeyword}
					continue kwargs
				}
			}
			if node.KwArgsName != "" {
				extraKwargs[keyword] = argument.Interface()
			} else {
				return exec.AsValue(fmt.Errorf("macro '%s' takes no keyword argument '%s'", node.Name, keyword))
			}
		}

		for i, defaultArgument := range node.Kwargs {
			if macroArguments[i] == nil {
				key := r.Eval(defaultArgument.Key)
				if key.IsError() {
					return exec.AsValue(fmt.Errorf("macro '%s' failed to evaluate default argument key named '%s': %s", node.Name, defaultArgument.Key.String(), key))
				}
				value := r.Eval(defaultArgument.Value)
				if value.IsError() {
					return exec.AsValue(fmt.Errorf("macro '%s' failed to evaluate '%s': %s", node.Name, defaultArgument.Value.String(), value))
				}
				macroArguments[i] = &exec.Pair{Key: key, Value: value}
			}
		}

		for _, arg := range macroArguments {
			sub.Environment.Context.Set(arg.Key.String(), arg.Value)
		}
		if node.VarArgsName != "" {
			if varArgsList == nil {
				varArgsList = []any{}
			}
			sub.Environment.Context.Set(node.VarArgsName, varArgsList)
		}
		if node.KwArgsName != "" {
			sub.Environment.Context.Set(node.KwArgsName, extraKwargs)
		}
		if caller, ok := r.Environment.Context.Get("__gonja_caller__"); ok && caller != nil {
			sub.Environment.Context.Set("caller", caller)
			r.Environment.Context.Set("__gonja_caller__", nil)
		}

		if err := sub.ExecuteWrapper(node.Wrapper); err != nil {
			return exec.AsValue(fmt.Errorf("unable to execute macro '%s': %w", node.Name, err))
		}
		return exec.AsSafeValue(out.buf.String())
	}, nil
}
