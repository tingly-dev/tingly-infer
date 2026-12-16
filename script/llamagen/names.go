package main

import (
	"fmt"
	"strings"
	"unicode"
)

func upperCamel(s string) string {
	var b strings.Builder
	for _, word := range strings.Split(s, "_") {
		if word == "" {
			continue
		}
		word = strings.ToLower(word)
		r := []rune(word)
		r[0] = unicode.ToUpper(r[0])
		b.WriteString(string(r))
	}
	return b.String()
}

func lowerCamel(s string) string {
	u := upperCamel(s)
	if u == "" {
		return u
	}
	r := []rune(u)
	r[0] = unicode.ToLower(r[0])
	return string(r)
}

func stripPrefix(name, prefix string) (string, bool) {
	if strings.HasPrefix(name, prefix) {
		return name[len(prefix):], true
	}
	return name, false
}

// goStructName is the unexported name of a generated C struct mirror. The
// mtmd prefix is kept so structs like mtmd_context_params do not collide with
// the llama_* mirrors of the same short name.
func goStructName(name string) string {
	if rest, ok := stripPrefix(name, "llama_"); ok {
		return lowerCamel(rest)
	}
	if rest, ok := stripPrefix(name, "mtmd_"); ok {
		return "mtmd" + upperCamel(rest)
	}
	return lowerCamel(name)
}

// goEnumName is the exported name of a generated C enum type.
func goEnumName(name string) string {
	if rest, ok := stripPrefix(name, "llama_"); ok {
		return upperCamel(rest)
	}
	if rest, ok := stripPrefix(name, "ggml_"); ok {
		return "Ggml" + upperCamel(rest)
	}
	if rest, ok := stripPrefix(name, "mtmd_"); ok {
		return "Mtmd" + upperCamel(rest)
	}
	return upperCamel(name)
}

// goConstName converts an upper-case C constant to a Go identifier while
// keeping the ggml/mtmd namespace visible.
func goConstName(name string) string {
	if rest, ok := stripPrefix(name, "LLAMA_"); ok {
		return upperCamel(rest)
	}
	if rest, ok := stripPrefix(name, "GGML_"); ok {
		return "Ggml" + upperCamel(rest)
	}
	if rest, ok := stripPrefix(name, "MTMD_"); ok {
		return "Mtmd" + upperCamel(rest)
	}
	return upperCamel(name)
}

func handleNameForStruct(name string) string {
	if rest, ok := stripPrefix(name, "llama_"); ok {
		return lowerCamel(rest) + "Handle"
	}
	if rest, ok := stripPrefix(name, "ggml_"); ok {
		return lowerCamel(rest) + "Handle"
	}
	if rest, ok := stripPrefix(name, "mtmd_"); ok {
		return "mtmd" + upperCamel(rest) + "Handle"
	}
	return lowerCamel(name) + "Handle"
}

func handleNameForAlias(name string) string {
	name = strings.TrimSuffix(name, "_t")
	if rest, ok := stripPrefix(name, "llama_"); ok {
		return lowerCamel(rest) + "Handle"
	}
	if rest, ok := stripPrefix(name, "ggml_"); ok {
		return lowerCamel(rest) + "Handle"
	}
	if rest, ok := stripPrefix(name, "mtmd_"); ok {
		return "mtmd" + upperCamel(rest) + "Handle"
	}
	return lowerCamel(name) + "Handle"
}

func symbolFieldName(name string) string { return lowerCamel(name) }

func fieldGoName(name string) string {
	n := lowerCamel(name)
	switch n {
	case "type", "func", "map", "range", "select", "go", "defer", "chan", "interface", "package", "return", "var", "const", "struct", "break", "case", "continue", "default", "else", "fallthrough", "for", "goto", "if", "import", "switch", "string", "int", "uint", "byte", "bool", "nil", "true", "false":
		return n + "_"
	}
	return n
}

func (p *parser) handleFor(t ctype) string {
	if t.fromAlias != "" {
		return handleNameForAlias(t.fromAlias)
	}
	return handleNameForStruct(t.name)
}

// goType maps a C type to the Go type used in generated declarations.
// field selects struct-mirror rules (no Go string fields, no implicit string).
func (p *parser) goType(t ctype, field bool) (string, error) {
	t = p.resolve(t)
	if len(t.array) > 0 {
		elem := t
		elem.array = t.array[1:]
		inner, err := p.goType(elem, field)
		if err != nil {
			return "", err
		}
		return fmt.Sprintf("[%d]%s", t.array[0], inner), nil
	}
	if t.ptr > 1 {
		inner := t
		inner.ptr--
		g, err := p.goType(inner, true)
		if err != nil {
			return "", err
		}
		return "*" + g, nil
	}
	if t.ptr == 1 {
		switch t.kind {
		case voidKind:
			return "unsafe.Pointer", nil
		case builtinKind:
			if t.name == "char" {
				if t.isConst && !field {
					return "string", nil
				}
				return "*byte", nil
			}
			return "*" + builtinC[t.name], nil
		case structKind, unionKind:
			if p.boundStructs[t.name] {
				return "*" + goStructName(t.name), nil
			}
			return p.handleFor(t), nil
		case enumKind:
			return "*" + goEnumName(t.name), nil
		case funcptrKind:
			return "uintptr", nil
		}
	}
	switch t.kind {
	case builtinKind:
		return builtinC[t.name], nil
	case structKind, unionKind:
		if !p.boundStructs[t.name] {
			return "", fmt.Errorf("by-value struct %q is not in the manifest", t.name)
		}
		return goStructName(t.name), nil
	case enumKind:
		return goEnumName(t.name), nil
	case funcptrKind:
		return "uintptr", nil
	case voidKind:
		return "", fmt.Errorf("void is not a value type")
	}
	return "", fmt.Errorf("unsupported type %q", t.String())
}

// collectEnums records every enum reachable from a symbol or bound struct.
func (p *parser) collectEnums(t ctype, seen map[string]bool) {
	t = p.resolve(t)
	if t.kind == enumKind && !seen[t.name] {
		seen[t.name] = true
	}
	if t.kind == structKind || t.kind == unionKind {
		if t.ptr == 0 && p.boundStructs[t.name] {
			if st, ok := p.structs[t.name]; ok {
				for _, f := range st.fields {
					p.collectEnums(f.ctype, seen)
				}
			}
		}
	}
}
