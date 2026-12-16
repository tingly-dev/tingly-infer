package main

import (
	"fmt"
	"strconv"
	"strings"
)

// token is one lexical element of a C header. line is kept for diagnostics.
type token struct {
	s    string
	line int
}

func isIdentStart(c byte) bool {
	return c == '_' || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
}

func isIdentChar(c byte) bool {
	return isIdentStart(c) || (c >= '0' && c <= '9')
}

func isIdent(s string) bool {
	if s == "" || !isIdentStart(s[0]) {
		return false
	}
	for i := 1; i < len(s); i++ {
		if !isIdentChar(s[i]) {
			return false
		}
	}
	return true
}

// preprocess removes comments and preprocessor lines and returns the object-like
// integer definitions. Function-like macros and multi-line macros are ignored.
func preprocess(src string) (string, map[string]string) {
	var b strings.Builder
	inBlock := false
	for i := 0; i < len(src); {
		switch {
		case inBlock:
			if strings.HasPrefix(src[i:], "*/") {
				inBlock = false
				i += 2
				b.WriteByte(' ')
				continue
			}
			if src[i] == '\n' {
				b.WriteByte('\n')
			}
			i++
		case strings.HasPrefix(src[i:], "/*"):
			inBlock = true
			i += 2
			b.WriteByte(' ')
		case strings.HasPrefix(src[i:], "//"):
			for i < len(src) && src[i] != '\n' {
				i++
			}
		default:
			b.WriteByte(src[i])
			i++
		}
	}

	defines := map[string]string{}
	var clean strings.Builder
	skipCont := false
	for _, line := range strings.Split(b.String(), "\n") {
		trimmed := strings.TrimSpace(line)
		if skipCont {
			skipCont = strings.HasSuffix(trimmed, `\`)
			clean.WriteByte('\n')
			continue
		}
		if strings.HasPrefix(trimmed, "#") {
			if strings.HasSuffix(trimmed, `\`) {
				skipCont = true
			} else if name, val, ok := parseDefine(trimmed); ok {
				defines[name] = val
			}
			clean.WriteByte('\n')
			continue
		}
		clean.WriteString(line)
		clean.WriteByte('\n')
	}
	return clean.String(), defines
}

func parseDefine(line string) (name, val string, ok bool) {
	rest := strings.TrimSpace(strings.TrimPrefix(line, "#"))
	rest = strings.TrimSpace(strings.TrimPrefix(rest, "define"))
	i := 0
	for i < len(rest) && isIdentChar(rest[i]) {
		i++
	}
	if i == 0 {
		return "", "", false
	}
	name = rest[:i]
	if i < len(rest) && rest[i] == '(' {
		return "", "", false // function-like macro
	}
	val = strings.TrimSpace(rest[i:])
	if val == "" {
		return "", "", false
	}
	return name, val, true
}

func tokenize(src string) []token {
	var out []token
	line := 1
	for i := 0; i < len(src); {
		c := src[i]
		switch {
		case c == '\n':
			line++
			i++
		case c == ' ' || c == '\t' || c == '\r' || c == '\f' || c == '\v':
			i++
		case c == '"' || c == '\'':
			quote := c
			j := i + 1
			for j < len(src) {
				if src[j] == '\\' {
					j += 2
					continue
				}
				if src[j] == quote {
					j++
					break
				}
				j++
			}
			out = append(out, token{src[i:j], line})
			i = j
		case isIdentStart(c):
			j := i + 1
			for j < len(src) && isIdentChar(src[j]) {
				j++
			}
			out = append(out, token{src[i:j], line})
			i = j
		case c >= '0' && c <= '9':
			j := i + 1
			for j < len(src) && (isIdentChar(src[j]) || src[j] == '.') {
				j++
			}
			out = append(out, token{src[i:j], line})
			i = j
		case c == '<' && i+1 < len(src) && src[i+1] == '<':
			out = append(out, token{"<<", line})
			i += 2
		case c == '>' && i+1 < len(src) && src[i+1] == '>':
			out = append(out, token{">>", line})
			i += 2
		default:
			out = append(out, token{string(c), line})
			i++
		}
	}
	return out
}

type ckind int

const (
	builtinKind ckind = iota
	voidKind
	structKind
	unionKind
	enumKind
	aliasKind
	funcptrKind
)

type ctype struct {
	kind      ckind
	name      string
	ptr       int
	array     []int
	isConst   bool
	fromAlias string // set when the type came through a pointer alias such as llama_memory_t
}

func (t ctype) String() string {
	s := t.name
	switch t.kind {
	case voidKind:
		s = "void"
	case structKind:
		s = "struct " + t.name
	case unionKind:
		s = "union " + t.name
	case enumKind:
		s = "enum " + t.name
	case funcptrKind:
		s = "fnptr " + t.name
	}
	if t.isConst {
		s = "const " + s
	}
	s += strings.Repeat("*", t.ptr)
	for _, n := range t.array {
		s += fmt.Sprintf("[%d]", n)
	}
	return s
}

var builtinC = map[string]string{
	"bool":     "bool",
	"char":     "byte",
	"int8_t":   "int8",
	"uint8_t":  "uint8",
	"int16_t":  "int16",
	"uint16_t": "uint16",
	"int32_t":  "int32",
	"uint32_t": "uint32",
	"int64_t":  "int64",
	"uint64_t": "uint64",
	"size_t":   "uintptr",
	"float":    "float32",
	"double":   "float64",
	"int":      "int32",
}

type fieldDecl struct {
	name  string
	ctype ctype
}

type structDecl struct {
	name   string
	fields []fieldDecl
}

type enumValue struct {
	name string
	val  int64
}

type enumDecl struct {
	name   string
	values []enumValue
}

type funcDecl struct {
	name   string
	ret    ctype
	params []ctype
}

type parser struct {
	types          map[string]ctype
	structs        map[string]*structDecl
	structOrder    []string
	enums          map[string]*enumDecl
	enumOrder      []string
	funcs          map[string]*funcDecl
	funcSource     map[string]string
	defines        map[string]int64
	boundStructs   map[string]bool
	invalidStructs map[string]error
	invalidEnums   map[string]error

	errs []string

	// source names the header being parsed, so the manifest can check that a
	// symbol bound against libmtmd was declared by an mtmd header.
	source string
}

func newParser() *parser {
	return &parser{
		types:          map[string]ctype{},
		structs:        map[string]*structDecl{},
		enums:          map[string]*enumDecl{},
		funcs:          map[string]*funcDecl{},
		funcSource:     map[string]string{},
		defines:        map[string]int64{},
		invalidStructs: map[string]error{},
		invalidEnums:   map[string]error{},
	}
}

// addDefines evaluates the object-like integer macros of one header. It must
// run for every header before any enum is evaluated, because enums in llama.h
// reference constants defined in ggml.h.
func (p *parser) addDefines(src string) {
	_, exprs := preprocess(src)
	for pass := 0; pass < 4; pass++ {
		changed := false
		for name, expr := range exprs {
			if _, done := p.defines[name]; done {
				continue
			}
			if v, err := evalExpr(tokenize(expr), p.defines); err == nil {
				p.defines[name] = v
				changed = true
			}
		}
		if !changed {
			break
		}
	}
}

func (p *parser) parseSource(src, name string) error {
	clean, _ := preprocess(src)
	p.source = name
	p.parseTokens(tokenize(clean))
	return nil
}

func (p *parser) parseTokens(toks []token) {
	skip := make([]bool, len(toks))
	i := 0
	for i < len(toks) {
		switch toks[i].s {
		case "typedef":
			end := findSemicolon(toks, i+1)
			if end < 0 {
				i++
				continue
			}
			for k := i; k <= end; k++ {
				skip[k] = true
			}
			if err := p.parseTypedef(toks[i+1 : end]); err != nil {
				p.errs = append(p.errs, fmt.Sprintf("line %d: %v", toks[i].line, err))
			}
			i = end + 1
		case "struct", "union", "enum":
			if i+1 >= len(toks) || !isIdent(toks[i+1].s) {
				i++
				continue
			}
			if i+2 < len(toks) && toks[i+2].s == "{" {
				end := matchBrace(toks, i+2)
				if end < 0 {
					i++
					continue
				}
				e := end
				if e+1 < len(toks) && toks[e+1].s == ";" {
					e++
				}
				for k := i; k <= e; k++ {
					skip[k] = true
				}
				if err := p.parseTag(toks[i].s, toks[i+1].s, toks[i+3:end]); err != nil {
					p.recordTagError(toks[i].s, toks[i+1].s, err)
				}
				i = e + 1
				continue
			}
			if i+2 < len(toks) && toks[i+2].s == ";" {
				for k := i; k <= i+2; k++ {
					skip[k] = true
				}
				i += 3
				continue
			}
			i++
		default:
			if toks[i].s == "DEPRECATED" && i+1 < len(toks) && toks[i+1].s == "(" {
				skip[i] = true
				skip[i+1] = true
			}
			i++
		}
	}

	for i := 0; i < len(toks); i++ {
		if skip[i] || toks[i].s != "(" || i == 0 || !isIdent(toks[i-1].s) || skip[i-1] {
			continue
		}
		name := toks[i-1].s
		if name == "DEPRECATED" || name == "__attribute__" {
			continue
		}
		if i >= 3 && toks[i-2].s == "*" && toks[i-3].s == "(" {
			continue // function-pointer declarator inside a typedef or field
		}
		end := matchParen(toks, i)
		if end < 0 {
			continue
		}
		if end+1 < len(toks) {
			switch toks[end+1].s {
			case ";", ",", ")":
			default:
				continue
			}
		}
		start := i - 1
		for start > 0 {
			if skip[start-1] {
				start--
				continue
			}
			switch toks[start-1].s {
			case ";", "}", "{":
				goto collected
			}
			start--
		}
	collected:
		var retToks []token
		for k := start; k < i-1; k++ {
			if !skip[k] {
				retToks = append(retToks, toks[k])
			}
		}
		retToks = stripDecorations(retToks)
		if len(retToks) == 0 {
			continue
		}
		ret, consumed, err := p.typePrefix(retToks)
		if err != nil {
			continue
		}
		_, rptr, rarrays, err := p.parseDeclarator(retToks[consumed:])
		if err != nil {
			continue
		}
		ret.ptr += rptr
		ret.array = append(ret.array, rarrays...)
		params, err := p.parseParams(toks[i+1 : end])
		if err != nil {
			p.errs = append(p.errs, fmt.Sprintf("line %d: %s: %v", toks[i].line, name, err))
			continue
		}
		p.funcs[name] = &funcDecl{name: name, ret: ret, params: params}
		if p.source != "" {
			p.funcSource[name] = p.source
		}
		for k := i; k <= end; k++ {
			skip[k] = true
		}
		i = end
	}
}

func (p *parser) recordTagError(kw, name string, err error) {
	switch kw {
	case "enum":
		p.invalidEnums[name] = err
	default:
		p.invalidStructs[name] = err
	}
}

func stripDecorations(toks []token) []token {
	var out []token
	for i := 0; i < len(toks); i++ {
		s := toks[i].s
		switch s {
		case "LLAMA_API", "MTMD_API", "GGML_API", "GGML_DEPRECATED", "DEPRECATED", "static", "inline", "extern":
			continue
		case "__attribute__", "GGML_ATTRIBUTE_FORMAT", "LLAMA_ATTRIBUTE_FORMAT":
			if i+1 < len(toks) && toks[i+1].s == "(" {
				if end := matchParen(toks, i+1); end > 0 {
					i = end
					continue
				}
			}
			continue
		}
		out = append(out, toks[i])
	}
	return out
}

func findSemicolon(toks []token, from int) int {
	depth := 0
	for i := from; i < len(toks); i++ {
		switch toks[i].s {
		case "{", "(", "[":
			depth++
		case "}", ")", "]":
			if depth > 0 {
				depth--
			}
		case ";":
			if depth == 0 {
				return i
			}
		}
	}
	return -1
}

func matchBrace(toks []token, open int) int {
	return matchPair(toks, open, "{", "}")
}

func matchParen(toks []token, open int) int {
	return matchPair(toks, open, "(", ")")
}

func matchPair(toks []token, open int, l, r string) int {
	depth := 0
	for i := open; i < len(toks); i++ {
		switch toks[i].s {
		case l:
			depth++
		case r:
			depth--
			if depth == 0 {
				return i
			}
		}
	}
	return -1
}

func splitTop(toks []token, sep string) [][]token {
	var out [][]token
	depth := 0
	start := 0
	for i, t := range toks {
		switch t.s {
		case "(", "{", "[":
			depth++
		case ")", "}", "]":
			depth--
		case sep:
			if depth == 0 {
				out = append(out, toks[start:i])
				start = i + 1
			}
		}
	}
	out = append(out, toks[start:])
	return out
}

func (p *parser) typePrefix(toks []token) (ctype, int, error) {
	i := 0
	var t ctype
	for i < len(toks) {
		switch toks[i].s {
		case "const", "volatile", "restrict", "__restrict", "GGML_RESTRICT":
			if toks[i].s == "const" {
				t.isConst = true
			}
			i++
			continue
		}
		break
	}
	if i >= len(toks) {
		return t, i, fmt.Errorf("missing type")
	}
	switch toks[i].s {
	case "struct":
		if i+1 >= len(toks) || !isIdent(toks[i+1].s) {
			return t, i, fmt.Errorf("bad struct type")
		}
		t.kind = structKind
		t.name = toks[i+1].s
		i += 2
	case "union":
		if i+1 >= len(toks) || !isIdent(toks[i+1].s) {
			return t, i, fmt.Errorf("bad union type")
		}
		t.kind = unionKind
		t.name = toks[i+1].s
		i += 2
	case "enum":
		if i+1 >= len(toks) || !isIdent(toks[i+1].s) {
			return t, i, fmt.Errorf("bad enum type")
		}
		t.kind = enumKind
		t.name = toks[i+1].s
		i += 2
	case "void":
		t.kind = voidKind
		i++
	case "unsigned":
		// `unsigned char` is the only plain unsigned spelling in the selected
		// surface (mtmd byte buffers); it has the same ABI as a C char.
		if i+1 >= len(toks) || toks[i+1].s != "char" {
			return t, i, fmt.Errorf("unsupported unsigned type %q", toks[min(i+1, len(toks)-1)].s)
		}
		t.kind = builtinKind
		t.name = "char"
		i += 2
	default:
		s := toks[i].s
		if !isIdent(s) {
			return t, i, fmt.Errorf("unexpected %q in type", s)
		}
		if _, ok := builtinC[s]; ok {
			t.kind = builtinKind
		} else {
			t.kind = aliasKind
		}
		t.name = s
		i++
	}
	return t, i, nil
}

func (p *parser) parseDeclarator(toks []token) (name string, ptr int, arrays []int, err error) {
	for i := 0; i < len(toks); {
		switch toks[i].s {
		case "*":
			ptr++
			i++
		case "const", "volatile", "restrict", "__restrict", "GGML_RESTRICT":
			i++
		case "[":
			if i+1 < len(toks) && toks[i+1].s == "]" {
				arrays = append(arrays, 0)
				i += 2
				continue
			}
			if i+2 >= len(toks) || toks[i+2].s != "]" {
				return "", 0, nil, fmt.Errorf("unsupported array declarator")
			}
			n, e := strconv.Atoi(toks[i+1].s)
			if e != nil {
				return "", 0, nil, fmt.Errorf("unsupported array size %q", toks[i+1].s)
			}
			arrays = append(arrays, n)
			i += 3
		default:
			if !isIdent(toks[i].s) {
				return "", 0, nil, fmt.Errorf("unexpected %q in declarator", toks[i].s)
			}
			if name != "" {
				return "", 0, nil, fmt.Errorf("multiple declarator names")
			}
			name = toks[i].s
			i++
		}
	}
	return name, ptr, arrays, nil
}

func (p *parser) parseParams(toks []token) ([]ctype, error) {
	var out []ctype
	for _, part := range splitTop(toks, ",") {
		if len(part) == 0 {
			continue
		}
		if len(part) == 1 && part[0].s == "void" {
			continue
		}
		t, i, err := p.typePrefix(part)
		if err != nil {
			return nil, err
		}
		_, ptr, arrays, err := p.parseDeclarator(part[i:])
		if err != nil {
			return nil, err
		}
		t.ptr += ptr
		t.array = append(t.array, arrays...)
		out = append(out, t)
	}
	return out, nil
}

func (p *parser) parseTypedef(body []token) error {
	if len(body) == 0 {
		return nil
	}
	if name, ret, params, ok := parseFuncPtrTypedef(body); ok {
		for i := range params {
			params[i] = p.resolve(params[i])
		}
		_ = ret
		p.types[name] = ctype{kind: funcptrKind, name: name}
		return nil
	}
	switch body[0].s {
	case "struct", "union", "enum":
		kw := body[0].s
		if len(body) >= 2 && isIdent(body[1].s) {
			if len(body) >= 3 && body[2].s == "{" {
				end := matchBrace(body, 2)
				if end < 0 {
					return fmt.Errorf("unbalanced %s body", kw)
				}
				alias := ""
				if end+1 < len(body) && isIdent(body[end+1].s) {
					alias = body[end+1].s
				}
				if err := p.parseTag(kw, body[1].s, body[3:end]); err != nil {
					return err
				}
				if alias != "" {
					t := ctype{name: body[1].s}
					switch kw {
					case "struct":
						t.kind = structKind
					case "union":
						t.kind = unionKind
					case "enum":
						t.kind = enumKind
					}
					p.types[alias] = t
				}
				return nil
			}
			if len(body) == 3 && isIdent(body[2].s) {
				t := ctype{name: body[1].s}
				switch kw {
				case "struct":
					t.kind = structKind
				case "union":
					t.kind = unionKind
				case "enum":
					t.kind = enumKind
				}
				p.types[body[2].s] = t
				return nil
			}
		}
		if len(body) >= 3 && body[1].s == "{" {
			end := matchBrace(body, 1)
			if end < 0 || end+1 >= len(body) {
				return fmt.Errorf("unsupported anonymous %s", kw)
			}
			alias := body[end+1].s
			if err := p.parseTag(kw, alias, body[2:end]); err != nil {
				return err
			}
			t := ctype{name: alias}
			switch kw {
			case "struct":
				t.kind = structKind
			case "union":
				t.kind = unionKind
			case "enum":
				t.kind = enumKind
			}
			p.types[alias] = t
			return nil
		}
	}
	if !isIdent(body[len(body)-1].s) {
		return nil // arrays and other typedefs we do not use
	}
	alias := body[len(body)-1].s
	t, i, err := p.typePrefix(body[:len(body)-1])
	if err != nil {
		return nil
	}
	_, ptr, arrays, err := p.parseDeclarator(body[i : len(body)-1])
	if err != nil {
		return nil
	}
	t.ptr += ptr
	t.array = append(t.array, arrays...)
	p.types[alias] = t
	return nil
}

// parseFuncPtrTypedef recognizes typedef RET (*NAME)(PARAMS).
func parseFuncPtrTypedef(body []token) (name string, ret ctype, params []ctype, ok bool) {
	for i := 0; i+3 < len(body); i++ {
		if body[i].s == "(" && body[i+1].s == "*" && isIdent(body[i+2].s) && body[i+3].s == ")" {
			if i+4 >= len(body) || body[i+4].s != "(" {
				return "", ctype{}, nil, false
			}
			end := matchParen(body, i+4)
			if end < 0 {
				return "", ctype{}, nil, false
			}
			r, _, err := newParser().typePrefix(body[:i])
			if err != nil {
				return "", ctype{}, nil, false
			}
			return body[i+2].s, r, nil, true
		}
	}
	return "", ctype{}, nil, false
}

func (p *parser) parseTag(kw, name string, body []token) error {
	switch kw {
	case "struct", "union":
		fields, err := p.parseFields(body)
		if err != nil {
			return fmt.Errorf("%s %s: %w", kw, name, err)
		}
		if _, dup := p.structs[name]; !dup {
			p.structOrder = append(p.structOrder, name)
		}
		p.structs[name] = &structDecl{name: name, fields: fields}
	case "enum":
		values, err := p.parseEnumBody(body)
		if err != nil {
			return fmt.Errorf("enum %s: %w", name, err)
		}
		if _, dup := p.enums[name]; !dup {
			p.enumOrder = append(p.enumOrder, name)
		}
		p.enums[name] = &enumDecl{name: name, values: values}
	}
	return nil
}

func (p *parser) parseFields(body []token) ([]fieldDecl, error) {
	var out []fieldDecl
	for _, stmt := range splitTop(body, ";") {
		if len(stmt) == 0 {
			continue
		}
		for _, part := range splitTop(stmt, ",") {
			if len(part) == 0 {
				continue
			}
			t, i, err := p.typePrefix(part)
			if err != nil {
				return nil, err
			}
			name, ptr, arrays, err := p.parseDeclarator(part[i:])
			if err != nil {
				return nil, err
			}
			if name == "" {
				return nil, fmt.Errorf("unsupported anonymous field")
			}
			t.ptr += ptr
			t.array = append(t.array, arrays...)
			for _, f := range out {
				if f.name == name {
					return nil, fmt.Errorf("duplicate field %q", name)
				}
			}
			out = append(out, fieldDecl{name: name, ctype: t})
		}
	}
	return out, nil
}

func (p *parser) parseEnumBody(body []token) ([]enumValue, error) {
	var out []enumValue
	next := int64(0)
	for _, part := range splitTop(body, ",") {
		if len(part) == 0 {
			continue
		}
		if !isIdent(part[0].s) {
			return nil, fmt.Errorf("bad enumerator %q", part[0].s)
		}
		v := next
		if len(part) > 1 {
			if part[1].s != "=" {
				return nil, fmt.Errorf("bad enumerator %q", part[0].s)
			}
			var err error
			v, err = evalExpr(part[2:], p.defines)
			if err != nil {
				return nil, fmt.Errorf("%s: %w", part[0].s, err)
			}
		}
		out = append(out, enumValue{name: part[0].s, val: v})
		p.defines[part[0].s] = v
		next = v + 1
	}
	return out, nil
}

func (p *parser) resolve(t ctype) ctype {
	seen := map[string]bool{}
	for t.kind == aliasKind {
		if seen[t.name] {
			break
		}
		seen[t.name] = true
		target, ok := p.types[t.name]
		if !ok {
			break
		}
		alias := t.name
		target.ptr += t.ptr
		if t.isConst {
			target.isConst = true
		}
		if len(t.array) > 0 {
			target.array = append(target.array, t.array...)
		}
		target.fromAlias = alias
		t = target
	}
	return t
}

func (p *parser) canonical(t ctype) string {
	t = p.resolve(t)
	var s string
	switch t.kind {
	case voidKind:
		s = "void"
	case structKind:
		s = "struct " + t.name
	case unionKind:
		s = "union " + t.name
	case enumKind:
		s = "enum " + t.name
	case funcptrKind:
		s = "fnptr"
	default:
		s = t.name
	}
	if t.isConst {
		s = "const " + s
	}
	s += strings.Repeat("*", t.ptr)
	for _, n := range t.array {
		s += fmt.Sprintf("[%d]", n)
	}
	return s
}

// evalExpr evaluates the integer constant expressions used by the pinned headers.
func evalExpr(toks []token, vars map[string]int64) (int64, error) {
	e := &exprEval{toks: toks, vars: vars}
	v, err := e.parseOr()
	if err != nil {
		return 0, err
	}
	if e.pos != len(e.toks) {
		return 0, fmt.Errorf("trailing tokens in expression")
	}
	return v, nil
}

type exprEval struct {
	toks []token
	vars map[string]int64
	pos  int
}

func (e *exprEval) peek() string {
	if e.pos >= len(e.toks) {
		return ""
	}
	return e.toks[e.pos].s
}

func (e *exprEval) take() string {
	s := e.peek()
	if e.pos < len(e.toks) {
		e.pos++
	}
	return s
}

func (e *exprEval) parseOr() (int64, error) {
	v, err := e.parseAnd()
	if err != nil {
		return 0, err
	}
	for e.peek() == "|" {
		e.take()
		r, err := e.parseAnd()
		if err != nil {
			return 0, err
		}
		v |= r
	}
	return v, nil
}

func (e *exprEval) parseAnd() (int64, error) {
	v, err := e.parseShift()
	if err != nil {
		return 0, err
	}
	for e.peek() == "&" {
		e.take()
		r, err := e.parseShift()
		if err != nil {
			return 0, err
		}
		v &= r
	}
	return v, nil
}

func (e *exprEval) parseShift() (int64, error) {
	v, err := e.parseAdd()
	if err != nil {
		return 0, err
	}
	for {
		switch e.peek() {
		case "<<":
			e.take()
			r, err := e.parseAdd()
			if err != nil {
				return 0, err
			}
			v <<= uint(r)
		case ">>":
			e.take()
			r, err := e.parseAdd()
			if err != nil {
				return 0, err
			}
			v >>= uint(r)
		default:
			return v, nil
		}
	}
}

func (e *exprEval) parseAdd() (int64, error) {
	v, err := e.parseMul()
	if err != nil {
		return 0, err
	}
	for {
		switch e.peek() {
		case "+":
			e.take()
			r, err := e.parseMul()
			if err != nil {
				return 0, err
			}
			v += r
		case "-":
			e.take()
			r, err := e.parseMul()
			if err != nil {
				return 0, err
			}
			v -= r
		default:
			return v, nil
		}
	}
}

func (e *exprEval) parseMul() (int64, error) {
	v, err := e.parseUnary()
	if err != nil {
		return 0, err
	}
	for {
		switch e.peek() {
		case "*":
			e.take()
			r, err := e.parseUnary()
			if err != nil {
				return 0, err
			}
			v *= r
		case "/":
			e.take()
			r, err := e.parseUnary()
			if err != nil || r == 0 {
				return 0, fmt.Errorf("bad division")
			}
			v /= r
		case "%":
			e.take()
			r, err := e.parseUnary()
			if err != nil || r == 0 {
				return 0, fmt.Errorf("bad modulo")
			}
			v %= r
		default:
			return v, nil
		}
	}
}

func (e *exprEval) parseUnary() (int64, error) {
	switch e.peek() {
	case "-":
		e.take()
		v, err := e.parseUnary()
		return -v, err
	case "+":
		e.take()
		return e.parseUnary()
	case "~":
		e.take()
		v, err := e.parseUnary()
		return ^v, err
	}
	return e.parsePrimary()
}

func (e *exprEval) parsePrimary() (int64, error) {
	s := e.take()
	switch {
	case s == "(":
		v, err := e.parseOr()
		if err != nil {
			return 0, err
		}
		if e.take() != ")" {
			return 0, fmt.Errorf("missing )")
		}
		return v, nil
	case s == "":
		return 0, fmt.Errorf("unexpected end of expression")
	case s[0] >= '0' && s[0] <= '9':
		text := strings.TrimRight(s, "uUlL")
		v, err := strconv.ParseInt(text, 0, 64)
		if err != nil {
			u, uerr := strconv.ParseUint(text, 0, 64)
			if uerr != nil {
				return 0, fmt.Errorf("bad number %q", s)
			}
			return int64(u), nil
		}
		return v, nil
	default:
		if v, ok := e.vars[s]; ok {
			return v, nil
		}
		return 0, fmt.Errorf("unknown constant %q", s)
	}
}
