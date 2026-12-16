package main

import (
	"fmt"
)

type layoutField struct {
	name   string
	ctype  ctype
	offset int
	size   int
}

type layout struct {
	name   string
	size   int
	align  int
	fields []layoutField
}

func (p *parser) sizeAlign(t ctype) (size, align int, err error) {
	t = p.resolve(t)
	if len(t.array) > 0 {
		elem := t
		elem.array = t.array[1:]
		es, ea, err := p.sizeAlign(elem)
		if err != nil {
			return 0, 0, err
		}
		n := t.array[0]
		if n < 0 {
			return 0, 0, fmt.Errorf("negative array size")
		}
		return es * n, ea, nil
	}
	if t.ptr > 0 || t.kind == funcptrKind {
		return 8, 8, nil
	}
	switch t.kind {
	case voidKind:
		return 0, 1, fmt.Errorf("void has no size")
	case builtinKind:
		switch t.name {
		case "bool", "char", "int8_t", "uint8_t":
			return 1, 1, nil
		case "int16_t", "uint16_t":
			return 2, 2, nil
		case "int32_t", "uint32_t", "int", "float":
			return 4, 4, nil
		case "int64_t", "uint64_t", "double", "size_t":
			return 8, 8, nil
		default:
			return 0, 0, fmt.Errorf("unsupported builtin %q", t.name)
		}
	case enumKind:
		return 4, 4, nil
	case structKind, unionKind:
		st, ok := p.structs[t.name]
		if !ok {
			return 0, 0, fmt.Errorf("unknown struct %q", t.name)
		}
		l, err := p.layoutStruct(st)
		if err != nil {
			return 0, 0, err
		}
		return l.size, l.align, nil
	default:
		return 0, 0, fmt.Errorf("unsupported type %q", t.String())
	}
}

func alignUp(n, a int) int {
	if a <= 1 {
		return n
	}
	return (n + a - 1) / a * a
}

func (p *parser) layoutStruct(st *structDecl) (*layout, error) {
	l := &layout{name: st.name, align: 1}
	off := 0
	for _, f := range st.fields {
		size, align, err := p.sizeAlign(f.ctype)
		if err != nil {
			return nil, fmt.Errorf("%s.%s: %w", st.name, f.name, err)
		}
		if align > l.align {
			l.align = align
		}
		off = alignUp(off, align)
		l.fields = append(l.fields, layoutField{name: f.name, ctype: f.ctype, offset: off, size: size})
		off += size
	}
	l.size = alignUp(off, l.align)
	return l, nil
}
