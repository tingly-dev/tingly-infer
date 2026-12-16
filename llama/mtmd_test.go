package llama

import (
	"errors"
	"testing"
)

// TestBuildPartBuffers pins the ordered assembly behind TokenizeParts without
// a native library: each text part keeps its own buffer and special-token
// policy, each media part carries its bitmap handle, and every ref points at
// its own raw descriptor.
func TestBuildPartBuffers(t *testing.T) {
	mtmd := &MTMD{}
	bitmap := &Bitmap{mtmd: mtmd, h: 7}
	b, err := buildPartBuffers([]InputPart{
		{Text: "system", Special: true},
		{Bitmap: bitmap},
		{Text: "user"},
	}, true, mtmd)
	if err != nil {
		t.Fatal(err)
	}
	if len(b.raw) != 3 || len(b.texts) != 2 || len(b.bufs) != 2 || len(b.refs) != 3 {
		t.Fatalf("shapes raw=%d texts=%d bufs=%d refs=%d", len(b.raw), len(b.texts), len(b.bufs), len(b.refs))
	}
	for i := range b.raw {
		if b.refs[i] != &b.raw[i] {
			t.Fatalf("ref %d does not point at its descriptor", i)
		}
	}
	if b.raw[0].text == nil || b.raw[0].text.text != &b.bufs[0][0] || b.raw[0].text.textLen != 6 || !b.raw[0].text.parseSpecial || !b.raw[0].text.addSpecial {
		t.Fatalf("first text part: %+v", b.raw[0].text)
	}
	if b.raw[1].text != nil || b.raw[1].bitmap != 7 {
		t.Fatalf("media part: %+v", b.raw[1])
	}
	if b.raw[2].text == nil || b.raw[2].text.text != &b.bufs[1][0] || b.raw[2].text.textLen != 4 || b.raw[2].text.parseSpecial || !b.raw[2].text.addSpecial {
		t.Fatalf("second text part: %+v", b.raw[2].text)
	}
	for i, buf := range b.bufs {
		if buf[len(buf)-1] != 0 {
			t.Fatalf("buffer %d is not NUL-terminated", i)
		}
	}
}

func TestBuildPartBuffersRejects(t *testing.T) {
	mtmd := &MTMD{}
	closed := &Bitmap{mtmd: mtmd}
	foreign := &Bitmap{mtmd: &MTMD{}, h: 1}
	cases := []struct {
		name  string
		parts []InputPart
		want  error
	}{
		{"empty", nil, ErrBadParam},
		{"both", []InputPart{{Text: "x", Bitmap: &Bitmap{mtmd: mtmd, h: 1}}}, ErrBadParam},
		{"neither", []InputPart{{}}, ErrBadParam},
		{"closed", []InputPart{{Bitmap: closed}}, ErrBadParam},
		{"foreign", []InputPart{{Bitmap: foreign}}, ErrBadParam},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := buildPartBuffers(tc.parts, false, mtmd); !errors.Is(err, tc.want) {
				t.Fatalf("err = %v, want %v", err, tc.want)
			}
		})
	}
}
