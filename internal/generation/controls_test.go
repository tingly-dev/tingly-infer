package generation

import (
	"errors"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
)

func TestStopFilterSplits(t *testing.T) {
	text := "价格 is 100元 then more"
	for _, stops := range [][]string{{"元"}, {"100元", "is 1000"}, {"x"}} {
		for split := 0; split <= len(text); split++ {
			var out strings.Builder
			f := &stopFilter{stops: stops, out: func(s string) error { out.WriteString(s); return nil }}
			err := f.push(text[:split])
			if err == nil {
				err = f.push(text[split:])
			}
			if err != nil && !errors.Is(err, contracts.ErrHalt) {
				t.Fatal(err)
			}
			if err := f.flush(); err != nil {
				t.Fatal(err)
			}
			want := text
			for _, s := range stops {
				if i := strings.Index(text, s); i >= 0 && i < len(want) {
					want = text[:i]
				}
			}
			if out.String() != want || f.hit != (want != text) {
				t.Fatalf("%v split %d: %q", stops, split, out.String())
			}
		}
	}
}

func TestVisibleLogprobs(t *testing.T) {
	entry := func(bs ...byte) contracts.TokenLogprob {
		e := contracts.TokenLogprob{}
		for _, b := range bs {
			e.Bytes = append(e.Bytes, int(b))
		}
		return e
	}
	yuan := []byte("元")
	all := []contracts.TokenLogprob{entry('a'), entry(yuan[0]), entry(yuan[1], yuan[2]), entry('b'), entry(0xff), entry('c')}
	for visible, want := range map[int]int{0: 0, 1: 1, 4: 3, 5: 4, 8: 5, 9: 6} {
		if got := len(visibleLogprobs(all, visible)); got != want {
			t.Errorf("visible %d: %d entries, want %d", visible, got, want)
		}
	}
}
