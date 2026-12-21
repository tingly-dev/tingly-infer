package llama

import (
	"errors"
	"testing"
)

func TestMtmdGenAudioTypeString(t *testing.T) {
	cases := map[MtmdGenAudioType]string{
		MtmdGenAudioTypeNone:          "none",
		MtmdGenAudioTypeQwen3tts:      "qwen3-tts",
		MtmdGenAudioTypeKokoro:        "kokoro",
		MtmdGenAudioTypeMinimaxMusic3: "minimax-music3",
		MtmdGenAudioTypeReverb:        "reverb",
	}
	for typ, want := range cases {
		if got := typ.String(); got != want {
			t.Fatalf("%d.String() = %q, want %q", int32(typ), got, want)
		}
	}
	if got := MtmdGenAudioType(99).String(); got != "unknown(99)" {
		t.Fatalf("unknown type = %q, want unknown(99)", got)
	}
}

func TestAudioGenZeroValueIsClosed(t *testing.T) {
	var g AudioGen
	if _, err := g.StepPrompt(1); !errors.Is(err, ErrClosed) {
		t.Fatalf("StepPrompt on zero AudioGen: %v, want ErrClosed", err)
	}
	if err := g.SetInput(AudioGenInput{Prompt: "hello"}); !errors.Is(err, ErrClosed) {
		t.Fatalf("SetInput on zero AudioGen: %v, want ErrClosed", err)
	}
	if g.MaxFrames() != 0 {
		t.Fatalf("MaxFrames on zero AudioGen is not zero")
	}
	if _, _, _, err := g.Output(); !errors.Is(err, ErrClosed) {
		t.Fatalf("Output on zero AudioGen: %v, want ErrClosed", err)
	}
}
