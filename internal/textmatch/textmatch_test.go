package textmatch

import "testing"

func TestNormalize(t *testing.T) {
	for in, want := range map[string]string{
		"  The Answer is **2**. ": "the answer is 2",
		"答案是２。":                   "答案是2",
		"“我不喜欢吃苹果。”":              "我不喜欢吃苹果",
		"1 + 1 = 2":               "1 + 1 = 2",
		"HELLO!\n\nWorld":         "hello world",
		"":                        "",
	} {
		if got := Normalize(in); got != want {
			t.Errorf("Normalize(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestEchoes(t *testing.T) {
	for _, tc := range []struct {
		text   string
		values []string
		want   bool
	}{
		{"2", []string{"2"}, true},
		{"The answer is 2.", []string{"2"}, true},
		{"1+1=2", []string{"2"}, true},
		{"答案是2。", []string{"2"}, true},
		{"答案是２", []string{"2"}, true},
		{"**Moo!**", []string{"moo"}, true},
		{"Mooo", []string{"moo"}, false},
		{"12", []string{"2"}, false},
		{"2.5", []string{"2"}, false},
		{"2.5", []string{"2.5"}, true},
		{"It is 2.", []string{"2"}, true},
		{"1,000", []string{"1"}, false},
		{"1+1=2", []string{"1"}, false},
		{"2+2", []string{"2"}, false},
		{"2 + 1 = 3", []string{"2"}, false},
		{"1 × 2", []string{"2"}, false},
		{"2-1", []string{"2"}, false},
		{"1 + 1 = 2", []string{"2"}, true},
		{"2, then 3", []string{"2"}, true},
		{"1", []string{"2"}, false},
		{"北京市", []string{"北京"}, true},
		{"The capital is Beijing.", []string{"北京", "Beijing"}, true},
		{"beijing", []string{"北京"}, false},
		{"paris", []string{""}, false},
		{"the cat sat", []string{"cat sat"}, true},
		{"concatenate", []string{"cat"}, false},
		{"cat cat", []string{"cat"}, true},
		{"scat cat", []string{"cat"}, true},
	} {
		if got := Echoes(tc.text, tc.values...); got != tc.want {
			t.Errorf("Echoes(%q, %q) = %v, want %v", tc.text, tc.values, got, tc.want)
		}
	}
}

func TestEquals(t *testing.T) {
	if !Equals(" Paris. ", "paris") || !Equals("**HELLO**", "hello") || Equals("It is Paris", "paris") || Equals("x", "") {
		t.Fatal("Equals")
	}
}
