package contracts

import "testing"

func TestToolResultContent(t *testing.T) {
	cases := []struct {
		content string
		isError bool
		want    string
	}{
		{"18C, sunny", false, "18C, sunny"},
		{"", false, ""},
		{"city not found", true, "Error: city not found"},
		{"", true, "Error"},
	}
	for _, testCase := range cases {
		if got := ToolResultContent(testCase.content, testCase.isError); got != testCase.want {
			t.Errorf("ToolResultContent(%q, %v) = %q, want %q", testCase.content, testCase.isError, got, testCase.want)
		}
	}
}
