package evalreport

import (
	"bytes"
	"strings"
	"testing"
)

// TestRenderSanitizesControlCharacters keeps ANSI/OSC escapes from untrusted
// report fields out of terminal and Markdown output, and neutralizes CSV
// formula cells.
func TestRenderSanitizesControlCharacters(t *testing.T) {
	in := []byte("model: \x1b]52;c;ZWNobw==\x07pwn\n")
	out := sanitizeControl(in)
	if bytes.ContainsAny(out, "\x1b\x07") || !strings.Contains(string(out), "pwn\n") {
		t.Fatalf("sanitizeControl = %q", out)
	}
	var buf bytes.Buffer
	if err := writeCSVTable(&buf, []string{"model", "score"}, [][]string{
		{"=CMD()", "1.5"},
		{"-1.2", "-"},
	}); err != nil {
		t.Fatal(err)
	}
	got := buf.String()
	if !strings.Contains(got, "'=CMD()") || !strings.Contains(got, "-1.2,") || strings.Contains(got, "'-1.2") {
		t.Fatalf("csv = %q", got)
	}
}
