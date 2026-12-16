package main

import (
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/tingly-dev/tingly-infer/internal/gbnf"
)

func testToolbox(t *testing.T) *toolbox {
	t.Helper()
	tb := newToolbox(filepath.Join(t.TempDir(), "notes"))
	tb.now = func() time.Time { return time.Date(2026, 12, 16, 8, 30, 0, 0, time.UTC) }
	return tb
}

func TestEvaluate(t *testing.T) {
	ok := map[string]string{
		"23*17":          "391",
		"2+3*4":          "14",
		"(2+3)*4":        "20",
		"-3^2":           "-9",
		"2^3^2":          "512",
		"10%4":           "2",
		"1/8":            "0.125",
		"0.1+0.2":        "0.3",
		" 7 - -2 ":       "9",
		"((1+2)*(3+4))":  "21",
		"1\n+1":          "2",
		"999999*999999":  "999998000001",
		"3/100000000000": "3e-11",
	}
	for expr, want := range ok {
		got, err := evaluate(expr)
		if err != nil || got != want {
			t.Errorf("evaluate(%q) = %q, %v; want %q", expr, got, err, want)
		}
	}
	bad := []string{"", "rm -rf /", "1/0", "2^1000", "1+", "(1+2", "1e9", "٣+1"}
	for _, expr := range bad {
		if got, err := evaluate(expr); err == nil {
			t.Errorf("evaluate(%q) = %q, want an error", expr, got)
		}
	}
}

// TestDefinitionsCompile keeps the demo inside the schema subset llama.cpp can
// constrain, so forced calls (and auto calls on the llama backend) stay valid.
func TestDefinitionsCompile(t *testing.T) {
	tb := testToolbox(t)
	var specs []gbnf.Tool
	for _, def := range tb.Definitions() {
		specs = append(specs, gbnf.Tool{Name: def.Function.Name, Parameters: def.Function.Parameters})
	}
	if _, err := gbnf.ToolCalls("<tool_call>\n", "\n</tool_call>", "arguments", false, true, specs); err != nil {
		t.Fatal(err)
	}
	if len(specs) != 4 {
		t.Fatalf("tools = %d, want 4", len(specs))
	}
	for _, def := range tb.Definitions() {
		if !json.Valid(def.Function.Parameters) {
			t.Errorf("%s parameters are not valid JSON", def.Function.Name)
		}
	}
}

func TestClock(t *testing.T) {
	tb := testToolbox(t)
	got, err := tb.Run("clock", `{"timezone":"Asia/Shanghai"}`)
	if err != nil {
		t.Fatal(err)
	}
	// 08:30 UTC is 16:30 in Beijing.
	if !strings.Contains(got, "2026-12-16 16:30:00 +0800 CST") {
		t.Fatalf("clock = %q", got)
	}
	if _, err := tb.Run("clock", `{"timezone":"Nowhere/Invalid"}`); err == nil {
		t.Fatal("invalid time zone accepted")
	}
	if _, err := tb.Run("clock", `{}`); err == nil {
		t.Fatal("missing time zone accepted")
	}
}

func TestWeatherIsLabelledMockAndStable(t *testing.T) {
	tb := testToolbox(t)
	first, err := tb.Run("weather", `{"city":"Beijing"}`)
	if err != nil {
		t.Fatal(err)
	}
	second, _ := tb.Run("weather", `{"city":"Beijing"}`)
	if first != second {
		t.Fatalf("weather is not stable: %q vs %q", first, second)
	}
	if !strings.Contains(first, "[mock]") || !strings.Contains(first, "not a real weather forecast") {
		t.Fatalf("weather result does not identify itself as mock: %q", first)
	}
	if _, err := tb.Run("weather", `{"city":""}`); err == nil {
		t.Fatal("empty city accepted")
	}
	long := strings.Repeat("北", 80)
	out, err := tb.Run("weather", `{"city":"`+long+`"}`)
	if err != nil {
		t.Fatal(err)
	}
	if !utf8.ValidString(out) {
		t.Fatalf("long city produced invalid UTF-8: %q", out)
	}
	if !strings.Contains(out, strings.Repeat("北", 64)) || strings.Contains(out, strings.Repeat("北", 65)) {
		t.Fatalf("long city was not cut to 64 runes: %q", out)
	}
}

func TestNoteRoundTrip(t *testing.T) {
	tb := testToolbox(t)
	if _, err := tb.Run("note", `{"action":"read","name":"todo"}`); err == nil {
		t.Fatal("read of a missing note succeeded")
	}
	out, err := tb.Run("note", `{"action":"write","name":"todo","text":"buy milk"}`)
	if err != nil || !strings.Contains(out, "saved") {
		t.Fatalf("write = %q, %v", out, err)
	}
	if out, err := tb.Run("note", `{"action":"read","name":"todo"}`); err != nil || out != "buy milk" {
		t.Fatalf("read = %q, %v", out, err)
	}
	for _, name := range []string{"../escape", "UPPER", "a/b", ""} {
		if _, err := tb.Run("note", `{"action":"write","name":"`+name+`","text":"x"}`); err == nil {
			t.Errorf("note name %q accepted", name)
		}
	}
	if _, err := tb.Run("note", `{"action":"write","name":"todo","text":"  "}`); err == nil {
		t.Fatal("empty text accepted")
	}
}

func TestRunRejectsBadCalls(t *testing.T) {
	tb := testToolbox(t)
	if _, err := tb.Run("calculator", `{"expression":`); err == nil {
		t.Fatal("malformed JSON accepted")
	}
	if _, err := tb.Run("nope", `{}`); err == nil {
		t.Fatal("unknown tool accepted")
	}
	if _, err := tb.Run("calculator", `{"expression":"1+1","extra":true}`); err != nil {
		t.Fatalf("extra argument rejected: %v", err)
	}
}
