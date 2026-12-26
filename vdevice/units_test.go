package vdevice

import (
	"encoding/json"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
)

func TestParseBytes(t *testing.T) {
	for in, want := range map[string]Bytes{
		"0": 0, "1048576": MiB, "512MiB": 512 * MiB, "24GiB": 24 * GiB, "24 Gi": 24 * GiB,
		"1.5GiB": GiB + 512*MiB, "1GB": 1e9, "300 MB": 300e6, "2TiB": 2 * TiB, "7b": 7,
	} {
		got, err := ParseBytes(in)
		if err != nil || got != want {
			t.Errorf("ParseBytes(%q) = %d, %v; want %d", in, got, err, want)
		}
	}
	for _, in := range []string{"", "GiB", "12 parsecs", "-1GiB", "1.2.3MB", "99999999999999999999", "20000000TiB", "1e3GB"} {
		if _, err := ParseBytes(in); err == nil {
			t.Errorf("ParseBytes(%q) accepted", in)
		}
	}
	if s := (24 * GiB).String(); s != "24GiB" {
		t.Fatal(s)
	}
	if s := (300 * MiB).String(); s != "300MiB" {
		t.Fatal(s)
	}
}

func TestParseRateAndDuration(t *testing.T) {
	for in, want := range map[string]Rate{"1008GB/s": 1008e9, "25 GiB/s": 25 << 30, "1.25GB/s": 1.25e9, "5e9": 5e9, "100": 100} {
		got, err := ParseRate(in)
		if err != nil || got != want {
			t.Errorf("ParseRate(%q) = %v, %v; want %v", in, got, err, want)
		}
	}
	for _, in := range []string{"10GB", "fast", "-5", "NaN"} {
		if _, err := ParseRate(in); err == nil {
			t.Errorf("ParseRate(%q) accepted", in)
		}
	}
	var v struct {
		B Bytes
		R Rate
		D Duration
	}
	if err := json.Unmarshal([]byte(`{"B":"2GiB","R":"10GB/s","D":"1m30s"}`), &v); err != nil {
		t.Fatal(err)
	}
	if v.B != 2*GiB || v.R != 10e9 || time.Duration(v.D) != 90*time.Second {
		t.Fatalf("%+v", v)
	}
	if err := json.Unmarshal([]byte(`{"B":1024}`), &v); err != nil || v.B != KiB {
		t.Fatal(v.B, err)
	}
	out, _ := json.Marshal(v)
	if !strings.Contains(string(out), `"D":"1m30s"`) || !strings.Contains(string(out), `"R":"10GB/s"`) {
		t.Fatal(string(out))
	}
}

// TestImportBoundary keeps the public package usable by external hosts such
// as TB: only the standard library and the YAML module.
func TestImportBoundary(t *testing.T) {
	files, err := filepath.Glob("*.go")
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range files {
		if strings.HasSuffix(f, "_test.go") {
			continue
		}
		ast, err := parser.ParseFile(token.NewFileSet(), f, nil, parser.ImportsOnly)
		if err != nil {
			t.Fatal(err)
		}
		for _, imp := range ast.Imports {
			p, _ := strconv.Unquote(imp.Path.Value)
			first, _, _ := strings.Cut(p, "/")
			if strings.Contains(first, ".") && p != "go.yaml.in/yaml/v3" {
				t.Errorf("%s imports %s; vdevice may only use the standard library and go.yaml.in/yaml/v3", f, p)
			}
		}
	}
	if _, err := os.Stat("profiles"); err != nil {
		t.Fatal(err)
	}
}
