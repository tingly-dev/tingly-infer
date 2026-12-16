package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strings"
)

type symSet struct {
	Required []string `json:"required"`
	Optional []string `json:"optional"`
}

type symManifest struct {
	Pin       string            `json:"pin"`
	Yzma      string            `json:"yzma"`
	Libraries map[string]symSet `json:"libraries"`
}

var (
	prepCall  = regexp.MustCompile(`lib\.Prep\("([A-Za-z_][A-Za-z0-9_]*)"`)
	sliceOf   = regexp.MustCompile(`(?s)\[\]string\{(.*?)\}`)
	quoted    = regexp.MustCompile(`"([^"]+)"`)
	identName = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]*$`)
)

// generateManifest derives the symbols yzma eagerly prepares from its source.
// A symbol is required when a failed Prep returns loadError; everything else
// (optional APIs and staging names) is recorded separately. Mangled C++ names
// are skipped because they are platform-specific and already optional.
func generateManifest(yzmaDir, pin, yzmaVersion string) (*symManifest, error) {
	m := &symManifest{Pin: pin, Yzma: yzmaVersion, Libraries: map[string]symSet{}}
	groups := []struct {
		lib  string
		glob string
		skip string
	}{
		{"llama", filepath.Join(yzmaDir, "pkg", "llama", "*.go"), "ggml.go"},
		{"ggml", filepath.Join(yzmaDir, "pkg", "llama", "ggml.go"), ""},
		{"ggml-base", filepath.Join(yzmaDir, "pkg", "llama", "ggml_base.go"), ""},
		{"mtmd", filepath.Join(yzmaDir, "pkg", "mtmd", "*.go"), ""},
	}
	for _, g := range groups {
		var files []string
		if g.skip == "" {
			files, _ = filepath.Glob(g.glob)
		} else {
			// pkg/llama: all files except the ggml loaders go to the llama library.
			all, _ := filepath.Glob(g.glob)
			for _, f := range all {
				base := filepath.Base(f)
				if base == "ggml.go" || base == "ggml_base.go" {
					continue
				}
				files = append(files, f)
			}
		}
		set := symSet{}
		required := map[string]bool{}
		optional := map[string]bool{}
		for _, file := range files {
			if strings.HasSuffix(file, "_test.go") {
				continue
			}
			data, err := os.ReadFile(file)
			if err != nil {
				return nil, err
			}
			collectPreps(data, required, optional)
		}
		set.Required = sortedKeys(required)
		set.Optional = sortedKeys(optional)
		m.Libraries[g.lib] = set
	}
	for lib, set := range m.Libraries {
		// A symbol seen in both lists is required: one loader may tolerate a
		// missing optional staging API while another needs the C function.
		var req []string
		for _, s := range set.Required {
			req = append(req, s)
		}
		opt := []string{}
		for _, s := range set.Optional {
			if !slices.Contains(req, s) {
				opt = append(opt, s)
			}
		}
		if req == nil {
			req = []string{}
		}
		set.Required, set.Optional = req, opt
		m.Libraries[lib] = set
	}
	return m, nil
}

func collectPreps(data []byte, required, optional map[string]bool) {
	text := string(data)
	for _, loc := range prepCall.FindAllStringSubmatchIndex(text, -1) {
		name := text[loc[2]:loc[3]]
		// Look at this Prep call only, up to the next one. Prep blocks often
		// span several lines and contain a blank line before `return
		// loadError`, so a blank-line boundary would misclassify required
		// symbols as optional.
		end := min(len(text), loc[1]+1200)
		if next := prepCall.FindStringIndex(text[loc[1]:]); next != nil {
			end = loc[1] + next[0]
		}
		block := text[loc[1]:end]
		if strings.Contains(block, "return loadError") {
			required[name] = true
		} else {
			optional[name] = true
		}
	}
	// prepStaging and `for _, name := range []string{...}` lists are optional.
	for _, loc := range sliceOf.FindAllStringSubmatchIndex(text, -1) {
		body := text[loc[2]:loc[3]]
		after := text[loc[1]:]
		if i := len(after); i > 400 {
			after = after[:400]
		}
		before := text[max(0, loc[0]-80):loc[0]]
		if !strings.Contains(after, "lib.Prep(name") && !strings.Contains(before, "prepStaging(") {
			continue
		}
		for _, q := range quoted.FindAllStringSubmatch(body, -1) {
			name := q[1]
			if strings.HasPrefix(name, "_Z") || strings.HasPrefix(name, "?") {
				continue
			}
			if identName.MatchString(name) {
				optional[name] = true
			}
		}
	}
}

func sortedKeys(m map[string]bool) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func loadManifest(path string) (*symManifest, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var m symManifest
	if err := json.Unmarshal(data, &m); err != nil {
		return nil, err
	}
	return &m, nil
}

// symbolDiff is the per-library result of comparing a candidate library with
// the yzma manifest.
type symbolDiff struct {
	Library   string   `json:"library"`
	Present   int      `json:"required_present"`
	Removed   []string `json:"removed,omitempty"`
	Added     []string `json:"added_sample,omitempty"`
	AddedAll  int      `json:"added"`
	Optional  []string `json:"optional_missing,omitempty"` // optional symbols that disappeared (a notice, not a blocker)
	LoadError string   `json:"error,omitempty"`            // library file could not be inspected
}

func diffSymbols(m *symManifest, dir, target string) []symbolDiff {
	libs := make([]string, 0, len(m.Libraries))
	for lib := range m.Libraries {
		libs = append(libs, lib)
	}
	sort.Strings(libs)
	var out []symbolDiff
	for _, lib := range libs {
		d := symbolDiff{Library: lib}
		exports, err := extractExports(dir, target, lib)
		if err != nil {
			d.LoadError = err.Error()
			out = append(out, d)
			continue
		}
		set := m.Libraries[lib]
		for _, sym := range set.Required {
			if _, ok := exports[sym]; ok {
				d.Present++
			} else {
				d.Removed = append(d.Removed, sym)
			}
		}
		for _, sym := range set.Optional {
			if _, ok := exports[sym]; !ok {
				d.Optional = append(d.Optional, sym)
			}
		}
		req := map[string]bool{}
		opt := map[string]bool{}
		for _, sym := range set.Required {
			req[sym] = true
		}
		for _, sym := range set.Optional {
			opt[sym] = true
		}
		for sym := range exports {
			if req[sym] || opt[sym] {
				continue
			}
			if symPrefix(lib, sym) {
				d.AddedAll++
				if len(d.Added) < 25 {
					d.Added = append(d.Added, sym)
				}
			}
		}
		sort.Strings(d.Added)
		out = append(out, d)
	}
	return out
}

// filterOptionalRegressions keeps only optional symbols that the pinned
// library actually exported. yzma deliberately tolerates optional APIs it does
// not build; flagging those on every run would make a clean pinned check noisy.
func filterOptionalRegressions(diffs []symbolDiff, pinDir, target string) bool {
	if _, err := os.Stat(pinDir); err != nil {
		for i := range diffs {
			if diffs[i].LoadError == "" {
				diffs[i].Optional = nil
			}
		}
		return false
	}
	for i := range diffs {
		if diffs[i].LoadError != "" || len(diffs[i].Optional) == 0 {
			continue
		}
		exports, err := extractExports(pinDir, target, diffs[i].Library)
		if err != nil {
			diffs[i].Optional = nil
			continue
		}
		var lost []string
		for _, sym := range diffs[i].Optional {
			if _, ok := exports[sym]; ok {
				lost = append(lost, sym)
			}
		}
		diffs[i].Optional = lost
	}
	return true
}

func symPrefix(lib, sym string) bool {
	switch lib {
	case "llama":
		return strings.HasPrefix(sym, "llama_")
	case "mtmd":
		return strings.HasPrefix(sym, "mtmd_")
	default:
		return strings.HasPrefix(sym, "ggml_")
	}
}

func libraryFile(target, lib string) (string, error) {
	parts := strings.Split(target, "-")
	if len(parts) < 3 {
		return "", fmt.Errorf("invalid target %q", target)
	}
	switch parts[0] {
	case "linux":
		return "lib" + lib + ".so", nil
	case "darwin":
		return "lib" + lib + ".dylib", nil
	case "windows":
		return lib + ".dll", nil
	}
	return "", fmt.Errorf("unsupported OS in target %q", target)
}

func extractExports(dir, target, lib string) (map[string]struct{}, error) {
	file, err := libraryFile(target, lib)
	if err != nil {
		return nil, err
	}
	path := filepath.Join(dir, file)
	if _, err := os.Stat(path); err != nil {
		return nil, fmt.Errorf("%s: %w", file, err)
	}
	os := strings.Split(target, "-")[0]
	if os == "windows" {
		if _, err := exec.LookPath("dumpbin"); err != nil {
			return nil, fmt.Errorf("dumpbin not found; run the check on Windows or install Visual Studio tools")
		}
		cmd := exec.Command("dumpbin", "/nologo", "/exports", path)
		out, err := cmd.Output()
		if err != nil {
			return nil, fmt.Errorf("dumpbin: %w", err)
		}
		return parseExports(string(out), os), nil
	}
	// GNU nm cannot read Mach-O and binutils is often installed alongside
	// llvm-nm, so retry the other tool before declaring the library
	// uninspected.
	var failures []string
	for _, tool := range []string{"nm", "llvm-nm"} {
		nm, err := exec.LookPath(tool)
		if err != nil {
			continue
		}
		args := []string{"--defined-only", "--format=posix"}
		if os == "linux" {
			args = append([]string{"-D"}, args...)
		}
		cmd := exec.Command(nm, append(args, path)...)
		var stdout, stderr bytes.Buffer
		cmd.Stdout, cmd.Stderr = &stdout, &stderr
		if err := cmd.Run(); err != nil {
			failures = append(failures, fmt.Sprintf("%s: %s", tool, strings.TrimSpace(stderr.String())))
			continue
		}
		exports := parseExports(stdout.String(), os)
		if len(exports) == 0 {
			failures = append(failures, tool+": no exported symbols")
			continue
		}
		return exports, nil
	}
	if len(failures) == 0 {
		return nil, fmt.Errorf("nm/llvm-nm not found")
	}
	return nil, fmt.Errorf("%s", strings.Join(failures, "; "))
}

// parseExports reads `nm --format=posix` output (`name type value size`) or
// `dumpbin /exports` output. Names are the first field on POSIX, and the first
// non-numeric field in dumpbin's export table.
func parseExports(out, os string) map[string]struct{} {
	exports := map[string]struct{}{}
	for _, line := range strings.Split(out, "\n") {
		fields := strings.Fields(line)
		if len(fields) == 0 {
			continue
		}
		if os == "windows" {
			// 1    0 00000000 llama_model_load_from_file
			if len(fields) >= 4 && isDigits(fields[0]) && isHex(fields[2]) {
				exports[fields[3]] = struct{}{}
			}
			continue
		}
		if len(fields) < 2 || isDigits(fields[0]) || fields[0] == "U" {
			continue
		}
		name := fields[0]
		// Mach-O prefixes C symbols with an underscore; dlsym and the
		// manifest use the plain C name.
		if os == "darwin" {
			name = strings.TrimPrefix(name, "_")
		}
		exports[name] = struct{}{}
	}
	return exports
}

func isDigits(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if r < '0' || r > '9' {
			return false
		}
	}
	return true
}

func isHex(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if !(r >= '0' && r <= '9' || r >= 'a' && r <= 'f' || r >= 'A' && r <= 'F') {
			return false
		}
	}
	return true
}
