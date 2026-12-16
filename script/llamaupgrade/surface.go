package main

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"go.yaml.in/yaml/v3"
)

// surfaceDoc is the public contract of the self-owned binding (llama/surface.yaml):
// every symbol we bind, the by-value struct layouts we mirror, and the pinned
// header digests. The upgrade check treats it as a second consumer alongside
// yzma, so a candidate is only compatible if both can load it.
type surfaceDoc struct {
	Version        string `yaml:"version"`
	LibraryVersion string `yaml:"library_version"`
	Headers        []struct {
		Path   string `yaml:"path"`
		SHA256 string `yaml:"sha256"`
	} `yaml:"headers"`
	Symbols []struct {
		Name      string `yaml:"name"`
		Signature string `yaml:"signature"`
		Hash      string `yaml:"hash"`
	} `yaml:"symbols"`
	Structs []struct {
		Name   string `yaml:"name"`
		Size   int    `yaml:"size"`
		Align  int    `yaml:"align"`
		Fields []struct {
			Name   string `yaml:"name"`
			Offset int    `yaml:"offset"`
			Size   int    `yaml:"size"`
		} `yaml:"fields"`
	} `yaml:"structs"`
}

func loadSurface(path string) (*surfaceDoc, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var s surfaceDoc
	if err := yaml.Unmarshal(data, &s); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if s.Version == "" || len(s.Symbols) == 0 {
		return nil, fmt.Errorf("%s: missing version or symbols", path)
	}
	return &s, nil
}

// applySurface folds the binding's symbols into the required set. Today they
// are a subset of yzma's eager Load contract, but the binding must keep
// working when yzma is dropped, so it gets its own required entries.
func applySurface(m *symManifest, s *surfaceDoc) {
	for _, sym := range s.Symbols {
		lib := surfaceLibrary(m, sym.Name)
		set := m.Libraries[lib]
		if !containsString(set.Required, sym.Name) && !containsString(set.Optional, sym.Name) {
			set.Required = append(set.Required, sym.Name)
			sort.Strings(set.Required)
			m.Libraries[lib] = set
		}
	}
}

func surfaceLibrary(m *symManifest, name string) string {
	for lib, set := range m.Libraries {
		if containsString(set.Required, name) || containsString(set.Optional, name) {
			return lib
		}
	}
	switch {
	case strings.HasPrefix(name, "llama_"):
		return "llama"
	case strings.HasPrefix(name, "mtmd_"):
		return "mtmd"
	case strings.HasPrefix(name, "ggml_backend_dev_"),
		strings.HasPrefix(name, "ggml_backend_reg_"),
		name == "ggml_backend_load_all",
		name == "ggml_backend_load_all_from_path":
		return "ggml"
	default:
		return "ggml-base"
	}
}

func containsString(list []string, want string) bool {
	for _, s := range list {
		if s == want {
			return true
		}
	}
	return false
}

// surfaceFields returns the probe field list augmented with every struct the
// binding mirrors by value, including mtmd_input_text and mtmd_input_part.
func surfaceFields(s *surfaceDoc) map[string][]string {
	out := make(map[string][]string, len(layoutFields)+len(s.Structs))
	for name, fields := range layoutFields {
		out[name] = append([]string(nil), fields...)
	}
	for _, st := range s.Structs {
		fields := out[st.Name]
		for _, f := range st.Fields {
			if !containsString(fields, f.Name) {
				fields = append(fields, f.Name)
			}
		}
		out[st.Name] = fields
	}
	return out
}

// surfaceHeaderProblems compares the pinned headers fetched for the check
// with the digests the binding committed. A mismatch means the binding and the
// runtime pin disagree before the candidate is even considered.
func surfaceHeaderProblems(s *surfaceDoc, pin map[string][]byte) []string {
	var problems []string
	for _, h := range s.Headers {
		name := filepath.Base(h.Path)
		data, ok := pin[name]
		if !ok || len(data) == 0 {
			problems = append(problems, fmt.Sprintf("surface header %s was not fetched", name))
			continue
		}
		sum := sha256.Sum256(data)
		if got := hex.EncodeToString(sum[:]); got != strings.ToLower(h.SHA256) {
			problems = append(problems, fmt.Sprintf("surface %s digest %s does not match pinned header %s", name, short(h.SHA256), short(got)))
		}
	}
	return problems
}

// surfaceLayoutProblems checks the binding's recorded offsets against the
// pinned headers compiled by the probe. A stale surface is a binding bug, not
// a candidate bug, so the report names it explicitly.
func surfaceLayoutProblems(s *surfaceDoc, pinProbe map[string]string) []string {
	var problems []string
	for _, st := range s.Structs {
		key := "sizeof:" + st.Name
		if got, ok := pinProbe[key]; !ok {
			problems = append(problems, fmt.Sprintf("surface struct %s was not compiled by the probe", st.Name))
		} else if got != strconv.Itoa(st.Size) {
			problems = append(problems, fmt.Sprintf("surface sizeof(%s)=%d, pinned headers=%s", st.Name, st.Size, got))
		}
		for _, f := range st.Fields {
			key := "offset:" + st.Name + "." + f.Name
			if got, ok := pinProbe[key]; !ok {
				problems = append(problems, fmt.Sprintf("surface field %s.%s was not compiled by the probe", st.Name, f.Name))
			} else if got != strconv.Itoa(f.Offset) {
				problems = append(problems, fmt.Sprintf("surface offsetof(%s,%s)=%d, pinned headers=%s", st.Name, f.Name, f.Offset, got))
			}
		}
	}
	return problems
}
