package vdevice

import (
	"embed"
	"fmt"
	"path"
	"slices"
	"strings"
)

//go:embed profiles/*.yaml
var profileFS embed.FS

// Profiles lists the built-in profile names in sorted order. Their figures
// are public-spec magnitudes, not measurements; see .design/vdevice.md §5.1.
func Profiles() []string {
	entries, _ := profileFS.ReadDir("profiles")
	var out []string
	for _, e := range entries {
		out = append(out, strings.TrimSuffix(e.Name(), ".yaml"))
	}
	slices.Sort(out)
	return out
}

// Profile returns a built-in profile, validated. The result is a fresh copy
// that the caller may modify.
func Profile(name string) (Scenario, error) {
	if !slices.Contains(Profiles(), name) {
		return Scenario{}, fmt.Errorf("vdevice: unknown profile %q (known: %s)", name, strings.Join(Profiles(), ", "))
	}
	data, err := profileFS.ReadFile(path.Join("profiles", name+".yaml"))
	if err != nil {
		return Scenario{}, err
	}
	s, err := load(data, false)
	if err != nil {
		return Scenario{}, fmt.Errorf("profile %s: %w", name, err)
	}
	return s, nil
}

// MustProfile is Profile for names known to exist; it panics otherwise.
func MustProfile(name string) Scenario {
	s, err := Profile(name)
	if err != nil {
		panic(err)
	}
	return s
}
