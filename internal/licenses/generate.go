// Package licenses renders THIRD_PARTY_LICENSES.txt, the list of upstream
// licence links for the third-party Go modules compiled into tingly-infer.
//
// The project does not bundle the complete texts. Every module that the
// release binary links must have an entry in the notice data
// (internal/notices/components.json) with an upstream licence URL, so a
// published archive always tells a reader where to read the real terms. A
// linked module without such a link is an error rather than a silent omission.
package licenses

import (
	"bytes"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"

	"github.com/tingly-dev/tingly-infer/internal/notices"
)

const (
	// FileName is the generated file at the repository root and in every
	// release archive.
	FileName = "THIRD_PARTY_LICENSES.txt"

	// BinaryPackage is the command whose dependency graph defines the modules
	// that end up in the released binary.
	BinaryPackage = "./cmd/tingly-infer"

	entryRule = "================================================================================"
)

// Target is one GOOS/GOARCH pair. LinkedModules unions the module graph over
// the targets so platform-specific dependencies are still described.
type Target struct{ OS, Arch string }

func (t Target) String() string { return t.OS + "/" + t.Arch }

// DefaultTargets is the release matrix from script/release. Keeping the same
// defaults here means `go run ./script/licenses -check` and a release agree.
var DefaultTargets = []Target{
	{"linux", "amd64"},
	{"linux", "arm64"},
	{"darwin", "arm64"},
	{"windows", "amd64"},
}

// Replacement is set when go.mod replaces a module (a fork or a local dir).
type Replacement struct {
	Path    string
	Version string
	Dir     string
}

// Module is one module linked into the binary. Dir is only used to keep the
// build graph checkable; it never appears in the generated text.
type Module struct {
	Path        string
	Version     string
	Dir         string
	Replacement *Replacement
}

func (m Module) displayVersion() string {
	if v := strings.TrimSpace(m.Version); v != "" {
		return v
	}
	return "(devel)"
}

// sourceURL points at the module's documentation and source. pkg.go.dev works
// for any import path, including modules whose repository URL is not derivable
// from the path. A replaced module links to the replacement, because that is
// the code that was linked.
func (m Module) sourceURL() string {
	path, version := m.Path, m.Version
	if m.Replacement != nil && m.Replacement.Path != "" {
		path, version = m.Replacement.Path, m.Replacement.Version
	}
	if v := strings.TrimSpace(version); v != "" {
		return "https://pkg.go.dev/" + path + "@" + v
	}
	return "https://pkg.go.dev/" + path
}

// Link is the notice data for one component: its licence name and the URLs
// where the licence text and the upstream project live.
type Link struct {
	Name       string
	License    string
	LicenseURL string
	Upstream   string
}

// Generate builds the link file for root over targets.
func Generate(root string, targets []Target) ([]byte, error) {
	mods, err := LinkedModules(root, targets)
	if err != nil {
		return nil, err
	}
	links, err := noticeLinks()
	if err != nil {
		return nil, err
	}
	return Render(mods, links)
}

// Write regenerates FileName under root and reports how many modules it
// covers. The file is deterministic: module order is sorted and line endings
// are normalised, so two runs over the same module graph produce equal bytes.
func Write(root string, targets []Target) (int, error) {
	data, mods, err := generate(root, targets)
	if err != nil {
		return 0, err
	}
	path := filepath.Join(root, FileName)
	if err := os.WriteFile(path, data, 0o644); err != nil {
		return 0, err
	}
	return len(mods), nil
}

// Check fails when the committed file is not what the current module graph
// generates, so a dependency upgrade cannot leave a stale link list in the
// archives.
func Check(root string, targets []Target) error {
	want, _, err := generate(root, targets)
	if err != nil {
		return err
	}
	got, err := os.ReadFile(filepath.Join(root, FileName))
	if err != nil {
		return fmt.Errorf("%s: %w (run `go run ./script/licenses -write`)", FileName, err)
	}
	if !bytes.Equal(want, got) {
		return fmt.Errorf("%s is stale; run `go run ./script/licenses -write`", FileName)
	}
	return nil
}

func generate(root string, targets []Target) ([]byte, []Module, error) {
	mods, err := LinkedModules(root, targets)
	if err != nil {
		return nil, nil, err
	}
	links, err := noticeLinks()
	if err != nil {
		return nil, nil, err
	}
	data, err := Render(mods, links)
	if err != nil {
		return nil, nil, err
	}
	return data, mods, nil
}

// noticeLinks returns the Go-module components from the notice data. The
// notice is the single source of truth for licence names and upstream links,
// so the link file and THIRD_PARTY_NOTICES.md cannot disagree.
func noticeLinks() ([]Link, error) {
	doc, err := notices.Load()
	if err != nil {
		return nil, err
	}
	var links []Link
	for _, g := range doc.Groups {
		if g.ID != "go" {
			continue
		}
		for _, c := range g.Components {
			links = append(links, Link{
				Name:       c.Name,
				License:    c.License,
				LicenseURL: c.LicenseURL,
				Upstream:   c.Upstream,
			})
		}
	}
	if len(links) == 0 {
		return nil, fmt.Errorf("notices: no Go module components")
	}
	return links, nil
}

// LinkedModules returns every third-party module linked into BinaryPackage
// for the union of targets, sorted by module path. The main module is excluded:
// this project's own licence ships as LICENSE.txt, and a packager that trims
// that file should not lose the whole release over a first-party text.
func LinkedModules(root string, targets []Target) ([]Module, error) {
	if len(targets) == 0 {
		targets = DefaultTargets
	}
	byPath := map[string]Module{}
	for _, t := range targets {
		mods, err := listModules(root, t)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", t, err)
		}
		for _, m := range mods {
			byPath[m.Path] = m
		}
	}

	out := make([]Module, 0, len(byPath))
	for _, m := range byPath {
		out = append(out, m)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Path < out[j].Path })
	return out, nil
}

// moduleFormat prints one module per line: path, version and dir, and then the
// replacement's path, version and dir when there is one. Fields are separated
// by tabs, which cannot occur in an import path or a directory name on a
// platform we support.
const moduleFormat = `{{if .Module}}{{if not .Module.Main}}` +
	`{{.Module.Path}}{{"\t"}}{{.Module.Version}}{{"\t"}}{{.Module.Dir}}` +
	`{{with .Module.Replace}}{{"\t"}}{{.Path}}{{"\t"}}{{.Version}}{{"\t"}}{{.Dir}}{{end}}` +
	`{{"\n"}}{{end}}{{end}}`

func listModules(root string, t Target) ([]Module, error) {
	cmd := exec.Command("go", "list", "-deps", "-f", moduleFormat, BinaryPackage)
	cmd.Dir = root
	cmd.Env = append(os.Environ(),
		"GOWORK=off", "CGO_ENABLED=0", "GOOS="+t.OS, "GOARCH="+t.Arch)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return nil, fmt.Errorf("go list -deps: %w\n%s", err, out)
	}
	var mods []Module
	for _, line := range strings.Split(string(out), "\n") {
		fields := strings.Split(line, "\t")
		if len(fields) < 3 || fields[0] == "" {
			continue
		}
		m := Module{Path: fields[0], Version: fields[1], Dir: fields[2]}
		if len(fields) >= 6 && fields[3] != "" {
			m.Replacement = &Replacement{Path: fields[3], Version: fields[4], Dir: fields[5]}
		}
		mods = append(mods, m)
	}
	return mods, nil
}

// findLink picks the notice entry for a module path. A submodule such as
// example.com/lib/backend is covered by its parent example.com/lib; the
// longest matching name wins when several prefixes are listed.
func findLink(path string, links []Link) (Link, bool) {
	var best Link
	found := false
	for _, l := range links {
		if path != l.Name && !strings.HasPrefix(path, l.Name+"/") {
			continue
		}
		if !found || len(l.Name) > len(best.Name) {
			best, found = l, true
		}
	}
	return best, found
}

// normaliseText turns CRLF and lone CR into LF and guarantees exactly one
// trailing newline, so the file is identical no matter which platform runs the
// generator.
func normaliseText(s string) string {
	s = strings.ReplaceAll(s, "\r\n", "\n")
	s = strings.ReplaceAll(s, "\r", "\n")
	s = strings.TrimRight(s, "\n")
	return s + "\n"
}

// Render builds the link file from modules and the notice's component links.
// It performs no I/O, which makes the output easy to test with fixed modules.
func Render(mods []Module, links []Link) ([]byte, error) {
	sorted := append([]Module(nil), mods...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].Path < sorted[j].Path })

	var b bytes.Buffer
	b.WriteString("Tingly Infer third-party licence links\n")
	b.WriteString("======================================\n\n")
	b.WriteString("This file lists the third-party Go modules linked into the release\n")
	b.WriteString("build of tingly-infer and links each one to its upstream licence text.\n")
	b.WriteString("The complete texts are not bundled; follow the links to read the terms\n")
	b.WriteString("at the source. Tingly Infer's own licence is LICENSE.txt. A custom build\n")
	b.WriteString("with extra build tags can link more modules; regenerate with\n")
	b.WriteString("`go run ./script/licenses` (add `-targets`) to cover such a binary.\n\n")
	b.WriteString("Only Go modules are covered here. llama.cpp, stable-diffusion.cpp, MLX\n")
	b.WriteString("and mlx-c are separate projects that tingly-infer opens at run time from\n")
	b.WriteString("paths the operator provides. They are not Go modules, are not compiled\n")
	b.WriteString("into the binary, and are not included in release archives; their\n")
	b.WriteString("licence links are in THIRD_PARTY_NOTICES.md. That notice also records the\n")
	b.WriteString("one exception: the optional cpu container image is built by running\n")
	b.WriteString("`setup`, so it redistributes a pinned llama.cpp runtime and the SmolLM2\n")
	b.WriteString("demo model.\n\n")

	for _, m := range sorted {
		link, ok := findLink(m.Path, links)
		if !ok {
			return nil, fmt.Errorf("module %s %s: no notice entry with an upstream licence link; add it to internal/notices/components.json", m.Path, m.displayVersion())
		}
		if strings.TrimSpace(link.LicenseURL) == "" || strings.TrimSpace(link.Upstream) == "" {
			return nil, fmt.Errorf("module %s: notice entry %q has no licence or upstream URL", m.Path, link.Name)
		}
		fmt.Fprintln(&b, entryRule)
		fmt.Fprintf(&b, "Module:       %s\n", m.Path)
		fmt.Fprintf(&b, "Version:      %s\n", m.displayVersion())
		fmt.Fprintf(&b, "License:      %s\n", link.License)
		fmt.Fprintf(&b, "License text: %s\n", link.LicenseURL)
		fmt.Fprintf(&b, "Upstream:     %s\n", link.Upstream)
		fmt.Fprintf(&b, "Source:       %s\n", m.sourceURL())
		if m.Replacement != nil && m.Replacement.Path != "" {
			version := strings.TrimSpace(m.Replacement.Version)
			if version == "" {
				version = "(devel)"
			}
			fmt.Fprintf(&b, "Replaced by:  %s %s\n", m.Replacement.Path, version)
		}
		fmt.Fprintln(&b, entryRule)
		b.WriteString("\n")
	}
	return []byte(normaliseText(b.String())), nil
}

// ParseTargets turns "os/arch" strings into targets. The release script and
// the CLI both use it, so "linux/amd64" cannot mean different things in two
// places.
func ParseTargets(values []string) ([]Target, error) {
	var out []Target
	for _, value := range values {
		value = strings.TrimSpace(value)
		if value == "" {
			continue
		}
		osName, arch, ok := strings.Cut(value, "/")
		if !ok || osName == "" || arch == "" {
			return nil, fmt.Errorf("malformed target %q (want os/arch)", value)
		}
		out = append(out, Target{OS: osName, Arch: arch})
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("no targets")
	}
	return out, nil
}
