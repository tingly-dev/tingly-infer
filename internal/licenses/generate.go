// Package licenses renders THIRD_PARTY_LICENSES.txt, the third-party licence
// record shipped with tingly-infer.
//
// The file has three parts. A table lists every third-party Go module linked
// into the release build with its version, licence type, per-module copyright
// line(s) and upstream links. A "License texts" appendix reproduces one copy
// of each licence type actually used, because the permission terms are the
// same within a type while the copyright line differs and is kept per module
// in the table. A "NOTICE files" section carries the upstream NOTICE files
// that Apache-2.0 (and some MIT modules) require redistributors to pass on.
//
// A linked module whose licence file is missing, whose copyright cannot be
// found, or that the notice data does not describe is an error rather than a
// silent omission. A body that is not a recognised standard text is kept whole
// as its own entry instead of being forced into a known type.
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

// Module is one module linked into the binary. Dir is where its source tree
// (and therefore its licence file) lives; it never appears in the generated
// text.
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

// sourceDir is the directory to read the licence from. A module replaced by a
// local checkout may only report the replacement's directory.
func (m Module) sourceDir() string {
	if strings.TrimSpace(m.Dir) != "" {
		return m.Dir
	}
	if m.Replacement != nil {
		return m.Replacement.Dir
	}
	return ""
}

// sourceURL points at the module's documentation and source. pkg.go.dev works
// for any import path, including modules whose repository URL is not derivable
// from the path. A replaced module links to the replacement, because that is
// the code that was linked; a local replacement keeps the original path so the
// URL never becomes a local directory.
func (m Module) sourceURL() string {
	path, version := m.Path, m.Version
	if m.Replacement != nil && modulePathLike(m.Replacement.Path) {
		path, version = m.Replacement.Path, m.Replacement.Version
	}
	if v := strings.TrimSpace(version); v != "" {
		return "https://pkg.go.dev/" + path + "@" + v
	}
	return "https://pkg.go.dev/" + path
}

// modulePathLike reports whether p looks like an import path rather than a
// local directory, so a local replace is never rendered as a pkg.go.dev URL.
func modulePathLike(p string) bool {
	if p == "" || strings.HasPrefix(p, ".") || strings.HasPrefix(p, "/") || strings.Contains(p, `\`) {
		return false
	}
	return strings.Contains(strings.SplitN(p, "/", 2)[0], ".")
}

// Link is the notice data for one component: its licence name and the URLs
// where the licence text and the upstream project live.
type Link struct {
	Name       string
	License    string
	LicenseURL string
	Upstream   string
}

// Entry pairs a linked module with its notice link and the licence material
// read from the module's own source tree.
type Entry struct {
	Module  Module
	Link    Link
	License License
}

// Generate builds the licence record for root over targets.
func Generate(root string, targets []Target) ([]byte, error) {
	data, _, err := generate(root, targets)
	return data, err
}

// Write regenerates FileName under root and reports how many modules it
// covers. The file is deterministic: module order is sorted, line endings are
// normalised and licence bodies come from version-pinned module archives, so
// two runs over the same module graph produce equal bytes.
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
// generates, so a dependency upgrade cannot leave a stale licence record in
// the archives.
func Check(root string, targets []Target) error {
	want, err := Generate(root, targets)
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
	entries, err := Entries(mods, links)
	if err != nil {
		return nil, nil, err
	}
	data, err := Render(entries)
	if err != nil {
		return nil, nil, err
	}
	return data, mods, nil
}

// noticeLinks returns the Go-module components from the notice data. The
// notice is the single source of truth for licence names and upstream links,
// so the licence record and THIRD_PARTY_NOTICES.md cannot disagree.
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

// Entries resolves every linked module's notice link and reads its licence and
// NOTICE files. Any gap is an error that names the module.
func Entries(mods []Module, links []Link) ([]Entry, error) {
	entries, err := pairModules(mods, links)
	if err != nil {
		return nil, err
	}
	for i := range entries {
		lic, err := loadLicense(entries[i].Module.sourceDir(), entries[i].Module.Path, entries[i].Module.displayVersion())
		if err != nil {
			return nil, err
		}
		switch declared := entries[i].Link.License; {
		case lic.Type != "" && declared != "" && lic.Type != declared:
			return nil, fmt.Errorf("module %s %s: notice says %s but the licence file is %s; update internal/notices/components.json",
				entries[i].Module.Path, entries[i].Module.displayVersion(), declared, lic.Type)
		case lic.Type == "" && knownTypes[declared]:
			return nil, fmt.Errorf("module %s %s: notice says %s but the licence text is not a recognised %s text; update the classifier or internal/notices/components.json",
				entries[i].Module.Path, entries[i].Module.displayVersion(), declared, declared)
		}
		entries[i].License = lic
	}
	return entries, nil
}

// pairModules attaches the notice link to each module, sorted by module path.
// It performs no file I/O; Entries adds the licence material.
func pairModules(mods []Module, links []Link) ([]Entry, error) {
	sorted := append([]Module(nil), mods...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].Path < sorted[j].Path })

	out := make([]Entry, 0, len(sorted))
	seen := make(map[string]bool, len(sorted))
	for _, m := range sorted {
		if seen[m.Path] {
			return nil, fmt.Errorf("module %s is listed twice", m.Path)
		}
		seen[m.Path] = true
		link, ok := findLink(m.Path, links)
		if !ok {
			return nil, fmt.Errorf("module %s %s: no notice entry with an upstream licence link; add it to internal/notices/components.json", m.Path, m.displayVersion())
		}
		if strings.TrimSpace(link.LicenseURL) == "" || strings.TrimSpace(link.Upstream) == "" {
			return nil, fmt.Errorf("module %s: notice entry %q has no licence or upstream URL", m.Path, link.Name)
		}
		out = append(out, Entry{Module: m, Link: link})
	}
	return out, nil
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

// textGroup is one appendix entry: a licence body shared by one or more
// modules. A recognised type is deduped by type (its permission text is the
// same); an unrecognised body is deduped by normalised text hash.
type textGroup struct {
	title   string
	hash    string
	body    string
	modules []string
}

// Render builds the licence file from resolved entries. It performs no I/O,
// which makes the output easy to test with fixed data.
func Render(entries []Entry) ([]byte, error) {
	sorted := append([]Entry(nil), entries...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].Module.Path < sorted[j].Module.Path })

	var b bytes.Buffer
	b.WriteString("Tingly Infer third-party licences\n")
	b.WriteString("=================================\n\n")
	b.WriteString("This file lists the third-party Go modules linked into the release\n")
	b.WriteString("build of tingly-infer. Each row records the module, its version, its\n")
	b.WriteString("licence type, the copyright line(s) taken from the module's own licence\n")
	b.WriteString("file, and the project, upstream licence and source URLs. The licence\n")
	b.WriteString("texts follow the table: one copy of each licence type actually used,\n")
	b.WriteString("because the permission terms are the same for every module of a type,\n")
	b.WriteString("while the copyright line differs and is kept per module in the table.\n")
	b.WriteString("A body that is not a recognised standard text is reproduced whole as\n")
	b.WriteString("its own entry. Upstream NOTICE files are reproduced at the end.\n\n")
	b.WriteString("Tingly Infer's own licence is LICENSE.txt. A custom build with extra\n")
	b.WriteString("build tags can link more modules; regenerate with\n")
	b.WriteString("`go run ./script/licenses` (add `-targets`) to cover such a binary.\n\n")
	b.WriteString("Only Go modules are covered here. llama.cpp, stable-diffusion.cpp,\n")
	b.WriteString("whisper.cpp, MLX and mlx-c are separate projects that tingly-infer opens\n")
	b.WriteString("at run time from paths the operator provides. They are not Go modules,\n")
	b.WriteString("are not compiled into the binary, and are not included in release\n")
	b.WriteString("archives, so their licence texts are not reproduced here; their licence\n")
	b.WriteString("links are in THIRD_PARTY_NOTICES.md. That notice also records the one\n")
	b.WriteString("exception: the optional cpu container image is built by running `setup`,\n")
	b.WriteString("so it redistributes a pinned llama.cpp runtime and the SmolLM2 demo model.\n\n")

	if len(sorted) > 0 {
		b.WriteString("Linked Go modules\n")
		b.WriteString("=================\n\n")
		b.WriteString("| Module | Version | License | Copyright | Project | Upstream license | Source |\n")
		b.WriteString("|---|---|---|---|---|---|---|\n")
		for _, e := range sorted {
			fmt.Fprintf(&b, "| %s | %s | %s | %s | %s | %s | %s |\n",
				cell(e.Module.Path),
				cell(e.Module.displayVersion()),
				cell(e.License.displayType()),
				cell(strings.Join(e.License.Copyright, "; ")),
				cell(e.Link.Upstream),
				cell(e.Link.LicenseURL),
				cell(e.Module.sourceURL()),
			)
		}
		b.WriteString("\n")
		if replaced := replacementLines(sorted); len(replaced) > 0 {
			b.WriteString("Replaced modules\n")
			b.WriteString("----------------\n\n")
			for _, line := range replaced {
				b.WriteString("- " + line + "\n")
			}
			b.WriteString("\n")
		}
	}

	groups, order := groupTexts(sorted)
	b.WriteString("License texts\n")
	b.WriteString("=============\n\n")
	b.WriteString("The copyright line that varies per module is in the table above; a\n")
	b.WriteString("standard text below is reproduced without it. Custom texts are kept\n")
	b.WriteString("whole. Each body is included once, in full; nothing is truncated.\n\n")
	if len(order) == 0 {
		b.WriteString("No licence texts were read.\n\n")
	}
	for _, key := range order {
		g := groups[key]
		fmt.Fprintln(&b, entryRule)
		fmt.Fprintf(&b, "License: %s (%d bytes)\n", g.title, len(g.body))
		fmt.Fprintf(&b, "Used by: %s\n", strings.Join(g.modules, ", "))
		if len(g.body) >= hugeLicenseBytes {
			fmt.Fprintf(&b, "Note: this licence body is %d bytes; it is reproduced in full below, not truncated.\n", len(g.body))
		}
		fmt.Fprintln(&b, entryRule)
		b.WriteString("\n")
		b.WriteString(g.body)
		b.WriteString("\n")
	}

	b.WriteString("NOTICE files\n")
	b.WriteString("============\n\n")
	b.WriteString("Upstream NOTICE files are reproduced in full. Apache-2.0 requires a\n")
	b.WriteString("redistributor to carry them; every linked module that ships one is\n")
	b.WriteString("included, including MIT-licensed modules whose NOTICE records bundled\n")
	b.WriteString("third-party attribution.\n\n")
	noticeCount := 0
	for _, e := range sorted {
		if strings.TrimSpace(e.License.Notice) == "" {
			continue
		}
		noticeCount++
		fmt.Fprintln(&b, entryRule)
		fmt.Fprintf(&b, "Module: %s %s\n", e.Module.Path, e.Module.displayVersion())
		fmt.Fprintf(&b, "File:   %s\n", e.License.NoticeFile)
		fmt.Fprintln(&b, entryRule)
		b.WriteString("\n")
		b.WriteString(normaliseText(e.License.Notice))
		b.WriteString("\n")
	}
	if noticeCount == 0 {
		b.WriteString("No linked module ships a NOTICE file.\n")
	}

	return []byte(normaliseText(b.String())), nil
}

// replacementLines records the code that was actually linked for replaced
// modules. A local replace is named without printing its directory, so a
// developer's checkout path never reaches a published archive.
func replacementLines(entries []Entry) []string {
	var out []string
	for _, e := range entries {
		r := e.Module.Replacement
		if r == nil {
			continue
		}
		target := "a local replacement"
		if modulePathLike(r.Path) {
			target = r.Path
			if v := strings.TrimSpace(r.Version); v != "" {
				target += " " + v
			}
		}
		out = append(out, fmt.Sprintf("%s %s -> %s (the replacement is the linked code)",
			e.Module.Path, e.Module.displayVersion(), target))
	}
	return out
}

// groupTexts dedupes appendix bodies. A recognised licence type becomes one
// entry regardless of cosmetic differences between its upstream files; an
// unrecognised body is keyed by its normalised text hash so two different
// customs cannot be conflated. Modules are attached in sorted path order, so
// the representative body is deterministic.
func groupTexts(entries []Entry) (map[string]*textGroup, []string) {
	groups := map[string]*textGroup{}
	var order []string
	for _, e := range entries {
		key := "type:" + e.License.Type
		if e.License.Type == "" {
			key = "custom:" + e.License.hash()
		}
		g, ok := groups[key]
		if !ok {
			g = &textGroup{
				title: e.License.displayType(),
				hash:  e.License.hash(),
				body:  e.License.displayBody(),
			}
			if e.License.Type == "" {
				g.title = fmt.Sprintf("%s (sha256 %s)", TypeCustom, g.hash[:16])
			}
			groups[key] = g
			order = append(order, key)
		}
		g.modules = append(g.modules, e.Module.Path)
	}
	sort.Slice(order, func(i, j int) bool {
		a, b := groups[order[i]], groups[order[j]]
		if a.title != b.title {
			return a.title < b.title
		}
		return a.hash < b.hash
	})
	return groups, order
}

// cell keeps a value inside one Markdown table cell.
func cell(s string) string {
	return strings.ReplaceAll(strings.ReplaceAll(s, "|", `\|`), "\n", " ")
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
