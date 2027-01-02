// Package bundle builds and installs offline provisioning archives.
//
// A bundle is one gzip-compressed tar file that holds a manifest and a payload
// tree. Export captures everything one deployment needs on a host without
// network access: the InferenceService file, every model file (weights,
// projector, adapters and image components), the llama.cpp runtime and,
// optionally, the stable-diffusion.cpp and MLX runtimes. Import verifies the
// manifest and every digest before it touches the destination tree, then
// installs files atomically and re-seals the managed runtime directories.
//
// The archive is deterministic: entries are sorted by their installation
// path, timestamps are zero, owner fields are empty, and the manifest never
// records wall-clock time. Exporting the same tree twice produces identical
// bytes, so a bundle can be copied and verified by its own SHA-256.
//
// The manifest is the last archive entry. Payload entries are written first
// while their digests are computed, which lets export read every file once.
// Import therefore reads the archive twice: the first pass verifies the
// manifest and all payload digests without writing anything, the second pass
// extracts the verified bytes into a staging directory below the target root
// and moves them into place. A failed verification leaves the destination
// untouched.
package bundle

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path"
	"path/filepath"
	"runtime/debug"
	"sort"
	"strings"
)

const (
	// Schema is the manifest schema version. It is bumped only when the field
	// set changes incompatibly; import refuses every other value.
	Schema = 1
	// ManifestName is the manifest entry at the archive root.
	ManifestName = "manifest.json"
	// payloadPrefix keeps payload entries away from the manifest and makes
	// the archive self-describing when listed by hand.
	payloadPrefix = "payload/"

	// TypeFile is a regular payload file.
	TypeFile = "file"
	// TypeLink is a pack-internal alias (the release symlink chains of the
	// stable-diffusion.cpp runtime). It has no archive entry; import creates a
	// hard link, or a copy, from the target file in the same directory.
	TypeLink = "link"

	maxManifestBytes = 8 << 20
	maxEntries       = 100000

	// maxPayloadFloor and maxPayloadRatio bound the total payload size a
	// bundle may expand to, relative to the compressed archive size, so a
	// small crafted gzip cannot fill the destination disk before validation
	// fails. Real model bundles compress poorly (ratio near 1); text-only
	// bundles stay far below the floor. Padding the archive raises the cap
	// only by the ratio factor.
	maxPayloadFloor = 32 << 20
	maxPayloadRatio = 64
)

// maxPayloadBytes returns the payload ceiling for an archive of compressed
// size archiveSize.
func maxPayloadBytes(archiveSize int64) int64 {
	if archiveSize < 0 {
		archiveSize = 0
	}
	if archiveSize > (1<<62)/maxPayloadRatio {
		return 1 << 62
	}
	return maxPayloadFloor + archiveSize*maxPayloadRatio
}

// Manifest describes one bundle. It is the installer's only source of truth:
// files not listed here are rejected, and every listed file must match its
// digest and size.
type Manifest struct {
	Schema      int    `json:"schema"`
	Tool        string `json:"tool"`
	ToolVersion string `json:"toolVersion"`
	// Platform is the llama.cpp target triple the runtime was built for,
	// for example "linux-amd64-cpu". It is empty when no runtime is bundled.
	Platform string `json:"platform,omitempty"`
	// Config is the install path (relative to the bundle root) of the
	// InferenceService file.
	Config     string      `json:"config"`
	Entries    []Entry     `json:"entries"`
	Packs      []Pack      `json:"packs,omitempty"`
	Components []Component `json:"components"`
	TotalBytes int64       `json:"totalBytes"`
}

// Entry is one installed file or pack-internal link. Dest is always a clean,
// slash-separated path relative to the bundle root.
type Entry struct {
	// Path is the archive entry. It equals payloadPrefix + Dest for files and
	// is empty for links, which have no archive bytes of their own.
	Path      string `json:"path"`
	Dest      string `json:"dest"`
	Role      string `json:"role"`
	Component string `json:"component"`
	Type      string `json:"type"`
	// Link is the target basename in the same destination directory, set for
	// TypeLink only.
	Link   string `json:"link,omitempty"`
	SHA256 string `json:"sha256,omitempty"`
	Size   int64  `json:"size"`
	// Mode is the Unix permission bits to install with.
	Mode uint32 `json:"mode,omitempty"`
}

// Pack identifies a managed runtime directory that import must re-seal after
// installing its files. Dir is relative to the bundle root.
type Pack struct {
	Kind    string   `json:"kind"` // llama, sdcpp or mlx
	Version string   `json:"version"`
	Target  string   `json:"target"`
	Dir     string   `json:"dir"`
	MLX     *MLXMeta `json:"mlx,omitempty"`
}

// MLXMeta is the provenance record mlxpack seals into install.json. Export
// reads it from the source runtime and import writes it back.
type MLXMeta struct {
	MLX        string `json:"mlx"`
	MlxCCommit string `json:"mlxc_commit"`
	MlxCSource string `json:"mlxc_source"`
	MlxCSHA256 string `json:"mlxc_sha256"`
}

// Component groups entries for the size report.
type Component struct {
	Name  string `json:"name"`
	Files int    `json:"files"`
	Bytes int64  `json:"bytes"`
}

// File is one payload file in an export plan. Data, when set, is written
// instead of reading Local; the CLI uses it for a filtered config.
type File struct {
	Local     string
	Data      []byte
	Dest      string
	Role      string
	Component string
}

// Link is one pack-internal alias in an export plan.
type Link struct {
	Dest      string
	Target    string // basename in the same directory
	Role      string
	Component string
}

// Plan is everything export needs. It is built by the caller so the bundle
// package never has to know about InferenceService YAML.
type Plan struct {
	Config   File
	Files    []File
	Links    []Link
	Packs    []Pack
	Platform string
}

// Version reports the tool version recorded in the manifest. Module builds
// use the module version; source builds use the short VCS revision so a
// bundle can be traced back to a commit.
func Version() string {
	bi, ok := debug.ReadBuildInfo()
	if !ok {
		return "devel"
	}
	if v := bi.Main.Version; v != "" && v != "(devel)" {
		return v
	}
	for _, s := range bi.Settings {
		if s.Key == "vcs.revision" && len(s.Value) >= 12 {
			return "devel+" + s.Value[:12]
		}
	}
	return "devel"
}

// Validate checks the manifest's internal consistency. It does not touch the
// filesystem: archive entries and digests are checked against the read data
// by the importer.
func Validate(m *Manifest) error { return validate(m, true) }

// validate is Validate with an option to skip digest checks, which lets
// --dry-run describe a plan whose files have been sized but not hashed.
func validate(m *Manifest, digests bool) error {
	if m == nil {
		return errors.New("bundle: empty manifest")
	}
	if m.Schema != Schema {
		return fmt.Errorf("bundle: unsupported schema %d (want %d)", m.Schema, Schema)
	}
	if m.Tool == "" {
		return errors.New("bundle: manifest does not name the tool")
	}
	if m.ToolVersion == "" {
		return errors.New("bundle: manifest does not name the tool version")
	}
	if hasControl(m.Tool) || hasControl(m.ToolVersion) {
		return errors.New("bundle: manifest tool fields must not contain control characters")
	}
	if len(m.Entries) == 0 {
		return errors.New("bundle: manifest has no entries")
	}
	if len(m.Entries) > maxEntries {
		return fmt.Errorf("bundle: manifest has %d entries (limit %d)", len(m.Entries), maxEntries)
	}
	if m.Platform != "" {
		if err := validTarget(m.Platform); err != nil {
			return fmt.Errorf("bundle: platform: %w", err)
		}
	}

	dests := make(map[string]*Entry, len(m.Entries))
	folded := make(map[string]string, len(m.Entries))
	links := make(map[string]string, len(m.Entries))
	configs := 0
	var total int64
	for i := range m.Entries {
		e := &m.Entries[i]
		if err := checkRel(e.Dest); err != nil {
			return fmt.Errorf("bundle: entry %q: dest: %w", e.Dest, err)
		}
		if _, ok := dests[e.Dest]; ok {
			return fmt.Errorf("bundle: duplicate destination %q", e.Dest)
		}
		// A case-insensitive filesystem must not make two entries collide.
		key := strings.ToLower(e.Dest)
		if prev, ok := folded[key]; ok {
			return fmt.Errorf("bundle: destinations %q and %q differ only in case", prev, e.Dest)
		}
		folded[key] = e.Dest
		dests[e.Dest] = e
		if e.Role == "" || e.Component == "" {
			return fmt.Errorf("bundle: entry %q needs a role and component", e.Dest)
		}
		if hasControl(e.Role) || hasControl(e.Component) {
			return fmt.Errorf("bundle: entry %q role/component must not contain control characters", e.Dest)
		}
		switch e.Type {
		case TypeFile:
			if e.Path != payloadPrefix+e.Dest {
				return fmt.Errorf("bundle: entry %q has archive path %q", e.Dest, e.Path)
			}
			if digests {
				if len(e.SHA256) != sha256.Size*2 || strings.ToLower(e.SHA256) != e.SHA256 {
					return fmt.Errorf("bundle: entry %q has invalid sha256 %q", e.Dest, e.SHA256)
				}
				if _, err := hex.DecodeString(e.SHA256); err != nil {
					return fmt.Errorf("bundle: entry %q has invalid sha256 %q", e.Dest, e.SHA256)
				}
			}
			if e.Size < 0 {
				return fmt.Errorf("bundle: entry %q has negative size", e.Dest)
			}
			if e.Mode&^0o777 != 0 {
				return fmt.Errorf("bundle: entry %q has unsupported mode bits %o", e.Dest, e.Mode)
			}
			if e.Mode&0o002 != 0 {
				return fmt.Errorf("bundle: entry %q must not be world-writable (mode %o)", e.Dest, e.Mode)
			}
			if e.Link != "" {
				return fmt.Errorf("bundle: entry %q is a file with a link target", e.Dest)
			}
			total += e.Size
		case TypeLink:
			if e.Path != "" {
				return fmt.Errorf("bundle: link %q has an archive path", e.Dest)
			}
			if e.SHA256 != "" || e.Size != 0 {
				return fmt.Errorf("bundle: link %q must not carry bytes", e.Dest)
			}
			if err := checkLink(e.Link); err != nil {
				return fmt.Errorf("bundle: link %q: %w", e.Dest, err)
			}
			links[e.Dest] = e.Link
		default:
			return fmt.Errorf("bundle: entry %q has unknown type %q", e.Dest, e.Type)
		}
		if e.Role == "config" {
			configs++
			if e.Type != TypeFile {
				return fmt.Errorf("bundle: config %q must be a regular file", e.Dest)
			}
			if m.Config != e.Dest {
				return fmt.Errorf("bundle: config is listed as %q but manifest.config is %q", e.Dest, m.Config)
			}
		}
	}
	if configs != 1 {
		return fmt.Errorf("bundle: manifest must list exactly one config entry, found %d", configs)
	}
	if m.Config == "" {
		return errors.New("bundle: manifest.config is empty")
	}
	// A link target must be a file or another link in the same directory, and
	// the chain must terminate without a cycle.
	for dest, target := range links {
		seen := map[string]bool{dest: true}
		cur := path.Join(path.Dir(dest), target)
		for hops := 0; ; hops++ {
			if hops > len(links)+1 {
				return fmt.Errorf("bundle: link %q has a cycle", dest)
			}
			if t, ok := links[cur]; ok {
				if seen[cur] {
					return fmt.Errorf("bundle: link %q has a cycle", dest)
				}
				seen[cur] = true
				cur = path.Join(path.Dir(cur), t)
				continue
			}
			e, ok := dests[cur]
			if !ok || e.Type != TypeFile {
				return fmt.Errorf("bundle: link %q points at %q, which is not a file or link in the bundle", dest, target)
			}
			break
		}
	}

	// Components must cover every entry and match TotalBytes exactly.
	computed := make(map[string]Component)
	for i := range m.Entries {
		e := &m.Entries[i]
		c := computed[e.Component]
		c.Name = e.Component
		c.Files++
		c.Bytes += e.Size
		computed[e.Component] = c
	}
	if len(computed) != len(m.Components) {
		return fmt.Errorf("bundle: manifest lists %d component(s), entries use %d", len(m.Components), len(computed))
	}
	seenComponents := make(map[string]bool, len(m.Components))
	for _, got := range m.Components {
		if seenComponents[got.Name] {
			return fmt.Errorf("bundle: component %q is listed twice", got.Name)
		}
		seenComponents[got.Name] = true
		want, ok := computed[got.Name]
		if !ok || want != got {
			return fmt.Errorf("bundle: component %q is %+v, entries give %+v", got.Name, got, want)
		}
	}
	if m.TotalBytes != total {
		return fmt.Errorf("bundle: manifest total is %d bytes, entries sum to %d", m.TotalBytes, total)
	}

	// Pack directories must be clean relative paths and must not overlap a
	// payload destination in a way that makes re-sealing ambiguous.
	for _, p := range m.Packs {
		if err := checkRel(p.Dir); err != nil {
			return fmt.Errorf("bundle: pack %s/%s: %w", p.Kind, p.Target, err)
		}
		if err := validTarget(p.Target); err != nil {
			return fmt.Errorf("bundle: pack %s: %w", p.Kind, err)
		}
		switch p.Kind {
		case "llama", "sdcpp", "whisper":
			if p.MLX != nil {
				return fmt.Errorf("bundle: pack %s/%s carries MLX metadata", p.Kind, p.Target)
			}
		case "mlx":
			if p.MLX == nil {
				return fmt.Errorf("bundle: MLX pack %s has no metadata", p.Target)
			}
			if p.Version == "" || p.MLX.MLX != p.Version {
				return fmt.Errorf("bundle: MLX pack %s stamps version %q but carries metadata for MLX %q", p.Target, p.Version, p.MLX.MLX)
			}
		default:
			return fmt.Errorf("bundle: unknown pack kind %q", p.Kind)
		}
	}
	return nil
}

// hasControl reports whether s contains a control character (C0 or DEL).
func hasControl(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] < 0x20 || s[i] == 0x7f {
			return true
		}
	}
	return false
}

// checkRel accepts a clean, relative slash path that stays inside the root and
// is safe on Windows as well.
func checkRel(p string) error {
	if p == "" {
		return errors.New("empty path")
	}
	if err := unsafePathChars(p); err != nil {
		return err
	}
	if strings.HasPrefix(p, "/") {
		return fmt.Errorf("path %q is absolute", p)
	}
	for _, part := range strings.Split(p, "/") {
		switch part {
		case "", ".", "..":
			return fmt.Errorf("path %q is not clean", p)
		}
		if strings.HasSuffix(part, " ") || strings.HasSuffix(part, ".") {
			return fmt.Errorf("path %q has a segment ending in a space or dot", p)
		}
		if windowsReserved(part) {
			return fmt.Errorf("path %q uses a Windows reserved name", p)
		}
	}
	if filepath.IsAbs(filepath.FromSlash(p)) {
		return fmt.Errorf("path %q is absolute", p)
	}
	return nil
}

// unsafePathChars rejects separators, colon (drive/ADS), NUL, control bytes
// and the characters Windows forbids in a file name.
func unsafePathChars(p string) error {
	for _, r := range p {
		if r == '\\' || r == ':' || r == 0 || r < 0x20 || r == 0x7f || strings.ContainsRune(`*?"<>|`, r) {
			return fmt.Errorf("path %q contains a forbidden character %q", p, r)
		}
	}
	return nil
}

// windowsReserved rejects device names such as NUL and COM1, with or without
// an extension. A bundle may be imported on Windows even when it was built
// elsewhere.
func windowsReserved(part string) bool {
	if i := strings.IndexByte(part, '.'); i >= 0 {
		part = part[:i]
	}
	switch strings.ToUpper(part) {
	case "CON", "PRN", "AUX", "NUL":
		return true
	}
	if len(part) == 4 {
		upper := strings.ToUpper(part)
		if (strings.HasPrefix(upper, "COM") || strings.HasPrefix(upper, "LPT")) && upper[3] >= '1' && upper[3] <= '9' {
			return true
		}
	}
	return false
}

// checkLink accepts only a plain basename: symlink targets in a release pack
// never leave their directory.
func checkLink(p string) error {
	if p == "" {
		return errors.New("empty link target")
	}
	if p == "." || p == ".." || strings.Contains(p, "/") {
		return fmt.Errorf("link target %q is not a plain file name", p)
	}
	if err := unsafePathChars(p); err != nil {
		return fmt.Errorf("link target: %w", err)
	}
	return nil
}

// validTarget accepts a runtime triple such as linux-amd64-cpu without
// letting a manifest turn it into a path.
func validTarget(t string) error {
	if t == "" {
		return errors.New("empty target")
	}
	if t == "." || t == ".." {
		return fmt.Errorf("invalid target %q", t)
	}
	for _, r := range t {
		if !(r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' || r == '.' || r == '_' || r == '-') {
			return fmt.Errorf("invalid target %q", t)
		}
	}
	return nil
}

// componentSummary builds the sorted component list from entries.
func componentSummary(entries []Entry) []Component {
	byName := make(map[string]Component)
	for _, e := range entries {
		c := byName[e.Component]
		c.Name = e.Component
		c.Files++
		c.Bytes += e.Size
		byName[e.Component] = c
	}
	out := make([]Component, 0, len(byName))
	for _, c := range byName {
		out = append(out, c)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out
}

// List validates an export plan and computes the manifest metadata without
// reading payload bytes. It is what --dry-run prints.
func List(plan Plan) (*Manifest, error) {
	entries, links, total, err := planEntries(plan)
	if err != nil {
		return nil, err
	}
	m := &Manifest{
		Schema:      Schema,
		Tool:        "tingly-infer",
		ToolVersion: Version(),
		Platform:    plan.Platform,
		Config:      plan.Config.Dest,
		Entries:     append(entries, links...),
		Packs:       sortedPacks(plan.Packs),
		Components:  componentSummary(append(entries, links...)),
		TotalBytes:  total,
	}
	if err := validate(m, false); err != nil {
		return nil, err
	}
	return m, nil
}

// planEntries normalizes the plan: it validates paths, fills in sizes for
// data-backed files, sorts files by destination and links last.
func planEntries(plan Plan) (files []Entry, links []Entry, total int64, err error) {
	all := make([]File, 0, len(plan.Files)+1)
	all = append(all, plan.Config)
	all = append(all, plan.Files...)
	seen := make(map[string]bool, len(all))
	for _, f := range all {
		if err := checkRel(f.Dest); err != nil {
			return nil, nil, 0, fmt.Errorf("bundle: %s: %w", f.Dest, err)
		}
		if seen[f.Dest] {
			return nil, nil, 0, fmt.Errorf("bundle: duplicate destination %q", f.Dest)
		}
		seen[f.Dest] = true
		e := Entry{
			Path: payloadPrefix + f.Dest, Dest: f.Dest, Role: f.Role,
			Component: f.Component, Type: TypeFile, Mode: 0o644,
		}
		if f.Data != nil {
			e.Size = int64(len(f.Data))
		} else {
			info, err := os.Lstat(f.Local)
			if err != nil {
				return nil, nil, 0, fmt.Errorf("bundle: %s: %w", f.Dest, err)
			}
			if !info.Mode().IsRegular() {
				return nil, nil, 0, fmt.Errorf("bundle: %s is not a regular file", f.Local)
			}
			e.Size = info.Size()
		}
		if f.Role == "" || f.Component == "" {
			return nil, nil, 0, fmt.Errorf("bundle: %s needs a role and component", f.Dest)
		}
		total += e.Size
		files = append(files, e)
	}
	sort.Slice(files, func(i, j int) bool { return files[i].Dest < files[j].Dest })

	for _, l := range plan.Links {
		if err := checkRel(l.Dest); err != nil {
			return nil, nil, 0, fmt.Errorf("bundle: link: %w", err)
		}
		if seen[l.Dest] {
			return nil, nil, 0, fmt.Errorf("bundle: duplicate destination %q", l.Dest)
		}
		seen[l.Dest] = true
		if err := checkLink(l.Target); err != nil {
			return nil, nil, 0, fmt.Errorf("bundle: link %s: %w", l.Dest, err)
		}
		if l.Role == "" || l.Component == "" {
			return nil, nil, 0, fmt.Errorf("bundle: link %s needs a role and component", l.Dest)
		}
		links = append(links, Entry{
			Dest: l.Dest, Role: l.Role, Component: l.Component,
			Type: TypeLink, Link: l.Target,
		})
	}
	sort.Slice(links, func(i, j int) bool { return links[i].Dest < links[j].Dest })
	return files, links, total, nil
}

func sortedPacks(packs []Pack) []Pack {
	if len(packs) == 0 {
		return nil
	}
	out := append([]Pack(nil), packs...)
	sort.Slice(out, func(i, j int) bool {
		if out[i].Kind != out[j].Kind {
			return out[i].Kind < out[j].Kind
		}
		if out[i].Dir != out[j].Dir {
			return out[i].Dir < out[j].Dir
		}
		return out[i].Target < out[j].Target
	})
	return out
}

func marshalManifest(m *Manifest) ([]byte, error) {
	data, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return nil, err
	}
	return append(data, '\n'), nil
}
