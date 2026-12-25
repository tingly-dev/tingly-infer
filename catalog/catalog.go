// Package catalog is the pinned table of starter models used by
// `tingly-infer setup` and `tingly-infer doctor`.
//
// The data lives in models.yaml beside this file and is embedded in the
// binary, so a standalone download needs no source tree. Every file entry pins
// the repository commit, path, byte size and SHA-256; setup downloads exactly
// those bytes and doctor verifies them again.
//
// The table is intentionally small and hand-maintained. Refresh a pin from the
// public Hugging Face API (see the comment at the top of models.yaml) and run
// `go test ./catalog`; validation rejects a moving revision, an uppercase or
// malformed digest, a duplicate name and an unknown hardware class.
package catalog

import (
	"bytes"
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path"
	"strings"

	"go.yaml.in/yaml/v3"
)

//go:embed models.yaml
var embedded []byte

// Hardware is the coarse class used to describe what a model can do and what
// the host needs. It is informational for setup and drives doctor's GPU note.
type Hardware string

const (
	HardwareCPU       Hardware = "cpu"
	HardwareGPU       Hardware = "gpu"
	HardwareVision    Hardware = "vision"
	HardwareEmbedding Hardware = "embedding"
	HardwareImage     Hardware = "image"
	HardwareAudio     Hardware = "audio"
	// HardwareSpeech marks a transcription-only model served by whisper.cpp
	// rather than the chat endpoints.
	HardwareSpeech Hardware = "speech"
	// HardwareMLX marks a Hugging Face safetensors directory served by the Go
	// MLX graph on Apple Silicon (macOS arm64). Its files keep their
	// repository names inside the model directory.
	HardwareMLX Hardware = "mlx"
)

var hardwareClasses = map[Hardware]bool{
	HardwareCPU: true, HardwareGPU: true, HardwareVision: true,
	HardwareEmbedding: true, HardwareImage: true, HardwareAudio: true,
	HardwareSpeech: true, HardwareMLX: true,
}

// File roles. A model has exactly one primary file (weights or diffusion) and
// may add a projector.
const (
	RoleWeights     = "weights"
	RoleProjector   = "projector"
	RoleDiffusion   = "diffusion"
	RoleTextEncoder = "text_encoder"
	RoleVAE         = "vae"
	RoleVision      = "vision"
	RoleAdapter     = "adapter"
	// RoleConfig and RoleTokenizer are the non-weight files of an MLX
	// directory: config.json, and tokenizer.json with tokenizer_config.json.
	RoleConfig    = "config"
	RoleTokenizer = "tokenizer"
)

var roles = map[string]bool{
	RoleWeights: true, RoleProjector: true, RoleDiffusion: true,
	RoleTextEncoder: true, RoleVAE: true, RoleVision: true, RoleAdapter: true,
	RoleConfig: true, RoleTokenizer: true,
}

// mlxRequired are the directory files every MLX entry must pin, besides its
// model*.safetensors weights.
var mlxRequired = []string{"config.json", "tokenizer.json", "tokenizer_config.json"}

// File is one artifact pinned to an exact repository revision.
type File struct {
	Role     string `yaml:"role"`
	Repo     string `yaml:"repo"`
	Revision string `yaml:"revision"`
	Path     string `yaml:"path"`
	Size     int64  `yaml:"size"`
	SHA256   string `yaml:"sha256"`
	// Dest is the file name inside the model's local directory.
	Dest string `yaml:"dest"`
}

// Fixture is a sample input shipped with the source tree, not downloaded by
// setup. It is recorded so doctor and tests can name the same bytes.
type Fixture struct {
	Path   string `yaml:"path"`
	Size   int64  `yaml:"size"`
	SHA256 string `yaml:"sha256"`
}

// Model is one starter choice.
type Model struct {
	Name        string   `yaml:"name"`
	Title       string   `yaml:"title"`
	Description string   `yaml:"description"`
	License     string   `yaml:"license"`
	Hardware    Hardware `yaml:"hardware"`
	Note        string   `yaml:"note"`
	// MinRAMGiB and RecommendedRAMGiB bound the host RAM needed to serve the
	// model at the default context, including weights, KV cache, workspace and
	// OS headroom. Minimum is the floor for a single healthy instance;
	// recommended leaves room for the OS and other applications.
	MinRAMGiB         int      `yaml:"min_ram_gib"`
	RecommendedRAMGiB int      `yaml:"recommended_ram_gib"`
	Files             []File   `yaml:"files"`
	Fixture           *Fixture `yaml:"fixture"`
}

// Catalog is the parsed table.
type Catalog struct {
	Version int     `yaml:"version"`
	Default string  `yaml:"default"`
	Models  []Model `yaml:"models"`
}

// Load parses and validates the embedded catalog.
func Load() (*Catalog, error) { return Parse(embedded) }

// Parse parses and validates a catalog document.
func Parse(data []byte) (*Catalog, error) {
	dec := yaml.NewDecoder(bytes.NewReader(data))
	dec.KnownFields(true)
	var c Catalog
	if err := dec.Decode(&c); err != nil {
		return nil, fmt.Errorf("catalog: %w", err)
	}
	if err := dec.Decode(new(any)); err != io.EOF {
		return nil, errors.New("catalog: expected exactly one YAML document")
	}
	if err := c.validate(); err != nil {
		return nil, err
	}
	return &c, nil
}

// Get returns the named model.
func (c *Catalog) Get(name string) (*Model, bool) {
	for i := range c.Models {
		if c.Models[i].Name == name {
			return &c.Models[i], true
		}
	}
	return nil, false
}

// DefaultModel returns the catalog's default entry.
func (c *Catalog) DefaultModel() (*Model, error) {
	m, ok := c.Get(c.Default)
	if !ok {
		return nil, fmt.Errorf("catalog: default model %q is not listed", c.Default)
	}
	return m, nil
}

// Names lists the short names in stable order.
func (c *Catalog) Names() []string {
	names := make([]string, len(c.Models))
	for i := range c.Models {
		names[i] = c.Models[i].Name
	}
	return names
}

// Primary returns the weights or diffusion file.
func (m *Model) Primary() (File, bool) {
	for _, f := range m.Files {
		if f.Role == RoleWeights || f.Role == RoleDiffusion {
			return f, true
		}
	}
	return File{}, false
}

// Projector returns the multimodal projector, when present.
func (m *Model) Projector() (File, bool) {
	for _, f := range m.Files {
		if f.Role == RoleProjector {
			return f, true
		}
	}
	return File{}, false
}

// TotalBytes is the sum of every file's pinned size.
func (m *Model) TotalBytes() int64 {
	var n int64
	for _, f := range m.Files {
		n += f.Size
	}
	return n
}

// RAMVerdict classifies host memory against a model's RAM guidance.
type RAMVerdict string

const (
	RAMUnknown      RAMVerdict = "unknown"
	RAMInsufficient RAMVerdict = "insufficient"
	RAMTight        RAMVerdict = "tight"
	RAMOK           RAMVerdict = "ok"
)

// RAMFit compares a host's memory with a catalog entry's guidance. Host figures
// are in GiB; AvailableGiB is zero when the platform cannot report it.
type RAMFit struct {
	Model            string
	MinGiB           int
	RecommendedGiB   int
	HostTotalGiB     float64
	HostAvailableGiB float64
	Verdict          RAMVerdict
}

// CheckRAM evaluates host memory in bytes against the model's guidance. A host
// is insufficient when total RAM is below the minimum, tight when total RAM is
// below the recommendation or free memory is below the minimum, and ok
// otherwise. known=false reports unknown without guessing.
func (m *Model) CheckRAM(totalBytes, availableBytes uint64, known bool) RAMFit {
	fit := RAMFit{
		Model: m.Name, MinGiB: m.MinRAMGiB, RecommendedGiB: m.RecommendedRAMGiB,
		HostTotalGiB:     float64(totalBytes) / float64(1<<30),
		HostAvailableGiB: float64(availableBytes) / float64(1<<30),
		Verdict:          RAMUnknown,
	}
	if !known || totalBytes == 0 {
		return fit
	}
	switch {
	case fit.HostTotalGiB < float64(m.MinRAMGiB):
		fit.Verdict = RAMInsufficient
	case fit.HostTotalGiB < float64(m.RecommendedRAMGiB):
		fit.Verdict = RAMTight
	case availableBytes > 0 && fit.HostAvailableGiB < float64(m.MinRAMGiB):
		fit.Verdict = RAMTight
	default:
		fit.Verdict = RAMOK
	}
	return fit
}

// Describe renders the guidance in one sentence, for example
// "qwen3-4b needs about 4 GiB RAM (8 GiB recommended); you have 16 GiB total, 8 GiB available".
func (f RAMFit) Describe() string {
	name := f.Model
	if name == "" {
		name = "this model"
	}
	base := fmt.Sprintf("%s needs about %d GiB RAM (%d GiB recommended)", name, f.MinGiB, f.RecommendedGiB)
	switch f.Verdict {
	case RAMUnknown:
		return base + "; host memory unknown"
	case RAMInsufficient:
		return fmt.Sprintf("%s; you have %s total (below minimum)", base, FormatGiB(f.HostTotalGiB))
	case RAMTight:
		return fmt.Sprintf("%s; you have %s (%s)", base, f.hostText(), f.verdictNote())
	default:
		return fmt.Sprintf("%s; you have %s", base, f.hostText())
	}
}

func (f RAMFit) hostText() string {
	s := FormatGiB(f.HostTotalGiB) + " total"
	if f.HostAvailableGiB > 0 {
		s += ", " + FormatGiB(f.HostAvailableGiB) + " available"
	}
	return s
}

func (f RAMFit) verdictNote() string {
	if f.Verdict == RAMInsufficient {
		return "below minimum"
	}
	return "tight"
}

// FormatGiB prints a GiB figure with at most one decimal, truncating rather
// than rounding so a figure never displays a threshold it did not reach.
func FormatGiB(v float64) string {
	if v > 0 && v < 0.1 {
		return "<0.1"
	}
	t := math.Floor(v*10) / 10
	if t == math.Trunc(t) {
		return fmt.Sprintf("%.0f", t)
	}
	return fmt.Sprintf("%.1f", t)
}

func (c *Catalog) validate() error {
	if c.Version != 1 {
		return fmt.Errorf("catalog: unsupported version %d", c.Version)
	}
	if c.Default == "" {
		return errors.New("catalog: default is required")
	}
	if len(c.Models) == 0 {
		return errors.New("catalog: no models")
	}
	seen := map[string]bool{}
	for i := range c.Models {
		m := &c.Models[i]
		if err := m.validate(); err != nil {
			return fmt.Errorf("catalog: model %q: %w", m.Name, err)
		}
		if seen[m.Name] {
			return fmt.Errorf("catalog: duplicate model %q", m.Name)
		}
		seen[m.Name] = true
	}
	if !seen[c.Default] {
		return fmt.Errorf("catalog: default model %q is not listed", c.Default)
	}
	return nil
}

func (m *Model) validate() error {
	if err := validName(m.Name); err != nil {
		return err
	}
	if strings.TrimSpace(m.Title) == "" {
		return errors.New("title is required")
	}
	if strings.TrimSpace(m.License) == "" {
		return errors.New("license is required")
	}
	if !hardwareClasses[m.Hardware] {
		return fmt.Errorf("unknown hardware class %q", m.Hardware)
	}
	if m.MinRAMGiB <= 0 {
		return fmt.Errorf("min_ram_gib must be positive, have %d", m.MinRAMGiB)
	}
	if m.RecommendedRAMGiB < m.MinRAMGiB {
		return fmt.Errorf("recommended_ram_gib %d is below min_ram_gib %d", m.RecommendedRAMGiB, m.MinRAMGiB)
	}
	if len(m.Files) == 0 {
		return errors.New("no files")
	}
	primary := 0
	dests := map[string]bool{}
	for j, f := range m.Files {
		if err := f.validate(); err != nil {
			return fmt.Errorf("files[%d]: %w", j, err)
		}
		if dests[f.Dest] {
			return fmt.Errorf("files[%d]: duplicate dest %q", j, f.Dest)
		}
		dests[f.Dest] = true
		if f.Role == RoleWeights || f.Role == RoleDiffusion {
			primary++
		}
	}
	if primary != 1 {
		return fmt.Errorf("want exactly one weights or diffusion file, have %d", primary)
	}
	if err := m.validateMLX(); err != nil {
		return err
	}
	if m.Fixture != nil {
		if err := m.Fixture.validate(); err != nil {
			return fmt.Errorf("fixture: %w", err)
		}
	}
	return nil
}

// validateMLX checks the directory layout of an MLX entry: every file keeps
// its repository name, the weights match model*.safetensors (what the plan
// and graph read) and the config and tokenizer files are present. Other
// hardware classes must not use the MLX-only roles.
func (m *Model) validateMLX() error {
	if m.Hardware != HardwareMLX {
		for j, f := range m.Files {
			if f.Role == RoleConfig || f.Role == RoleTokenizer {
				return fmt.Errorf("files[%d]: role %q is only valid for hardware %q", j, f.Role, HardwareMLX)
			}
		}
		return nil
	}
	have := map[string]bool{}
	repo, revision := "", ""
	for j, f := range m.Files {
		if f.Dest != path.Base(f.Path) {
			return fmt.Errorf("files[%d]: MLX dest %q must equal the repository file name %q", j, f.Dest, path.Base(f.Path))
		}
		if repo == "" {
			repo, revision = f.Repo, f.Revision
		} else if f.Repo != repo || f.Revision != revision {
			return fmt.Errorf("files[%d]: MLX files must come from one repository revision", j)
		}
		switch f.Role {
		case RoleWeights:
			if !strings.HasPrefix(f.Dest, "model") || !strings.HasSuffix(f.Dest, ".safetensors") {
				return fmt.Errorf("files[%d]: MLX weights %q must match model*.safetensors", j, f.Dest)
			}
		case RoleConfig, RoleTokenizer:
		default:
			return fmt.Errorf("files[%d]: role %q is not valid for an MLX directory", j, f.Role)
		}
		have[f.Dest] = true
	}
	for _, name := range mlxRequired {
		if !have[name] {
			return fmt.Errorf("MLX directory is missing %s", name)
		}
	}
	return nil
}

func (f File) validate() error {
	if !roles[f.Role] {
		return fmt.Errorf("unknown role %q", f.Role)
	}
	if err := validRepo(f.Repo); err != nil {
		return err
	}
	if !isLowerHex(f.Revision, 40) {
		return fmt.Errorf("revision %q is not a full lowercase commit", f.Revision)
	}
	if err := validRelPath(f.Path); err != nil {
		return fmt.Errorf("path: %w", err)
	}
	if f.Size <= 0 {
		return fmt.Errorf("size must be positive, have %d", f.Size)
	}
	if !isLowerHex(f.SHA256, 64) {
		return fmt.Errorf("sha256 %q is not lowercase 64-hex", f.SHA256)
	}
	if err := validBaseName(f.Dest); err != nil {
		return fmt.Errorf("dest: %w", err)
	}
	return nil
}

func (f *Fixture) validate() error {
	if err := validRelPath(f.Path); err != nil {
		return err
	}
	if f.Size <= 0 {
		return fmt.Errorf("size must be positive, have %d", f.Size)
	}
	if !isLowerHex(f.SHA256, 64) {
		return fmt.Errorf("sha256 %q is not lowercase 64-hex", f.SHA256)
	}
	return nil
}

func validName(name string) error {
	if name == "" || name == "." || name == ".." {
		return fmt.Errorf("invalid name %q", name)
	}
	if strings.ContainsAny(name, `/\: `) {
		return fmt.Errorf("invalid name %q", name)
	}
	for _, r := range name {
		if !(r >= 'a' && r <= 'z' || r >= '0' && r <= '9' || r == '.' || r == '_' || r == '-') {
			return fmt.Errorf("name %q must be lowercase letters, digits, '.', '_' or '-'", name)
		}
	}
	return nil
}

func validRepo(repo string) error {
	parts := strings.Split(repo, "/")
	if len(parts) != 2 {
		return fmt.Errorf("repo %q is not org/name", repo)
	}
	for _, part := range parts {
		if part == "" || part == "." || part == ".." {
			return fmt.Errorf("repo %q is not org/name", repo)
		}
		for _, r := range part {
			if !(r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' || r == '.' || r == '_' || r == '-') {
				return fmt.Errorf("repo %q has invalid character %q", repo, r)
			}
		}
	}
	return nil
}

// validRelPath accepts a repository- or tree-relative path without empty, "."
// or ".." segments.
func validRelPath(name string) error {
	if name == "" || strings.HasPrefix(name, "/") || strings.ContainsAny(name, "\\:\x00") {
		return fmt.Errorf("invalid relative path %q", name)
	}
	for _, part := range strings.Split(name, "/") {
		if part == "" || part == "." || part == ".." {
			return fmt.Errorf("invalid relative path %q", name)
		}
	}
	return nil
}

func validBaseName(n string) error {
	if n == "" || n == "." || n == ".." || path.Base(n) != n || strings.ContainsAny(n, `/\:`) {
		return fmt.Errorf("invalid file name %q", n)
	}
	return nil
}

func isLowerHex(s string, n int) bool {
	if len(s) != n {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !(c >= '0' && c <= '9' || c >= 'a' && c <= 'f') {
			return false
		}
	}
	return true
}

// VerifyFile checks a local file against a pinned size and digest. It streams
// the file, so a multi-gigabyte checkpoint costs memory only for the hash. The
// error names the local path so doctor and setup can print a remedy.
func VerifyFile(name string, size int64, sha string) error {
	f, err := os.Open(name)
	if err != nil {
		return err
	}
	defer f.Close()
	h := sha256.New()
	n, err := io.Copy(h, io.LimitReader(f, size+1))
	if err != nil {
		return fmt.Errorf("%s: %w", name, err)
	}
	if n != size {
		return fmt.Errorf("%s: size %d, want %d", name, n, size)
	}
	if got := hex.EncodeToString(h.Sum(nil)); got != sha {
		return fmt.Errorf("%s: sha256 %s, want %s", name, got, sha)
	}
	return nil
}
