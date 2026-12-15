// Package mlxgraph reads the graph store written by script/mlxexport: a
// manifest.json plus exported MLX step graphs (.mlxfn) that hold no weights.
// It matches a model directory (config.json and safetensors headers) to a
// graph and verifies file digests. It does not load MLX; the runtime side
// (mlx-c via purego) is a later phase, see .design/mlx.md.
package mlxgraph

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"sort"
)

// Format is the manifest and step-signature version this package reads.
const Format = 1

// Manifest is manifest.json of a graph store.
type Manifest struct {
	Format int               `json:"format"`
	Graphs map[string]*Graph `json:"graphs"`
	Models map[string]Model  `json:"models"`
}

// Model records which key an exported source model resolved to.
type Model struct {
	Key      string `json:"key"`
	Revision string `json:"revision"`
	Source   string `json:"source"`
}

// Graph is one graph key: every model with the same architecture, model
// arguments, quantization, parameter signature, cache kind, MLX version and
// device shares it.
type Graph struct {
	Key          string  `json:"key"`
	Format       int     `json:"format"`
	Arch         string  `json:"arch"`
	ModelType    string  `json:"model_type"`
	MLX          string  `json:"mlx"`
	MLXLM        string  `json:"mlx_lm"`
	Device       string  `json:"device"`
	Cache        string  `json:"cache"`
	ParamsDigest string  `json:"params_digest"`
	Matches      []Match `json:"matches"`
	KVDType      string  `json:"kv_dtype"`
	Layers       []Layer `json:"layers"`
	Params       []Param `json:"params"`
	Files        []File  `json:"files"`
	store        string  // directory of the manifest
}

// Match is one config.json spelling that maps to the graph: the fields the
// model arguments read. A config must set every Config field to the same
// value; a Defaults field may be omitted or set to its default.
type Match struct {
	ModelType    string         `json:"model_type"`
	Config       map[string]any `json:"config"`
	Defaults     map[string]any `json:"defaults"`
	Quantization any            `json:"quantization"`
}

// Layer is the K/V geometry of one attention layer; the graph's buffers are
// [1, KVHeads, Cap, KDim] and [1, KVHeads, Cap, VDim].
type Layer struct {
	KVHeads int `json:"kv_heads"`
	KDim    int `json:"k_dim"`
	VDim    int `json:"v_dim"`
}

// Param is one weight input of the graph: name, MLX dtype and shape.
type Param struct {
	Name  string
	DType string
	Shape []int
}

// UnmarshalJSON reads the compact [name, dtype, shape] form.
func (p *Param) UnmarshalJSON(b []byte) error {
	var raw [3]json.RawMessage
	if err := json.Unmarshal(b, &raw); err != nil {
		return err
	}
	if err := json.Unmarshal(raw[0], &p.Name); err != nil {
		return err
	}
	if err := json.Unmarshal(raw[1], &p.DType); err != nil {
		return err
	}
	return json.Unmarshal(raw[2], &p.Shape)
}

// File is one exported graph: a decode trace (L=1) and a prefill-chunk
// trace for one KV capacity.
type File struct {
	Cap           int     `json:"cap"`
	Chunks        []int   `json:"chunks"`
	Path          string  `json:"path"`
	SHA256        string  `json:"sha256"`
	Bytes         int64   `json:"bytes"`
	ExportSeconds float64 `json:"export_seconds"`
}

// Runtime describes the MLX build that will run the graph.
type Runtime struct {
	MLX    string // mlx_version(), must equal the exporter's MLX version
	Device string // "cpu" or "gpu"
}

// Load reads dir/manifest.json.
func Load(dir string) (*Manifest, error) {
	b, err := os.ReadFile(filepath.Join(dir, "manifest.json"))
	if err != nil {
		return nil, err
	}
	var m Manifest
	if err := json.Unmarshal(b, &m); err != nil {
		return nil, fmt.Errorf("manifest: %w", err)
	}
	if m.Format != Format {
		return nil, fmt.Errorf("manifest format %d, want %d", m.Format, Format)
	}
	for k, g := range m.Graphs {
		if g.Key != k {
			return nil, fmt.Errorf("manifest: graph %q has key %q", k, g.Key)
		}
		g.store = dir
	}
	return &m, nil
}

// ErrNoGraph means no graph in the store fits the model and runtime.
var ErrNoGraph = errors.New("mlxgraph: no matching graph")

// Find returns the graph for the model in modelDir: its config.json must
// agree with the graph's match fields, its safetensors headers must equal the
// graph's parameter signature, and the graph must target rt.
func (m *Manifest) Find(modelDir string, rt Runtime) (*Graph, error) {
	cfg, err := readConfig(modelDir)
	if err != nil {
		return nil, err
	}
	keys := make([]string, 0, len(m.Graphs))
	for k := range m.Graphs {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var reasons []error
	var tensors map[string]Tensor // read once, only if a graph gets that far
	for _, k := range keys {
		g := m.Graphs[k]
		if !g.hasModelType(cfg["model_type"]) {
			continue // a different architecture; not worth reporting
		}
		if err := g.MatchConfig(cfg); err != nil {
			reasons = append(reasons, fmt.Errorf("%s: %w", k, err))
			continue
		}
		if err := g.MatchRuntime(rt); err != nil {
			reasons = append(reasons, fmt.Errorf("%s: %w", k, err))
			continue
		}
		if tensors == nil {
			if tensors, err = ReadTensors(modelDir); err != nil {
				return nil, err
			}
		}
		if err := g.MatchParams(tensors); err != nil {
			reasons = append(reasons, fmt.Errorf("%s: %w", k, err))
			continue
		}
		return g, nil
	}
	return nil, errors.Join(append([]error{ErrNoGraph}, reasons...)...)
}

func readConfig(modelDir string) (map[string]any, error) {
	b, err := os.ReadFile(filepath.Join(modelDir, "config.json"))
	if err != nil {
		return nil, err
	}
	var cfg map[string]any
	if err := json.Unmarshal(b, &cfg); err != nil {
		return nil, fmt.Errorf("config.json: %w", err)
	}
	return cfg, nil
}

func (g *Graph) hasModelType(t any) bool {
	for _, m := range g.Matches {
		if t == m.ModelType {
			return true
		}
	}
	return false
}

// MatchConfig accepts the config if any recorded spelling matches. Only the
// fields the model arguments read count, so transformers_version, eos ids,
// quantization_config and the like do not; numbers compare by value, so
// 1e-05 equals 0.00001.
func (g *Graph) MatchConfig(cfg map[string]any) error {
	if len(g.Matches) == 0 {
		return errors.New("graph has no match fields")
	}
	var first error
	for _, m := range g.Matches {
		err := m.check(cfg)
		if err == nil {
			return nil
		}
		if first == nil {
			first = err
		}
	}
	return first
}

func (m Match) check(cfg map[string]any) error {
	if cfg["model_type"] != m.ModelType {
		return fmt.Errorf("model_type %v, graph has %q", cfg["model_type"], m.ModelType)
	}
	for k, want := range m.Config {
		got, ok := cfg[k]
		if !ok || !reflect.DeepEqual(got, want) {
			return fmt.Errorf("config %s = %v, graph has %v", k, got, want)
		}
	}
	for k, def := range m.Defaults {
		if got, ok := cfg[k]; ok && !reflect.DeepEqual(got, def) {
			return fmt.Errorf("config %s = %v, graph was exported with the default %v", k, got, def)
		}
	}
	if !reflect.DeepEqual(cfg["quantization"], m.Quantization) {
		return fmt.Errorf("quantization %v, graph has %v", cfg["quantization"], m.Quantization)
	}
	return nil
}

// MatchRuntime rejects graphs exported by another MLX version (the .mlxfn
// format is not stable and the file's version string is not checked on
// import) or for another device (primitives keep the device they were traced
// on, and fused kernels are chosen at trace time).
func (g *Graph) MatchRuntime(rt Runtime) error {
	if g.Format != Format {
		return fmt.Errorf("graph format %d, want %d", g.Format, Format)
	}
	if g.MLX != rt.MLX {
		return fmt.Errorf("exported with MLX %s, runtime is %s", g.MLX, rt.MLX)
	}
	if g.Device != rt.Device {
		return fmt.Errorf("exported for %s, runtime device is %s", g.Device, rt.Device)
	}
	return nil
}

// MatchParams requires every graph input to exist in the checkpoint with the
// same dtype and shape. Extra checkpoint tensors are allowed and not passed.
func (g *Graph) MatchParams(tensors map[string]Tensor) error {
	for _, p := range g.Params {
		t, ok := tensors[p.Name]
		if !ok {
			return fmt.Errorf("checkpoint lacks %s", p.Name)
		}
		if t.DType != p.DType || !slices.Equal(t.Shape, p.Shape) {
			return fmt.Errorf("%s is %s%v, graph wants %s%v", p.Name, t.DType, t.Shape, p.DType, p.Shape)
		}
	}
	return nil
}

// File returns the graph file for the smallest capacity >= need.
func (g *Graph) File(need int) (File, error) {
	best := -1
	for i, f := range g.Files {
		if f.Cap >= need && (best < 0 || f.Cap < g.Files[best].Cap) {
			best = i
		}
	}
	if best < 0 {
		return File{}, fmt.Errorf("no graph file with capacity >= %d", need)
	}
	return g.Files[best], nil
}

// Open verifies the file's SHA-256 and returns its absolute path.
func (g *Graph) Open(f File) (string, error) {
	path := filepath.Join(g.store, filepath.FromSlash(f.Path))
	r, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer r.Close()
	h := sha256.New()
	if _, err := io.Copy(h, r); err != nil {
		return "", err
	}
	if got := hex.EncodeToString(h.Sum(nil)); got != f.SHA256 {
		return "", fmt.Errorf("%s: sha256 %s, manifest has %s", f.Path, got, f.SHA256)
	}
	return path, nil
}
