//go:build mlxspike && (darwin || freebsd || linux || netbsd) && !android

package main

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/testassets"
	"github.com/tingly-dev/tingly-infer/mlx/graph/oracle"
)

// TestOracleExportedGraph is the oracle's self-check. It needs a real MLX
// build, an exported graph store, the model weights and the reference files;
// when any of them is missing it skips instead of failing.
//
//	CGO_ENABLED=0 go test -tags mlxspike ./script/mlxexport/runner -run TestOracle -v
//
// Environment:
//
//	MLX_LIB            libmlxc.so / libmlxc.dylib (required for the test to run)
//	MLX_ORACLE_REFS    reference directory (default ../refs, the committed refs)
//	MLX_ORACLE_STORE   graph store from mlxexport.py (required for the test to run)
//	MLX_ORACLE_MODELS  directory of <slug> model dirs; missing models fall back
//	                   to the HF cache (HF_HUB_CACHE, HF_HOME/hub, ~/.cache/huggingface/hub)
//	MLX_ORACLE_DEVICE  cpu (default) or gpu; must match the exported graphs
//	MLX_ORACLE_SKIP_PERTURB  set to skip the deliberate-failure half
func TestOracleExportedGraph(t *testing.T) {
	lib := testassets.Getenv("MLX_LIB")
	if lib == "" {
		testassets.Skip(t, "MLX_LIB not set: the oracle test needs libmlxc")
	}
	refsDir := env("MLX_ORACLE_REFS", filepath.Join("..", "refs"))
	refFiles, err := filepath.Glob(filepath.Join(refsDir, "*.json"))
	if err != nil || len(refFiles) == 0 {
		t.Skipf("no reference files in %s (run script/mlxexport/oracle.py)", refsDir)
	}
	sort.Strings(refFiles)
	store := os.Getenv("MLX_ORACLE_STORE")
	if store == "" {
		t.Skip("MLX_ORACLE_STORE not set: export graphs with script/mlxexport/mlxexport.py first")
	}
	if _, err := os.Stat(filepath.Join(store, "manifest.json")); err != nil {
		t.Skipf("%s is not a graph store: %v", store, err)
	}
	device := env("MLX_ORACLE_DEVICE", "cpu")

	// MLX keeps its streams per OS thread, and every call below must come
	// from the thread that created the stream.
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	m, err := load(lib)
	if err != nil {
		t.Fatalf("load %s: %v", lib, err)
	}
	t.Logf("mlx %s", m.mlxVersion())

	ran := 0
	for _, refPath := range refFiles {
		ref, err := oracle.Load(refPath)
		if err != nil {
			t.Errorf("%s: %v", refPath, err)
			continue
		}
		modelDir, ok := findModel(ref)
		if !ok {
			t.Logf("skip %s: model %s not local (set MLX_ORACLE_MODELS or HF_HUB_CACHE)", ref.Model, ref.Model)
			continue
		}
		ran++
		checkExact(t, m, store, device, modelDir, ref)
		if os.Getenv("MLX_ORACLE_SKIP_PERTURB") == "" {
			checkPerturbed(t, m, store, device, modelDir, ref)
		}
	}
	if ran == 0 {
		t.Skip("no reference had local model weights; nothing to compare")
	}
}

func checkExact(t *testing.T, m *mlxc, store, device, modelDir string, ref *oracle.Reference) {
	t.Helper()
	gs, err := openGraph(m, store, modelDir, device, len(ref.Prompt)+ref.Steps, ref.VocabSize)
	if err != nil {
		t.Errorf("%s: open graph: %v", ref.Model, err)
		return
	}
	defer gs.Close()
	rep, err := oracle.Run(gs, ref, oracle.Options{})
	if err != nil {
		t.Errorf("%s: %v", ref.Model, err)
		return
	}
	if !rep.OK {
		t.Errorf("%s: exported graph does not match mlx-lm:\n%s", ref.Model, rep)
		return
	}
	// The exported graph is mlx-lm's own traced computation, so this path is
	// expected to be bit-exact; a nonzero diff means the runner or the graph
	// changed, not just a different kernel order.
	if rep.MaxAbsDiff != 0 {
		t.Errorf("%s: exported graph should be exact, max|logit diff| = %g", ref.Model, rep.MaxAbsDiff)
	}
	t.Logf("%s: PASS %s", ref.Model, summary(rep))
}

func checkPerturbed(t *testing.T, m *mlxc, store, device, modelDir string, ref *oracle.Reference) {
	t.Helper()
	gs, err := openGraph(m, store, modelDir, device, len(ref.Prompt)+ref.Steps, ref.VocabSize)
	if err != nil {
		t.Errorf("%s: open perturbed graph: %v", ref.Model, err)
		return
	}
	defer gs.Close()
	gs.perturb = true
	rep, err := oracle.Run(gs, ref, oracle.Options{})
	if err != nil {
		t.Errorf("%s: perturbed run: %v", ref.Model, err)
		return
	}
	if rep.OK {
		t.Errorf("%s: the oracle accepted a deliberately wrong step (offsets shifted by one); it is not detecting errors", ref.Model)
		return
	}
	t.Logf("%s: perturbed graph correctly rejected: %s", ref.Model, summary(rep))
}

func summary(r *oracle.Report) string {
	state := "FAIL"
	if r.OK {
		state = "PASS"
	}
	return fmt.Sprintf("%s (greedy %d/%d, max|diff| %g)", state, r.GreedyMatches, len(r.Steps), r.MaxAbsDiff)
}

// findModel locates the model directory for a reference: an explicit
// MLX_ORACLE_MODELS/<slug> first, then the local HF cache.
func findModel(ref *oracle.Reference) (string, bool) {
	if p := os.Getenv("MLX_ORACLE_MODELS"); p != "" {
		dir := filepath.Join(p, slug(ref.Model))
		if isModelDir(dir) {
			return dir, true
		}
	}
	if dir, ok := localModelDir(ref.Model, ref.Revision); ok {
		return dir, true
	}
	if isModelDir(ref.Model) {
		return ref.Model, true
	}
	return "", false
}

func isModelDir(dir string) bool {
	if _, err := os.Stat(filepath.Join(dir, "config.json")); err != nil {
		return false
	}
	shards, _ := filepath.Glob(filepath.Join(dir, "model*.safetensors"))
	return len(shards) > 0
}

func localModelDir(repo, revision string) (string, bool) {
	var roots []string
	if v := os.Getenv("HF_HUB_CACHE"); v != "" {
		roots = append(roots, v)
	}
	if v := os.Getenv("HF_HOME"); v != "" {
		roots = append(roots, filepath.Join(v, "hub"))
	}
	if home, err := os.UserHomeDir(); err == nil {
		roots = append(roots, filepath.Join(home, ".cache", "huggingface", "hub"))
	}
	base := "models--" + strings.ReplaceAll(repo, "/", "--")
	for _, root := range roots {
		// The reference records the exact commit; using another cached
		// snapshot would compare it against different weights.
		if revision != "" {
			if snap := filepath.Join(root, base, "snapshots", revision); isModelDir(snap) {
				return snap, true
			}
			continue
		}
		snaps, _ := filepath.Glob(filepath.Join(root, base, "snapshots", "*"))
		sort.Sort(sort.Reverse(sort.StringSlice(snaps)))
		for _, snap := range snaps {
			if isModelDir(snap) {
				return snap, true
			}
		}
	}
	return "", false
}

func slug(s string) string {
	var b strings.Builder
	for _, c := range strings.ReplaceAll(s, "/", "--") {
		if c == '.' || c == '_' || c == '-' || ('0' <= c && c <= '9') || ('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z') {
			b.WriteRune(c)
		} else {
			b.WriteByte('_')
		}
	}
	return b.String()
}

func env(k, def string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return def
}
