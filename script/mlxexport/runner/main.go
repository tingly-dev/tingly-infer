//go:build mlxspike && (darwin || freebsd || linux || netbsd) && !android

// Command runner is the Go half of the script/mlxexport parity and oracle
// tests (spike, not shipped). It finds the graph for a model in a graph store
// via internal/backend/mlxgraph (config match, safetensors header match, MLX
// version and device, SHA-256), loads the model's own safetensors shards
// directly, and runs chunked prefill plus greedy decode through mlx-c from Go
// (CGO_ENABLED=0, purego).
//
// Parity mode compares against reference.py's .npy logits:
//
//	CGO_ENABLED=0 go run -tags mlxspike ./script/mlxexport/runner \
//	  -lib libmlxc.so -store <graph store> -model <model dir> -ref <ref dir>
//
// Oracle mode compares against a compact mlx-lm reference from oracle.py and
// exits non-zero on mismatch:
//
//	... -oracle <ref.json> [-perturb] [-tol 5e-2]
//
// ... -tokenize "text"   # print goinfer token ids for a prompt and exit
package main

import (
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/backend/mlxgraph/oracle"
	"github.com/townsendmerino/goinfer/tokenizer"
)

func die(f string, a ...any) {
	fmt.Fprintf(os.Stderr, f+"\n", a...)
	os.Exit(1)
}

type ref struct {
	Prompt    []int32 `json:"prompt"`
	RefTokens []int   `json:"ref_tokens"`
}

// readNpyF32 reads a little-endian float32 C-order .npy file (version 1.0).
func readNpyF32(path string) ([]float32, []int) {
	b, err := os.ReadFile(path)
	if err != nil {
		die("%v", err)
	}
	if len(b) < 10 || string(b[1:6]) != "NUMPY" || b[6] != 1 {
		die("%s: not a v1 .npy", path)
	}
	hl := int(binary.LittleEndian.Uint16(b[8:10]))
	hdr := string(b[10 : 10+hl])
	if !strings.Contains(hdr, "'<f4'") || strings.Contains(hdr, "'fortran_order': True") {
		die("%s: want C-order <f4, got %s", path, hdr)
	}
	var shape []int
	for _, f := range strings.Split(hdr[strings.Index(hdr, "(")+1:strings.Index(hdr, ")")], ",") {
		if f = strings.TrimSpace(f); f != "" {
			var n int
			fmt.Sscan(f, &n)
			shape = append(shape, n)
		}
	}
	raw := b[10+hl:]
	out := make([]float32, len(raw)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
	}
	return out, shape
}

func main() {
	defer func() {
		if r := recover(); r != nil {
			fmt.Fprintln(os.Stderr, r)
			os.Exit(1)
		}
	}()
	lib := flag.String("lib", "", "libmlxc.so / libmlxc.dylib")
	store := flag.String("store", "", "graph store written by mlxexport.py")
	modelDir := flag.String("model", "", "model directory (config.json + safetensors)")
	refDir := flag.String("ref", "", "directory with reference.py output (parity mode)")
	oracleRef := flag.String("oracle", "", "oracle.py reference file (oracle mode)")
	perturb := flag.Bool("perturb", false, "oracle mode: shift position offsets by one (wrong RoPE/mask)")
	tol := flag.Float64("tol", 0, "oracle mode: absolute logit tolerance (0: the reference's)")
	device := flag.String("device", "cpu", "cpu or gpu: must match the device the graph was exported for")
	tokenize := flag.String("tokenize", "", "print the goinfer token ids of this text and exit")
	flag.Parse()

	if *tokenize != "" {
		tk, err := tokenizer.Load(*modelDir)
		if err != nil {
			die("tokenizer: %v", err)
		}
		ids, err := tk.Encode(*tokenize, false)
		if err != nil {
			die("encode: %v", err)
		}
		s := make([]string, len(ids))
		for i, id := range ids {
			s[i] = fmt.Sprint(id)
		}
		fmt.Println(strings.Join(s, ","))
		return
	}
	if *lib == "" {
		die("-lib is required")
	}
	if *store == "" || *modelDir == "" {
		die("-store and -model are required")
	}

	m, err := load(*lib)
	if err != nil {
		die("load: %v", err)
	}

	if *oracleRef != "" {
		runOracle(m, *oracleRef, *store, *modelDir, *device, *perturb, *tol)
		return
	}
	runParity(m, *refDir, *store, *modelDir, *device)
}

// runOracle compares the exported graph with a compact mlx-lm reference.
func runOracle(m *mlxc, refPath, store, modelDir, device string, perturb bool, tol float64) {
	r, err := oracle.Load(refPath)
	if err != nil {
		die("%v", err)
	}
	gs, err := openGraph(m, store, modelDir, device, len(r.Prompt)+r.Steps, r.VocabSize)
	if err != nil {
		die("%v", err)
	}
	defer gs.Close()
	gs.perturb = perturb
	if perturb {
		fmt.Fprintln(os.Stderr, "perturbing: every position offset is shifted by one")
	}
	rep, err := oracle.Run(gs, r, oracle.Options{Tolerance: tol})
	if err != nil {
		die("%v", err)
	}
	fmt.Print(rep)
	if !rep.OK {
		os.Exit(1)
	}
}

// runParity is the older, direct comparison against reference.py's full-logit
// .npy, kept for the script/mlxexport/parity.sh flow.
func runParity(m *mlxc, refDir, store, modelDir, device string) {
	if refDir == "" {
		die("-ref (parity mode) or -oracle (oracle mode) is required")
	}
	var r ref
	rb, err := os.ReadFile(filepath.Join(refDir, "ref.json"))
	if err != nil {
		die("%v", err)
	}
	if err := json.Unmarshal(rb, &r); err != nil {
		die("%v", err)
	}
	refLogits, refShape := readNpyF32(filepath.Join(refDir, "ref_logits.npy"))
	vocab, steps := refShape[1], refShape[0]-1

	t0 := time.Now()
	gs, err := openGraph(m, store, modelDir, device, len(r.Prompt)+steps, vocab)
	if err != nil {
		die("%v", err)
	}
	defer gs.Close()
	fmt.Printf("graph %s (%s, mlx %s, %s) cap %d chunks %v: %s\n",
		gs.g.Key, gs.g.Arch, gs.g.MLX, gs.g.Device, gs.file.Cap, gs.file.Chunks, gs.file.Path)
	fmt.Printf("matched, verified, imported and loaded weights in %v\n", time.Since(t0).Round(time.Millisecond))

	var maxDiff float64
	var got []int
	compare := func(i int, l []float32) {
		for j, v := range l {
			maxDiff = max(maxDiff, math.Abs(float64(v-refLogits[i*vocab+j])))
		}
		best := 0
		for j, v := range l {
			if v > l[best] {
				best = j
			}
		}
		got = append(got, best)
	}

	t1 := time.Now()
	logits, err := gs.Prefill(r.Prompt)
	if err != nil {
		die("prefill: %v", err)
	}
	prefill := time.Since(t1)
	compare(0, logits)
	t2 := time.Now()
	for i := 0; i < steps; i++ {
		if logits, err = gs.Step(int32(got[len(got)-1])); err != nil {
			die("step %d: %v", i, err)
		}
		compare(i+1, logits)
	}
	decode := time.Since(t2)

	same := len(got) == len(r.RefTokens)
	for i := range got {
		same = same && got[i] == r.RefTokens[i]
	}
	var active, peak uintptr
	m.getActive(&active)
	m.getPeak(&peak)
	fmt.Printf("prefill %d tokens: %v; decode %d steps: %v (%.0f ms/step); mlx active %.0f MB peak %.0f MB\n",
		len(r.Prompt), prefill.Round(time.Millisecond), steps, decode.Round(time.Millisecond),
		float64(decode.Milliseconds())/float64(max(steps, 1)), float64(active)/1e6, float64(peak)/1e6)
	fmt.Printf("max |logit - python mlx-lm| over %d positions: %g\n", len(got), maxDiff)
	fmt.Printf("greedy tokens identical to python: %v %v\n", same, got)
	if !same {
		os.Exit(2)
	}
}
