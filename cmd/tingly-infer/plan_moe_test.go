package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"

	planner "github.com/tingly-dev/tingly-infer/internal/placement"
)

// Sizes of the MoE plan fixture, a Qwen3-30B-A3B-like f16 tensor table:
// 48 blocks of 16 MiB attention (plus a norm) and 3 x 112 MiB routed experts, 288 MiB
// token embeddings and output layer: 17.3 GiB, too big for an 8 GiB card
// unless the experts stay on the host.
const (
	moeBlocks      = 48
	moeAttnElems   = 8 << 20
	moeExpertElems = 56 << 20
	moeEmbdElems   = 144 << 20
	moeExpertBytes = moeBlocks * 3 * moeExpertElems * 2
)

// planMoE writes a sparse GGUF header with that tensor table and the
// geometry plan needs (expert_count 128, expert_used_count 8).
func planMoE(t *testing.T) string {
	t.Helper()
	var b bytes.Buffer
	write := func(v any) {
		if err := binary.Write(&b, binary.LittleEndian, v); err != nil {
			t.Fatal(err)
		}
	}
	str := func(s string) { write(uint64(len(s))); b.WriteString(s) }
	type tensor struct {
		name string
		n    uint64
		dims []uint64
	}
	tensors := []tensor{{"token_embd.weight", moeEmbdElems, []uint64{2048, moeEmbdElems / 2048}}}
	for i := range moeBlocks {
		blk := "blk." + strconv.Itoa(i)
		tensors = append(tensors, tensor{blk + ".attn_norm.weight", 2048, nil}, tensor{blk + ".attn_q.weight", moeAttnElems, nil},
			tensor{blk + ".ffn_gate_exps.weight", moeExpertElems, nil}, tensor{blk + ".ffn_up_exps.weight", moeExpertElems, nil}, tensor{blk + ".ffn_down_exps.weight", moeExpertElems, nil})
	}
	tensors = append(tensors, tensor{"output.weight", moeEmbdElems, nil})
	ints := []struct {
		key string
		n   uint32
	}{
		{"qwen3moe.context_length", 32768},
		{"qwen3moe.block_count", moeBlocks},
		{"qwen3moe.attention.head_count", 32},
		{"qwen3moe.attention.head_count_kv", 4},
		{"qwen3moe.attention.key_length", 128},
		{"qwen3moe.attention.value_length", 128},
		{"qwen3moe.embedding_length", 2048},
		{"qwen3moe.expert_count", 128},
		{"qwen3moe.expert_used_count", 8},
		{"general.file_type", 1}, // F16
	}
	b.WriteString("GGUF")
	write(uint32(3))
	write(uint64(len(tensors)))
	write(uint64(2 + len(ints)))
	for _, kv := range [][2]string{{"general.name", "Qwen3-30B-A3B-like"}, {"general.architecture", "qwen3moe"}} {
		str(kv[0])
		write(uint32(8))
		str(kv[1])
	}
	for _, kv := range ints {
		str(kv.key)
		write(uint32(4))
		write(kv.n)
	}
	var off uint64
	for _, tn := range tensors {
		str(tn.name)
		dims := tn.dims
		if dims == nil {
			dims = []uint64{tn.n}
		}
		write(uint32(len(dims)))
		for _, d := range dims {
			write(d)
		}
		write(uint32(1)) // f16
		write(off)
		off += tn.n * 2
	}
	for b.Len()%32 != 0 {
		b.WriteByte(0)
	}
	header := int64(b.Len())
	path := filepath.Join(t.TempDir(), "qwen3-30b-a3b-like-f16.gguf")
	if err := os.WriteFile(path, b.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(path, header+int64(off)); err != nil {
		t.Fatal(err)
	}
	return path
}

func planJSON(t *testing.T, args ...string) planResult {
	t.Helper()
	out, err := runPlanString(t, append(args, "-json")...)
	if err != nil {
		t.Fatal(out, err)
	}
	var res planResult
	if err := json.Unmarshal([]byte(out), &res); err != nil {
		t.Fatal(out, err)
	}
	return res
}

// TestPlanHostExperts: the per-device rows and the fit leave out experts
// kept in host memory, whether the expert tier chose them or -cpu-experts
// asked, and placement.host_mib reports them (and a host KV). Regression:
// only c.WeightBytes was corrected, the rows still held the whole model and
// the summary said "does not fit".
func TestPlanHostExperts(t *testing.T) {
	path := planMoE(t)
	experts := uint64(moeExpertBytes)
	check := func(name string, res planResult, wantHost, maxWeights uint64) {
		t.Helper()
		p := res.Placement
		if p == nil || len(res.Devices) != 1 {
			t.Fatalf("%s: placement %+v devices %+v", name, p, res.Devices)
		}
		d := res.Devices[0]
		if d.WeightsBytes > maxWeights || !res.Summary.Fits || d.TotalMiB > d.BudgetMiB {
			t.Fatalf("%s: device %+v summary %+v", name, d, res.Summary)
		}
		if p.HostMiB < wantHost>>20 {
			t.Fatalf("%s: host_mib %d, want at least %d", name, p.HostMiB, wantHost>>20)
		}
	}
	// The expert tier: every expert block on the host on the 8 GiB card.
	tier := planJSON(t, "-model", path, "-vdevice", "rtx4060-8g-32g", "-offload-layers", "-1", "-context", "8192")
	if tier.Placement == nil || tier.Placement.Level != planner.LevelOffload || tier.Placement.CPUExperts == 0 {
		t.Fatalf("placement %+v", tier.Placement)
	}
	moved := experts * uint64(tier.Placement.CPUExperts) / moeBlocks
	check("tier", tier, moved, 17<<30-moved+1<<20)
	// Explicit -cpu-experts -1 fits one device and still reports the host.
	explicit := planJSON(t, "-model", path, "-vdevice", "rtx4060-8g-32g", "-offload-layers", "-1", "-context", "8192", "-cpu-experts", "-1")
	check("explicit", explicit, experts, 2<<30)
	if !strings.Contains(explicit.Recommendation, "routed experts of every block") {
		t.Fatal(explicit.Recommendation)
	}
	// A host KV adds the KV to host_mib.
	kv := planJSON(t, "-model", path, "-vdevice", "rtx4060-8g-32g", "-offload-layers", "-1", "-context", "8192", "-cpu-experts", "-1", "-kv-placement", "host")
	check("kv", kv, experts+8192*98304, 2<<30)
	if kv.Placement.HostMiB <= explicit.Placement.HostMiB || kv.Devices[0].KVBytes != 0 {
		t.Fatalf("host KV: host_mib %d vs %d, device KV %d", kv.Placement.HostMiB, explicit.Placement.HostMiB, kv.Devices[0].KVBytes)
	}
}

// TestVDevicePredictFit: predict sizes the placement like serving does and
// says when it does not fit; -cpu-experts and -kv-placement reach the cost
// model. Regression: predict gave a speed for any placement, fit or not,
// and had no expert or KV placement flags.
func TestVDevicePredictFit(t *testing.T) {
	path := planMoE(t)
	run := func(args ...string) string {
		t.Helper()
		var out bytes.Buffer
		if err := runVDevice(append([]string{"predict", "rtx4060-8g-32g", "-model", path, "-context", "8192"}, args...), &out); err != nil {
			t.Fatal(out.String(), err)
		}
		return out.String()
	}
	all := run()
	if !strings.Contains(all, "NO (context 8192)") || !strings.Contains(all, " needs ") {
		t.Fatalf("whole model on an 8 GiB card:\n%s", all)
	}
	tier := run("-cpu-experts", "-1")
	if !strings.Contains(tier, "yes (context 8192)") || !strings.Contains(tier, "host experts") {
		t.Fatalf("experts on the host:\n%s", tier)
	}
	var two bytes.Buffer
	if err := runVDevice([]string{"predict", "2x-rtx4090-pcie4", "-model", path, "-devices", "CUDA0,CUDA1", "-split", "3,1"}, &two); err != nil || !strings.Contains(two.String(), "yes (context") {
		t.Fatalf("two cards, 3:1:\n%s %v", two.String(), err)
	}
	// Row split is SYCL-only: on CUDA predict reports the layer fallback and
	// says why instead of modelling a row split llama.cpp cannot run.
	var row bytes.Buffer
	if err := runVDevice([]string{"predict", "2x-rtx4090-pcie4", "-model", path, "-devices", "CUDA0,CUDA1", "-split", "1,1", "-split-mode", "row"}, &row); err != nil {
		t.Fatal(row.String(), err)
	}
	if !strings.Contains(row.String(), "(layer split)") || !strings.Contains(row.String(), "row split is not available on these devices; llama.cpp splits layer") {
		t.Fatalf("row on CUDA:\n%s", row.String())
	}
	kv := run("-cpu-experts", "-1", "-kv-placement", "host")
	if !regexp.MustCompile(`(?m)^kv +host`).MatchString(kv) || !strings.Contains(kv, "yes (context 8192)") {
		t.Fatalf("host KV:\n%s", kv)
	}
}

// TestPlanHostMemoryOnCPUProfile: a CPU-only simulated machine plans for
// the host and checks its RAM. Regression: plan treated cpu-laptop-16g as a
// theoretical device of unknown size and said the 17 GiB model fits.
func TestPlanHostMemoryOnCPUProfile(t *testing.T) {
	path := planMoE(t)
	out, err := runPlanString(t, "-model", path, "-vdevice", "cpu-laptop-16g", "-context", "2048", "-json")
	if err == nil {
		t.Fatalf("plan accepted a model larger than the host:\n%s", out)
	}
	var res planResult
	if jerr := json.Unmarshal([]byte(out), &res); jerr != nil {
		t.Fatal(out, jerr)
	}
	s := res.Summary
	if s.Fits || s.LimitedBy != "host memory" || s.HostMiB < 17<<10 || s.HostAvailableMiB != 12<<10 || len(res.Devices) != 0 || res.Request.OffloadLayers != 0 {
		t.Fatalf("summary %+v devices %d request %+v", s, len(res.Devices), res.Request)
	}
	if !strings.Contains(res.Recommendation, "host memory") {
		t.Fatal(res.Recommendation)
	}
	// A small model fits the same host.
	small := planQwen(t)
	if ok := planJSON(t, "-model", small, "-vdevice", "cpu-laptop-16g"); !ok.Summary.Fits || ok.Summary.HostMiB == 0 {
		t.Fatalf("%+v", ok.Summary)
	}
	// On a machine with a card the host share is checked too: the expert
	// tier keeps most experts on the 32 GB host, which holds them.
	tier := planJSON(t, "-model", path, "-vdevice", "rtx4060-8g-32g", "-context", "8192")
	if !tier.Summary.Fits || tier.Summary.HostMiB < 8<<10 || tier.Summary.HostAvailableMiB == 0 {
		t.Fatalf("%+v", tier.Summary)
	}
}
