package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer"
	planner "github.com/tingly-dev/tingly-infer/internal/placement"
)

// planQwen writes a Qwen2.5-0.5B-shaped GGUF header and pads the file to the
// real checkpoint size. The padding is sparse and Describe reads only the
// bounded header, so the estimate sees the real weight footprint without
// writing or hashing 644 MiB.
func planQwen(t *testing.T) string {
	t.Helper()
	path := planFixture(t, 32768)
	if err := os.Truncate(path, 675710816); err != nil {
		t.Fatal(err)
	}
	return path
}

func planFixture(t *testing.T, contextLength uint32) string {
	t.Helper()
	var b bytes.Buffer
	write := func(v any) {
		if err := binary.Write(&b, binary.LittleEndian, v); err != nil {
			t.Fatal(err)
		}
	}
	str := func(s string) { write(uint64(len(s))); b.WriteString(s) }
	b.WriteString("GGUF")
	write(uint32(3))
	write(uint64(2))  // tensors
	write(uint64(11)) // metadata
	for _, kv := range [][2]string{{"general.name", "Qwen2.5-0.5B-Instruct"}, {"general.architecture", "qwen2"}} {
		str(kv[0])
		write(uint32(8))
		str(kv[1])
	}
	for _, kv := range []struct {
		key string
		n   uint32
	}{
		{"qwen2.context_length", contextLength},
		{"qwen2.block_count", 24},
		{"qwen2.attention.head_count", 14},
		{"qwen2.attention.head_count_kv", 2},
		{"qwen2.attention.key_length", 64},
		{"qwen2.attention.value_length", 64},
		{"qwen2.embedding_length", 896},
		{"general.file_type", 7}, // Q8_0
		{"split.count", 1},
	} {
		str(kv.key)
		write(uint32(4))
		write(kv.n)
	}
	str("token_embd.weight")
	write(uint32(2))
	write(uint64(896))
	write(uint64(151936))
	write(uint32(0))
	write(uint64(0))
	str("blk.0.attn_norm.weight")
	write(uint32(1))
	write(uint64(896))
	write(uint32(0))
	write(uint64(0))
	data := append(b.Bytes(), make([]byte, 32)...)
	path := filepath.Join(t.TempDir(), "qwen2.5-0.5b-instruct-q8_0.gguf")
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	return path
}

func runPlanString(t *testing.T, args ...string) (string, error) {
	t.Helper()
	var out bytes.Buffer
	err := runPlan(args, &out)
	return out.String(), err
}

func TestPlanGoldenText(t *testing.T) {
	path := planQwen(t)
	out, err := runPlanString(t, "-model", path, "-context", "512", "-parallel", "1", "-kv-type", "f16", "-reserve-mib", "8192")
	if err != nil {
		t.Fatal(err)
	}
	// Golden output for the shipped Qwen2.5-0.5B Q8_0 shape. KV = 12288 B per
	// token, a 6 MiB slot, one 256 MiB workspace, and 16 contexts by the
	// 8192-position budget.
	for _, want := range []string{
		"plan: text model Qwen2.5-0.5B-Instruct",
		"architecture qwen2, quantization Q8_0, weights 644.4 MiB (675710816 B)",
		"request context=512 parallel=1 sessions=0 prefix-slots=0 kv=f16 offload-layers=-1 replicas=1 devices=1",
		"device device0 (theoretical, budget 8192 MiB, reserve-mib):",
		"weights 675710816 B | projector 0 B | adapters 0 B",
		"KV 12288 B/token, 6291456 B/slot x 1 context = 6291456 B",
		"workspace 256.0 MiB | total 907 MiB",
		"max contexts 16 (limited by token positions)",
		"summary: 1 context requested, 16 fit; token positions",
		"recommendation: fits 1 context per replica; headroom for 15 (token positions, 907.0 MiB per context)",
		"estimates are theoretical: no native library or device was queried",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("missing %q in:\n%s", want, out)
		}
	}
}

func TestPlanGoldenKVTypes(t *testing.T) {
	path := planQwen(t)
	for _, tc := range []struct {
		name               string
		context, parallel  string
		kv                 string
		perToken, slot     string
		totalMiB           string
		maxSlots           string
		requested, limited string
	}{
		{"2048 q8_0 x2", "2048", "2", "q8_0", "6528", "13369344", "1183", "4", "2", "token positions"},
		{"8192 q4_0", "8192", "1", "q4_0", "3456", "28311552", "928", "1", "1", "token positions"},
		{"512 f16", "512", "1", "f16", "12288", "6291456", "907", "16", "1", "token positions"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			out, err := runPlanString(t, "-model", path, "-context", tc.context, "-parallel", tc.parallel,
				"-kv-type", tc.kv, "-reserve-mib", "8192", "-json")
			if err != nil {
				t.Fatal(err)
			}
			var res planResult
			if err := json.Unmarshal([]byte(out), &res); err != nil {
				t.Fatal(err, out)
			}
			d := res.Devices[0]
			if res.Kind != "text" || res.Model.Blocks != 24 || res.Model.FileBytes != 675710816 ||
				res.Request.KVType != tc.kv || d.KVBytesPerToken != mustUint(t, tc.perToken) ||
				d.KVBytesPerSlot != mustUint(t, tc.slot) || d.TotalMiB != mustUint(t, tc.totalMiB) ||
				d.MaxSlots != mustInt(t, tc.maxSlots) || res.Summary.Requested != mustInt(t, tc.requested) ||
				res.Summary.Maximum != mustInt(t, tc.maxSlots) || !res.Summary.Fits || res.Summary.LimitedBy != tc.limited {
				t.Fatalf("result = %+v", res)
			}
			if res.Schema != planSchema || res.Command != "plan" {
				t.Fatalf("schema = %d/%q", res.Schema, res.Command)
			}
		})
	}
}

func mustUint(t *testing.T, s string) uint64 {
	t.Helper()
	v, err := strconv.ParseUint(s, 10, 64)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

func mustInt(t *testing.T, s string) int {
	t.Helper()
	v, err := strconv.Atoi(s)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

func TestPlanImpossibleConfiguration(t *testing.T) {
	path := planQwen(t)
	out, err := runPlanString(t, "-model", path, "-context", "8192", "-parallel", "4", "-reserve-mib", "8192")
	var status exitStatus
	if !errors.As(err, &status) || int(status) != 1 {
		t.Fatalf("error = %v, want exit status 1", err)
	}
	if !strings.Contains(out, "plan: infeasible: per-model capacity 32768 exceeds 8192 token positions") {
		t.Fatalf("output:\n%s", out)
	}
	if strings.Contains(out, "device device0") {
		t.Fatalf("infeasible plan still printed a device:\n%s", out)
	}

	out, err = runPlanString(t, "-model", path, "-context", "8192", "-parallel", "4", "-reserve-mib", "8192", "-json")
	if !errors.As(err, &status) || int(status) != 1 {
		t.Fatalf("error = %v", err)
	}
	var res planResult
	if err := json.Unmarshal([]byte(out), &res); err != nil {
		t.Fatal(err)
	}
	if res.Error == "" || res.Summary.Fits || res.Summary.Requested != 4 || !strings.Contains(res.Error, "32768") {
		t.Fatalf("result = %+v", res)
	}
}

func TestPlanJSONSchemaStable(t *testing.T) {
	path := planQwen(t)
	out, err := runPlanString(t, "-model", path, "-context", "2048", "-parallel", "2", "-reserve-mib", "8192", "-json")
	if err != nil {
		t.Fatal(err)
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal([]byte(out), &raw); err != nil {
		t.Fatal(err)
	}
	for _, key := range []string{"command", "schema", "kind", "model", "request", "assumptions", "devices", "summary", "recommendation"} {
		if _, ok := raw[key]; !ok {
			t.Errorf("missing top-level key %q", key)
		}
	}
	if strings.Contains(out, path) || strings.Contains(out, filepath.Dir(path)) {
		t.Fatal("JSON leaked a model path")
	}
	var devices []map[string]json.RawMessage
	if err := json.Unmarshal(raw["devices"], &devices); err != nil || len(devices) != 1 {
		t.Fatal(err, string(raw["devices"]))
	}
	for _, key := range []string{"name", "theoretical", "weights_bytes", "projector_bytes", "adapter_bytes",
		"kv_bytes_per_token", "kv_bytes_per_slot", "kv_bytes", "workspace_bytes", "total_bytes",
		"total_mib", "budget_mib", "budget_source", "max_slots", "limited_by"} {
		if _, ok := devices[0][key]; !ok {
			t.Errorf("missing device key %q", key)
		}
	}
	if _, ok := raw["error"]; ok {
		t.Error("successful plan emitted error")
	}
}

func TestPlanConfigTextAndImage(t *testing.T) {
	dir := t.TempDir()
	qwen := planQwen(t)
	diffusion := filepath.Join(dir, "sd.gguf")
	if err := os.WriteFile(diffusion, make([]byte, 2<<20), 0600); err != nil {
		t.Fatal(err)
	}
	body := `apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata: {name: plan}
spec:
  runtime: {context: 2048, parallel: 2, kvType: q8_0}
  models:
    - id: qwen
      path: ` + qwen + `
    - id: sd
      image:
        diffusion: ` + diffusion + `
        defaults: {width: 256, height: 256}
`
	config := filepath.Join(dir, "service.yaml")
	if err := os.WriteFile(config, []byte(body), 0600); err != nil {
		t.Fatal(err)
	}
	out, err := runPlanString(t, "-config", config, "-reserve-mib", "8192", "-json")
	if err != nil {
		t.Fatal(err)
	}
	dec := json.NewDecoder(strings.NewReader(out))
	var results []planResult
	for dec.More() {
		var res planResult
		if err := dec.Decode(&res); err != nil {
			t.Fatal(err)
		}
		results = append(results, res)
	}
	if len(results) != 2 || results[0].Kind != "text" || results[1].Kind != "image" {
		t.Fatalf("results = %+v", results)
	}
	if got := results[0].Request; got.Context != 2048 || got.Parallel != 2 || got.KVType != "q8_0" || got.Replicas != 1 {
		t.Fatalf("text request = %+v", got)
	}
	img := results[1].Image
	if img == nil || len(results[1].Model.Components) != 1 || img.MaxTotalMiB != 2+4294 || img.MaxReplicas != 1 ||
		results[1].Summary.Unit != "replica" || !results[1].Summary.Fits {
		t.Fatalf("image = %+v", results[1])
	}

	// -image keeps only the diffusion entry.
	out, err = runPlanString(t, "-config", config, "-image", "-reserve-mib", "8192", "-json")
	if err != nil {
		t.Fatal(err)
	}
	var only planResult
	if err := json.Unmarshal([]byte(out), &only); err != nil || only.Kind != "image" {
		t.Fatal(err, out)
	}
}

func TestPlanTheoreticalMultipleDevices(t *testing.T) {
	path := planQwen(t)
	out, err := runPlanString(t, "-model", path, "-device-count", "2", "-reserve-mib", "8192", "-json")
	if err != nil {
		t.Fatal(err)
	}
	var res planResult
	if err := json.Unmarshal([]byte(out), &res); err != nil {
		t.Fatal(err)
	}
	if len(res.Devices) != 2 || res.Request.Devices != 2 {
		t.Fatalf("devices = %+v", res.Devices)
	}
	if res.Devices[0].WeightsBytes*2 < res.Model.FileBytes || res.Devices[0].Theoretical != true {
		t.Fatalf("split = %+v", res.Devices[0])
	}
}

func TestPlanConfigReplicasAndEmbedding(t *testing.T) {
	dir := t.TempDir()
	qwen := planQwen(t)
	embed := filepath.Join(dir, "bert.gguf")
	if err := os.WriteFile(embed, embeddingHead(t), 0600); err != nil {
		t.Fatal(err)
	}
	body := `apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata: {name: plan}
spec:
  runtime: {context: 2048}
  models:
    - id: qwen
      path: ` + qwen + `
      replicas: {count: 2}
    - id: embed
      path: ` + embed + `
`
	config := filepath.Join(dir, "service.yaml")
	if err := os.WriteFile(config, []byte(body), 0600); err != nil {
		t.Fatal(err)
	}
	out, err := runPlanString(t, "-config", config, "-reserve-mib", "8192", "-json")
	if err != nil {
		t.Fatal(err)
	}
	dec := json.NewDecoder(strings.NewReader(out))
	var results []planResult
	for dec.More() {
		var res planResult
		if err := dec.Decode(&res); err != nil {
			t.Fatal(err)
		}
		results = append(results, res)
	}
	if len(results) != 2 || results[0].Request.Replicas != 2 || results[1].Kind != "embedding" {
		t.Fatalf("results = %+v", results)
	}
	if results[1].Summary.Requested != 1 || results[1].Summary.Maximum < 1 || !results[1].Summary.Fits {
		t.Fatalf("embedding summary = %+v", results[1].Summary)
	}
	if len(results[1].Devices) != 1 || results[1].Devices[0].KVBytes != 0 {
		t.Fatalf("embedding device = %+v", results[1].Devices)
	}
}

// embeddingHead is a bert-shaped GGUF header with pooling and no decoder
// tensor; Describe must classify it as encoder-only without a tokenizer.
func embeddingHead(t *testing.T) []byte {
	t.Helper()
	var b bytes.Buffer
	write := func(v any) {
		if err := binary.Write(&b, binary.LittleEndian, v); err != nil {
			t.Fatal(err)
		}
	}
	str := func(s string) { write(uint64(len(s))); b.WriteString(s) }
	b.WriteString("GGUF")
	write(uint32(3))
	write(uint64(1)) // tensors
	write(uint64(7)) // metadata
	for _, kv := range [][2]string{{"general.name", "tiny-bert"}, {"general.architecture", "bert"}} {
		str(kv[0])
		write(uint32(8))
		str(kv[1])
	}
	for _, kv := range []struct {
		key string
		n   uint32
	}{
		{"bert.context_length", 512},
		{"bert.pooling_type", 1},
		{"bert.embedding_length", 384},
		{"general.file_type", 7},
		{"split.count", 1},
	} {
		str(kv.key)
		write(uint32(4))
		write(kv.n)
	}
	str("token_embd.weight")
	write(uint32(2))
	write(uint64(384))
	write(uint64(30522))
	write(uint32(0))
	write(uint64(0))
	return append(b.Bytes(), make([]byte, 64)...)
}

func TestPlanRejectsBadInputs(t *testing.T) {
	path := planQwen(t)
	for _, args := range [][]string{
		{"-model", path, "-replicas", "0"},
		{"-model", path, "-id", "x"},
		{"-model", path, "-kv-type", "q5_0"},
	} {
		if _, err := runPlanString(t, args...); err == nil {
			t.Errorf("accepted %v", args)
		}
	}
	// Out-of-range capacity is reported as infeasible, not as a flag error.
	for _, args := range [][]string{{"-model", path, "-context", "100"}, {"-model", path, "-parallel", "5"}} {
		out, err := runPlanString(t, args...)
		var status exitStatus
		if !errors.As(err, &status) || int(status) != 1 || !strings.Contains(out, "plan: infeasible") {
			t.Errorf("%v: %v\n%s", args, err, out)
		}
	}
	// A context above the model window is infeasible rather than fatal.
	small := planFixture(t, 1024)
	out, err := runPlanString(t, "-model", small, "-context", "2048", "-json")
	var status exitStatus
	if !errors.As(err, &status) || int(status) != 1 {
		t.Fatalf("error = %v", err)
	}
	if !strings.Contains(out, "exceeds the model window") {
		t.Fatalf("output = %s", out)
	}
}

// With detected devices and no -devices or -device-count, plan runs the Manager's
// planner: heterogeneous cards split by room after workspaces, not evenly.
func TestPlanAutoPlacementMatchesManager(t *testing.T) {
	path := planQwen(t)
	cfg := &infer.ModelConfig{Path: path, Options: infer.CPUOptions{OffloadLayers: -1, Context: 2048, Parallel: 1}}
	views := []deviceView{
		{Name: "CUDA0", Backend: "CUDA", FreeMiB: 500, CapMiB: 500},
		{Name: "CUDA1", Backend: "CUDA", FreeMiB: 700, CapMiB: 700},
	}
	res, err := buildTextPlan(cfg, 1, views, 0, 500, true, true)
	if err != nil {
		t.Fatal(err)
	}
	p := res.Placement
	if p == nil || p.Level != planner.LevelMultiDevice || strings.Join(p.Partition.Devices, ",") != "CUDA1,CUDA0" {
		t.Fatalf("placement = %+v", p)
	}
	if len(res.Devices) != 2 || res.Devices[0].TotalMiB <= res.Devices[1].TotalMiB {
		t.Fatalf("split must follow room, got %+v", res.Devices)
	}
	for i, d := range res.Devices {
		if d.TotalMiB > views[1-i].FreeMiB {
			t.Fatalf("device %s over budget: %d > %d", d.Name, d.TotalMiB, views[1-i].FreeMiB)
		}
	}
	if !res.Summary.Fits || !strings.Contains(res.Recommendation, "multi-device on CUDA1,CUDA0") {
		t.Fatalf("summary %+v, recommendation %q", res.Summary, res.Recommendation)
	}
	// One small card: partial offload at the deepest layer count that fits.
	res, err = buildTextPlan(cfg, 1, views[:1], 0, 500, true, true)
	if err != nil {
		t.Fatal(err)
	}
	if p := res.Placement; p == nil || p.Level != planner.LevelOffload || p.OffloadLayers <= 0 || p.OffloadLayers >= 24 || res.Request.OffloadLayers != p.OffloadLayers {
		t.Fatalf("placement = %+v, request %+v", res.Placement, res.Request)
	}
	if !strings.Contains(res.Recommendation, "partial offload") {
		t.Fatal(res.Recommendation)
	}
	// Explicit devices keep the runtime's even split and report no placement.
	res, err = buildTextPlan(cfg, 1, views, 0, 500, true, false)
	if err != nil || res.Placement != nil || res.Devices[0].TotalMiB != res.Devices[1].TotalMiB {
		t.Fatal(res.Devices, err)
	}
}

// TestPlanVDevice plans against a simulated machine: the planner sees the
// profile's cards, not this host's, and the report says so.
func TestPlanVDevice(t *testing.T) {
	views, err := discoverPlanDevices("", 0, "", "rtx3090-rtx4060-pcie")
	if err != nil {
		t.Fatal(err)
	}
	if len(views) != 2 {
		t.Fatalf("%+v", views)
	}
	if _, err := discoverPlanDevices("", 0, "", "no-such-profile"); err == nil {
		t.Fatal("unknown vdevice accepted")
	}
}

// TestPlanVDeviceSplitAuto: auto split reads the simulated topology, so the
// NVLink pair plans tensor and the PCIe pair layer.
func TestPlanVDeviceSplitAuto(t *testing.T) {
	path := planQwen(t)
	for profile, want := range map[string]string{"2x-rtx3090-nvlink": "tensor", "2x-rtx4090-pcie4": "layer"} {
		views, err := discoverPlanDevices("", 0, "", profile)
		if err != nil {
			t.Fatal(err)
		}
		for i := range views {
			views[i].FreeMiB, views[i].CapMiB = 700, 700 // too small for one card
		}
		cfg := &infer.ModelConfig{Path: path, Options: infer.CPUOptions{OffloadLayers: -1, Context: 2048, Parallel: 1, SplitMode: "auto", VDevice: profile}}
		res, err := buildTextPlan(cfg, 1, views, 0, 500, true, true)
		if err != nil {
			t.Fatal(err)
		}
		if p := res.Placement; p == nil || p.Level != planner.LevelMultiDevice || p.Partition.Kind != want {
			t.Fatalf("%s: %+v", profile, res.Placement)
		}
	}
}
