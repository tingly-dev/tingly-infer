package main

import (
	"cmp"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"text/tabwriter"
	"time"

	infer "github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/internal/backend/sim"
	"github.com/tingly-dev/tingly-infer/internal/evalperf"
	"github.com/tingly-dev/tingly-infer/internal/model"
	planner "github.com/tingly-dev/tingly-infer/internal/placement"
	runtimepkg "github.com/tingly-dev/tingly-infer/internal/runtime"
	"github.com/tingly-dev/tingly-infer/vdevice"
	"go.yaml.in/yaml/v3"
)

// runVDevicePredict evaluates the cost model for one request on a placement,
// which may span nodes: `vdevice predict <ref> -model m.gguf -devices
// mac1/MTL0,mac2/MTL0`. Nothing is loaded or allocated.
func runVDevicePredict(args []string, out io.Writer) error {
	if len(args) == 0 || strings.HasPrefix(args[0], "-") {
		return errors.New("usage: tingly-infer vdevice predict <profile|scenario.yaml> -model m.gguf [-devices CUDA0,CUDA1|node/NAME,...|all|cpu] [-split 3,1] [-split-mode layer|row|tensor] [-offload-layers N] [-cpu-experts N] [-kv-placement host] [-context 4096] [-prompt 512] [-tokens 128] [-node id]")
	}
	fs := flag.NewFlagSet("vdevice predict", flag.ContinueOnError)
	fs.SetOutput(out)
	modelPath := fs.String("model", "", "GGUF whose header gives the model's shape (weights are not read)")
	devices := fs.String("devices", "", "placement: engine names on -node, node/NAME across nodes, all (every accelerator, in node order), or cpu; default the first accelerator of -node")
	split := fs.String("split", "", "layer ratios per device, e.g. 3,1 (default even)")
	splitMode := fs.String("split-mode", "", "llama split over several devices: layer (default), row (SYCL only; falls back to layer) or tensor")
	offload := fs.Int("offload-layers", -1, "layers on the devices (-1 all; the rest run on -node's CPU)")
	node := fs.String("node", "", "node whose CPU runs the remaining layers (default the first)")
	cpuExperts := fs.Int("cpu-experts", 0, "MoE models: routed experts of -1 all or N blocks in host memory")
	kvPlacement := fs.String("kv-placement", "", "KV cache placement: device (default) or host")
	contextLen := fs.Int("context", model.DefaultContext, "context window the fit check sizes the KV for")
	prompt := fs.Int("prompt", 512, "prompt tokens")
	tokens := fs.Int("tokens", 128, "generated tokens")
	if err := fs.Parse(args[1:]); err != nil {
		return err
	}
	sc, err := vdevice.LoadFile(args[0])
	if err != nil {
		return err
	}
	s, err := vdevice.New(sc)
	if err != nil {
		return err
	}
	spec, size, err := vdeviceModel(*modelPath)
	if err != nil {
		return err
	}
	names, err := predictDevices(s, *node, *devices)
	if err != nil {
		return err
	}
	var ratios []float32
	if *split != "" {
		for _, f := range strings.Split(*split, ",") {
			v, err := strconv.ParseFloat(strings.TrimSpace(f), 32)
			if err != nil || v <= 0 {
				return fmt.Errorf("-split: %q is not a positive ratio", f)
			}
			ratios = append(ratios, float32(v))
		}
		if len(ratios) != len(names) {
			return fmt.Errorf("-split has %d ratios for %d devices", len(ratios), len(names))
		}
	}
	// The placement serving would load: per-device shares (weights, KV,
	// workspace), host bytes, CPU experts and host KV, as the Manager's
	// estimates size them, so predict can check the fit.
	opts := infer.CPUOptions{OffloadLayers: *offload, Devices: strings.Join(names, ","), Split: *split, SplitMode: *splitMode,
		CPUExperts: *cpuExperts, KVPlacement: *kvPlacement, Context: *contextLen, Parallel: 1}
	if len(names) == 0 {
		opts.OffloadLayers, opts.CPUExperts, opts.KVPlacement = 0, 0, ""
	}
	cfg, err := runtimepkg.SimConfig(s, *modelPath, spec, opts)
	if err != nil {
		return err
	}
	cfg.Node = *node // SimConfig applied -split (validated above) to the ratios and shares
	p, err := sim.Predict(spec, cfg, *prompt, *tokens)
	if err != nil {
		return err
	}
	w := tabwriter.NewWriter(out, 0, 4, 2, ' ', 0)
	fmt.Fprintf(w, "scenario\t%s (simulated)\n", cmp.Or(sc.Name, args[0]))
	fmt.Fprintf(w, "model\t%s, %s, %d layers, %s\n", spec.ID, spec.Quantization, spec.KV.Blocks, vdevice.Bytes(size))
	applied := cmp.Or(cfg.SplitMode, planner.SplitLayer)
	fmt.Fprintf(w, "pipeline\t%s (%s split)\n", strings.Join(p.Devices, " -> "), applied)
	if req := *splitMode; req != "" && req != applied && req != planner.SplitAuto {
		fmt.Fprintf(w, "note\t%s\n", planner.SplitFallbackReason(req, applied))
	}
	if cfg.HostExpertBytes > 0 {
		fmt.Fprintf(w, "host experts\t%s\n", vdevice.Bytes(cfg.HostExpertBytes))
	}
	if cfg.KVOnHost {
		fmt.Fprintf(w, "kv\thost\n")
	}
	if p.Fits {
		fmt.Fprintf(w, "fit\tyes (context %d)\n", *contextLen)
	} else {
		fmt.Fprintf(w, "fit\tNO (context %d): %s; timings below assume it loaded\n", *contextLen, strings.Join(p.Misfits, "; "))
	}
	fmt.Fprintf(w, "load\t%s\n", p.Load.Round(time.Millisecond))
	fmt.Fprintf(w, "ttft (%d tokens)\t%s\n", *prompt, p.TTFT.Round(time.Microsecond))
	fmt.Fprintf(w, "decode\t%.1f tok/s (%s/token)\n", p.DecodeTPS, p.Decode.Round(time.Microsecond))
	fmt.Fprintf(w, "total (%d tokens)\t%s\n", *tokens, p.Total.Round(time.Millisecond))
	return w.Flush()
}

// predictDevices resolves -devices against the simulated topology.
func predictDevices(s *vdevice.Sim, node, spec string) ([]string, error) {
	topo := s.Topology()
	if len(topo.Nodes) == 0 {
		return nil, errors.New("every node of the scenario has left")
	}
	if node == "" {
		node = topo.Nodes[0].ID
	} else if !slices.ContainsFunc(topo.Nodes, func(n vdevice.NodeState) bool { return n.ID == node }) {
		return nil, fmt.Errorf("node %q is not in the topology (unknown or gone)", node)
	}
	var accel []vdevice.DeviceState
	for _, d := range topo.Devices {
		if d.Kind != vdevice.KindCPU {
			accel = append(accel, d)
		}
	}
	switch spec {
	case "cpu":
		return nil, nil
	case "all":
		var out []string
		for _, d := range accel {
			out = append(out, d.Node+"/"+d.Name)
		}
		return out, nil
	case "":
		for _, d := range accel {
			if d.Node == node {
				return []string{d.Name}, nil
			}
		}
		return nil, nil
	}
	return strings.Split(spec, ","), nil
}

// vdeviceModel reads a GGUF's shape and size from its header alone: no
// tokenizer is needed and the weights are neither read nor hashed, so a
// header-only sparse file of a big model works.
func vdeviceModel(path string) (model.Spec, uint64, error) {
	if path == "" {
		return model.Spec{}, 0, errors.New("-model is required: its GGUF header gives the model's shape")
	}
	desc, err := model.Describe(path)
	if err != nil {
		return model.Spec{}, 0, err
	}
	if desc.EmbeddingOnly {
		return model.Spec{}, 0, errors.New("embedding-only models are not simulated")
	}
	id := strings.TrimSuffix(filepath.Base(path), filepath.Ext(path))
	return model.Spec{
		Info: model.Info{ID: id, Architecture: desc.Architecture, Quantization: desc.Quantization, Context: desc.Context, MaxContext: desc.Context,
			Experts: desc.Experts, ExpertsUsed: desc.ExpertsUsed, Hadamard: desc.Hadamard, Sequences: true},
		KV: desc.KV, Weights: desc.Weights,
	}, uint64(desc.FileBytes), nil
}

// runVDeviceCalibrate fits a device's efficiency (and the node's disk speed)
// to real measurements and writes the calibrated scenario.
func runVDeviceCalibrate(args []string, out io.Writer) error {
	fs := flag.NewFlagSet("vdevice calibrate", flag.ContinueOnError)
	fs.SetOutput(out)
	from := fs.String("from", "", "eval-perf report JSON to read the measurements from")
	file := fs.String("measurements", "", "calibration YAML (vdevice.Calibration) instead of -from")
	scenario := fs.String("scenario", "", "base profile or scenario file (required with -from)")
	node := fs.String("node", "", "node of the measured device (default the first)")
	device := fs.String("device", "", "measured device's engine name in the scenario, e.g. CUDA0 or MTL0 (default CPU; a report names its GPU by marketing name, not engine name, and does not say whether it ran there)")
	modelPath := fs.String("model", "", "GGUF the measurements ran (header only; required with -from)")
	output := fs.String("out", "", "write the calibrated scenario here (default: print it)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	var c vdevice.Calibration
	switch {
	case (*from == "") == (*file == ""):
		return errors.New("usage: tingly-infer vdevice calibrate (-from report.json -scenario <ref> -model m.gguf | -measurements cal.yaml) [-device NAME] [-out derived.yaml]")
	case *file != "":
		var err error
		if c, err = vdevice.LoadCalibration(*file); err != nil {
			return err
		}
	default:
		rep, err := evalperf.ReadReport(*from)
		if err != nil {
			return err
		}
		if rep.Fingerprint.Engine == evalperf.EngineSim {
			return errors.New("refusing to calibrate from a simulated report")
		}
		c = calibrationFromReport(rep, *from)
	}
	c.Scenario = cmp.Or(*scenario, c.Scenario)
	c.Node = cmp.Or(*node, c.Node)
	c.Device = cmp.Or(*device, c.Device)
	c.Model = cmp.Or(*modelPath, c.Model)
	if err := c.Validate(); err != nil {
		return err
	}
	sc, err := vdevice.LoadFile(c.Scenario)
	if err != nil {
		return err
	}
	s, err := vdevice.New(sc)
	if err != nil {
		return err
	}
	spec, size, err := vdeviceModel(c.Model)
	if err != nil {
		return err
	}
	ref := cmp.Or(c.Device, vdevice.CPUName)
	if c.Node != "" {
		ref = c.Node + "/" + ref
	}
	dev, _, err := s.Device(ref)
	if err != nil {
		return err
	}
	var disk float64
	for _, n := range s.Topology().Nodes {
		if n.ID == dev.Node {
			disk = n.Disk
		}
	}
	fit, err := sim.Calibrate(spec, size, "", dev, disk, c.Measurements)
	if err != nil {
		return err
	}
	derived := calibrated(sc, dev, fit, c)
	if err := derived.Validate(); err != nil {
		return err
	}
	w := tabwriter.NewWriter(out, 0, 4, 2, ' ', 0)
	fmt.Fprintf(w, "device\t%s\n", dev.ID)
	fmt.Fprintf(w, "efficiency\tmemory %.3f -> %.3f, compute %.3f -> %.3f\n", dev.MemEfficiency, cmp.Or(fit.Memory, dev.MemEfficiency), dev.ComputeEfficiency, cmp.Or(fit.Compute, dev.ComputeEfficiency))
	if fit.Disk > 0 {
		fmt.Fprintf(w, "disk\t%s -> %s (load time includes everything Open does, not only reading)\n", vdevice.Rate(disk), vdevice.Rate(math.Round(fit.Disk/1e6)*1e6))
	}
	fmt.Fprintln(w, "MEASUREMENT\tMEASURED\tMODEL BEFORE\tMODEL AFTER")
	for _, r := range fit.Rows {
		unit := "ms"
		if r.Kind == vdevice.MeasureDecode {
			unit = "tok/s"
		}
		fmt.Fprintf(w, "%s %d\t%.1f %s\t%.1f (%+.0f%%)\t%.1f (%+.0f%%)\n", r.Kind, r.Tokens, r.Measured, unit, r.Before, r.ErrorBefore(), r.After, r.ErrorAfter())
	}
	for _, n := range fit.Notes {
		fmt.Fprintf(w, "note\t%s\n", n)
	}
	if err := w.Flush(); err != nil {
		return err
	}
	data, err := yaml.Marshal(derived)
	if err != nil {
		return err
	}
	if *output == "" {
		_, err = fmt.Fprintf(out, "---\n%s", data)
		return err
	}
	if err := os.WriteFile(*output, data, 0o644); err != nil {
		return err
	}
	fmt.Fprintf(out, "wrote %s\n", *output)
	return nil
}

// calibrationFromReport turns an eval-perf report into measurements: the
// decode speed at its mean position, every TTFT prompt and the load time.
func calibrationFromReport(rep evalperf.Report, path string) vdevice.Calibration {
	c := vdevice.Calibration{Source: filepath.Base(path)}
	d := rep.Dimensions
	if d.Decode.DecodeTPS.Median > 0 {
		c.Measurements = append(c.Measurements, vdevice.Measurement{Kind: vdevice.MeasureDecode, Tokens: d.Decode.PromptTokens + d.Decode.MaxTokens/2, TokensPerSecond: d.Decode.DecodeTPS.Median})
	}
	for _, t := range d.TTFT {
		if t.TTFTMS.Median > 0 {
			c.Measurements = append(c.Measurements, vdevice.Measurement{Kind: vdevice.MeasureTTFT, Tokens: t.PromptTokens, Ms: t.TTFTMS.Median})
		}
	}
	if d.ColdStart.OpenMS.Median > 0 {
		c.Measurements = append(c.Measurements, vdevice.Measurement{Kind: vdevice.MeasureLoad, Ms: d.ColdStart.OpenMS.Median})
	}
	return c
}

// calibrated is the base scenario with the fitted values applied.
func calibrated(sc vdevice.Scenario, dev vdevice.DeviceState, fit sim.Fit, c vdevice.Calibration) vdevice.Scenario {
	out := sc
	out.Extends = ""
	out.Nodes = append([]vdevice.Node(nil), sc.Nodes...)
	out.Name = cmp.Or(sc.Name, "custom") + "-calibrated"
	out.Description = strings.TrimSpace(fmt.Sprintf("%s; calibrated %s from %s", sc.Description, dev.Name, cmp.Or(c.Source, "measurements")))
	for n := range out.Nodes {
		if sc.NodeID(n) != dev.Node {
			continue
		}
		node := &out.Nodes[n]
		if fit.Disk > 0 {
			node.Disk = vdevice.Rate(math.Max(1, math.Round(fit.Disk/1e6)) * 1e6)
		}
		if dev.Kind == vdevice.KindCPU {
			node.CPUEfficiency = vdevice.Efficiency{Memory: round3(cmp.Or(fit.Memory, node.CPUEfficiency.Memory)), Compute: round3(cmp.Or(fit.Compute, node.CPUEfficiency.Compute))}
			continue
		}
		node.Devices = append([]vdevice.Device(nil), node.Devices...)
		for i := range node.Devices {
			if node.Devices[i].Name == dev.Name {
				e := &node.Devices[i].Efficiency
				e.Memory, e.Compute = round3(cmp.Or(fit.Memory, e.Memory)), round3(cmp.Or(fit.Compute, e.Compute))
			}
		}
	}
	return out
}

// round3 keeps three decimals but never rounds a fitted value down to 0,
// which a scenario reads as "use the default".
func round3(v float64) float64 {
	if v <= 0 {
		return v
	}
	return max(math.Round(v*1000)/1000, 0.001)
}
