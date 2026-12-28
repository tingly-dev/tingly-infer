package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/backend/sim"
	"github.com/tingly-dev/tingly-infer/internal/evalperf"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
	"github.com/tingly-dev/tingly-infer/vdevice"
)

func TestVDeviceCommand(t *testing.T) {
	var out bytes.Buffer
	if err := runVDevice([]string{"list"}, &out); err != nil || !strings.Contains(out.String(), "2x-rtx4090-pcie4") {
		t.Fatal(out.String(), err)
	}
	out.Reset()
	if err := runVDevice([]string{"show", "rtx4060-8g-32g", "-json"}, &out); err != nil || !strings.Contains(out.String(), `"free_bytes"`) {
		t.Fatal(out.String(), err)
	}
	path := filepath.Join(t.TempDir(), "s.yaml")
	if err := os.WriteFile(path, []byte("extends: 2x-rtx4090-pcie4\nfaults:\n  - {kind: device-lost, device: CUDA1, at: 10m}\n  - {kind: oom, device: CUDA0, afterAllocs: 3}\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	out.Reset()
	if err := runVDevice([]string{"faults", path, "-until", "5m"}, &out); err != nil || strings.Contains(out.String(), "device-lost") || !strings.Contains(out.String(), "epoch at 5m0s: 0") {
		t.Fatal(out.String(), err)
	}
	out.Reset()
	if err := runVDevice([]string{"faults", path, "-until", "11m"}, &out); err != nil || !strings.Contains(out.String(), `"kind":"device-lost"`) || !strings.Contains(out.String(), "waits for a workload: oom") {
		t.Fatal(out.String(), err)
	}
	for _, bad := range [][]string{nil, {"run"}, {"show"}, {"show", "nope"}} {
		if err := runVDevice(bad, &out); err == nil {
			t.Errorf("%v accepted", bad)
		}
	}
}

func TestVDeviceCalibrationPieces(t *testing.T) {
	rep, err := evalperf.ReadReport(filepath.Join("..", "..", "eval", "perf", "qwen2.5-0.5b.apple-m2-max-llama-b13368-8t.json"))
	if err != nil {
		t.Fatal(err)
	}
	c := calibrationFromReport(rep, "x/report.json")
	c.Scenario = "mac-m2max-32g"
	if err := c.Validate(); err != nil || c.Device != "" || c.Source != "report.json" || len(c.Measurements) != 5 || c.Measurements[0].Kind != vdevice.MeasureDecode {
		t.Fatalf("%+v %v", c, err)
	}
	sc := vdevice.MustProfile("2x-rtx4090-pcie4")
	dev, _, _ := vdevice.MustNew(sc).Device("CUDA1")
	out := calibrated(sc, dev, sim.Fit{Memory: 0.61234, Disk: 1.5e9}, c)
	if err := out.Validate(); err != nil {
		t.Fatal(err)
	}
	if e := out.Nodes[0].Devices[1].Efficiency; e.Memory != 0.612 || e.Compute != 0 || out.Nodes[0].Disk != 1.5e9 || out.Name != "2x-rtx4090-pcie4-calibrated" {
		t.Fatalf("%+v", out.Nodes[0])
	}
	if sc.Nodes[0].Devices[1].Efficiency.Memory != 0 {
		t.Fatal("calibration changed the base scenario")
	}
	cpu, _, _ := vdevice.MustNew(sc).Device("CPU")
	if out := calibrated(sc, cpu, sim.Fit{Compute: 0.3}, c); out.Nodes[0].CPUEfficiency.Compute != 0.3 {
		t.Fatalf("%+v", out.Nodes[0])
	}
	s := vdevice.MustNew(vdevice.MustProfile("4x-mac-studio-tb5"))
	if all, _ := predictDevices(s, "", "all"); len(all) != 4 || all[3] != "mac4/MTL0" {
		t.Fatal(all)
	}
	if first, _ := predictDevices(s, "mac3", ""); len(first) != 1 || first[0] != "MTL0" {
		t.Fatal(first)
	}
	if _, err := predictDevices(s, "mac9", ""); err == nil {
		t.Fatal("unknown node accepted")
	}
	solo := vdevice.MustNew(vdevice.MustProfile("cpu-laptop-16g"))
	if err := solo.Inject(vdevice.Fault{Kind: vdevice.FaultNodeLeave, Node: solo.Topology().Nodes[0].ID}); err != nil {
		t.Fatal(err)
	}
	if _, err := predictDevices(solo, "", ""); err == nil {
		t.Fatal("no live node accepted")
	}
	if round3(0.0003) != 0.001 || round3(0.61256) != 0.613 || round3(0) != 0 {
		t.Fatal(round3(0.0003), round3(0.61256))
	}
	var b bytes.Buffer
	if err := runVDevice([]string{"calibrate"}, &b); err == nil {
		t.Fatal("calibrate without input accepted")
	}
	if err := runVDevice([]string{"predict"}, &b); err == nil {
		t.Fatal("predict without a scenario accepted")
	}
}

// TestVDeviceModelCommands runs predict and calibrate end to end on a real
// GGUF header.
func TestVDeviceModelCommands(t *testing.T) {
	path := testassets.Getenv("TINGLY_QWEN")
	if path == "" {
		testassets.Skip(t, "set TINGLY_QWEN to a GGUF (header only)")
	}
	var out bytes.Buffer
	if err := runVDevice([]string{"predict", "4x-mac-studio-tb5", "-model", path, "-devices", "all"}, &out); err != nil || !strings.Contains(out.String(), "mac4/vdevice/mtl0") {
		t.Fatal(out.String(), err)
	}
	out.Reset()
	derived := filepath.Join(t.TempDir(), "cal.yaml")
	err := runVDevice([]string{"calibrate", "-from", filepath.Join("..", "..", "eval", "perf", "qwen2.5-0.5b.apple-m2-max-llama-b13368-8t.json"), "-scenario", "mac-m2max-32g", "-model", path, "-out", derived}, &out)
	if err != nil || !strings.Contains(out.String(), "decode 37") {
		t.Fatal(out.String(), err)
	}
	if sc, err := vdevice.LoadFile(derived); err != nil || sc.Nodes[0].CPUEfficiency.Memory == 0 {
		t.Fatal(sc, err)
	}
}
