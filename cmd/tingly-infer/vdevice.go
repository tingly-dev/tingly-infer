package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"strings"
	"text/tabwriter"
	"time"

	"github.com/tingly-dev/tingly-infer/vdevice"
	"go.yaml.in/yaml/v3"
)

// runVDevice inspects simulated hardware (experimental, .design/vdevice.md):
//
//	tingly-infer vdevice list                    built-in profiles
//	tingly-infer vdevice show <ref> [-json]      resolved scenario and topology
//	tingly-infer vdevice faults <ref> [-until D] fault timeline replayed to D
//	tingly-infer vdevice predict <ref> -model m.gguf [-devices ...]  cost model for one request
//	tingly-infer vdevice calibrate -from report.json -scenario <ref> -model m.gguf
//
// The reference comes first, flags after it.
func runVDevice(args []string, out io.Writer) error {
	usage := errors.New("usage: tingly-infer vdevice list | show <profile|scenario.yaml> [-json] | faults <profile|scenario.yaml> [-until 1h] | predict <ref> -model m.gguf | calibrate -from report.json -scenario <ref> -model m.gguf")
	if len(args) == 0 {
		return usage
	}
	switch args[0] {
	case "list":
		w := tabwriter.NewWriter(out, 0, 4, 2, ' ', 0)
		fmt.Fprintln(w, "PROFILE\tNODES\tDEVICES\tDESCRIPTION")
		for _, name := range vdevice.Profiles() {
			sc := vdevice.MustProfile(name)
			var devs []string
			for _, n := range sc.Nodes {
				for _, d := range n.Devices {
					devs = append(devs, fmt.Sprintf("%s %s", d.Name, d.Memory))
				}
			}
			fmt.Fprintf(w, "%s\t%d\t%s\t%s\n", name, len(sc.Nodes), strings.Join(devs, ", "), sc.Description)
		}
		return w.Flush()
	case "predict":
		return runVDevicePredict(args[1:], out)
	case "calibrate":
		return runVDeviceCalibrate(args[1:], out)
	case "show", "faults":
		fs := flag.NewFlagSet("vdevice "+args[0], flag.ContinueOnError)
		fs.SetOutput(out)
		asJSON := fs.Bool("json", false, "emit JSON")
		until := fs.Duration("until", time.Hour, "faults: replay the scripted faults up to this simulated time")
		if len(args) < 2 {
			return usage
		}
		if err := fs.Parse(args[2:]); err != nil {
			return err
		}
		sc, err := vdevice.LoadFile(args[1])
		if err != nil {
			return err
		}
		if args[0] == "faults" {
			return replayFaults(out, sc, *until)
		}
		sim, err := vdevice.New(sc)
		if err != nil {
			return err
		}
		if *asJSON {
			enc := json.NewEncoder(out)
			enc.SetIndent("", "  ")
			return enc.Encode(struct {
				Scenario vdevice.Scenario `json:"scenario"`
				Topology vdevice.Topology `json:"topology"`
			}{sc, sim.Topology()})
		}
		data, err := yaml.Marshal(sc)
		if err != nil {
			return err
		}
		fmt.Fprintf(out, "%s---\n", data)
		t := sim.Topology()
		w := tabwriter.NewWriter(out, 0, 4, 2, ' ', 0)
		fmt.Fprintln(w, "DEVICE ID\tNAME\tKIND\tTOTAL\tFREE\tBANDWIDTH\tTFLOPS")
		for _, d := range t.Devices {
			fmt.Fprintf(w, "%s\t%s\t%s\t%s\t%s\t%s\t%g\n", d.ID, d.Name, d.Kind, vdevice.Bytes(d.TotalBytes), vdevice.Bytes(d.FreeBytes), vdevice.Rate(d.MemBandwidth), d.TFLOPS)
		}
		for _, l := range t.Links {
			fmt.Fprintf(w, "link %s - %s\t%s\t\t\t\t%s\t%s\n", l.A, l.B, l.Kind, vdevice.Rate(l.Bandwidth), l.Latency)
		}
		return w.Flush()
	}
	return usage
}

// replayFaults applies the scenario's timed faults on a private clock and
// prints the resulting trace: a dry run of the fault script. Count-triggered
// faults (afterAllocs, afterSteps) need a workload and are listed only.
func replayFaults(out io.Writer, sc vdevice.Scenario, until time.Duration) error {
	start := time.Unix(0, 0)
	now := start
	sim, err := vdevice.New(sc, vdevice.WithClock(func() time.Time { return now }))
	if err != nil {
		return err
	}
	now = start.Add(until)
	if err := sim.WriteTrace(out); err != nil {
		return err
	}
	for _, f := range sc.Faults {
		if f.At == nil {
			fmt.Fprintf(out, "# waits for a workload: %s afterAllocs=%d afterSteps=%d\n", f.Kind, f.AfterAllocs, f.AfterSteps)
		}
	}
	fmt.Fprintf(out, "# epoch at %s: %d\n", until, sim.Epoch())
	return nil
}
