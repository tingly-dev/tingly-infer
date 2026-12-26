package setup

import (
	"cmp"
	"context"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/catalog"
	"github.com/tingly-dev/tingly-infer/vdevice"
)

func TestHostFromVDevice(t *testing.T) {
	cat, err := catalog.Load()
	if err != nil {
		t.Fatal(err)
	}
	plan := func(profile, model string) (Host, *ModelPlan) {
		t.Helper()
		h, err := HostFromVDevice(vdevice.MustNew(vdevice.MustProfile(profile)), "")
		if err != nil {
			t.Fatal(err)
		}
		p, err := PlanFromCatalog(context.Background(), cat, model, h)
		if err != nil {
			t.Fatal(err)
		}
		return h, p
	}
	h, p := plan("2x-rtx4090-pcie4", "qwen3-8b")
	if h.Profile != ProfileCUDA || h.GOOS != "linux" || len(h.Devices) != 2 || h.Devices[0].ID != "local/vdevice/0000:01:00.0" || h.Devices[0].PhysicalID != "0000:01:00.0" || !h.RAMKnown {
		t.Fatalf("%+v", h)
	}
	if p.Device.Level != infer.FitDevice || p.Fit.Verdict != FitOK {
		t.Fatalf("4090: %+v %+v", p.Device, p.Fit)
	}
	if h, p := plan("mac-m2pro-32g", "qwen3-8b"); h.Profile != ProfileMetal || h.Devices[0].Kind != vdevice.KindUnified || p.Fit.Verdict == FitInsufficient {
		t.Fatalf("mac: %+v %+v", h, p.Fit)
	}
	if h, p := plan("cpu-laptop-16g", "qwen3-8b"); h.Profile != ProfileCPU || len(h.Devices) != 0 || p.Device.Level != infer.FitCPU {
		t.Fatalf("laptop: %+v %+v", h, p.Device)
	}
	// Another node, and a simulated card that is busy elsewhere.
	sim := vdevice.MustNew(vdevice.MustProfile("homelab-mixed"))
	if _, err := sim.Alloc("linux/CUDA0", 22<<30, "other"); err != nil {
		t.Fatal(err)
	}
	h, err = HostFromVDevice(sim, "linux")
	if err != nil {
		t.Fatal(err)
	}
	if p, err := PlanFromCatalog(context.Background(), cat, "qwen3-8b", h); err != nil || p.Device.Level == infer.FitDevice {
		t.Fatalf("busy card still fits a whole model: %+v %v", p.Device, err)
	}
	if h, err := HostFromVDevice(sim, "mac"); err != nil || h.Profile != ProfileMetal || h.GOOS != "darwin" {
		t.Fatalf("%+v %v", h, err)
	}
	if _, err := HostFromVDevice(sim, "nowhere"); err == nil {
		t.Fatal("unknown node accepted")
	}
}

// TestDeviceFitOnProfiles is the setup.Plan fit table on every built-in
// profile and catalog model, checked against testdata/vdevice-fit.txt
// (TINGLY_UPDATE_GOLDEN=1 rewrites it) so planner changes show up as a
// readable diff. On each profile a bigger download never gets a better
// tier.
func TestDeviceFitOnProfiles(t *testing.T) {
	cat, err := catalog.Load()
	if err != nil {
		t.Fatal(err)
	}
	rank := map[infer.FitLevel]int{infer.FitDevice: 0, infer.FitMultiDevice: 1, infer.FitOffload: 2, infer.FitCPU: 3}
	var table strings.Builder
	for _, profile := range vdevice.Profiles() {
		h, err := HostFromVDevice(vdevice.MustNew(vdevice.MustProfile(profile)), "")
		if err != nil {
			t.Fatal(err)
		}
		type row struct {
			name string
			plan *ModelPlan
		}
		var rows []row
		for _, name := range cat.Names() {
			p, err := PlanFromCatalog(context.Background(), cat, name, h)
			if err != nil {
				continue // not a chat model for this host (image, speech, platform)
			}
			if _, ok := rank[p.Device.Level]; !ok {
				continue
			}
			rows = append(rows, row{name, p})
		}
		slices.SortStableFunc(rows, func(a, b row) int {
			return cmp.Or(cmp.Compare(a.plan.Device.NeedMiB, b.plan.Device.NeedMiB), cmp.Compare(a.name, b.name))
		})
		best := 0
		for _, r := range rows {
			lvl := rank[r.plan.Device.Level]
			// Image and speech runtimes are not offered devices (offer 0);
			// they plan on the CPU by design and stay out of the order check.
			if r.plan.Device.OfferMiB > 0 || len(h.Devices) == 0 {
				if lvl < best {
					t.Errorf("%s: %s (need %d MiB) fits %s, better than a smaller model", profile, r.name, r.plan.Device.NeedMiB, r.plan.Device.Level)
				}
				best = max(best, lvl)
			}
			fmt.Fprintf(&table, "%-22s %-28s %-13s need=%6d offer=%6d devices=%s fit=%s\n", profile, r.name, r.plan.Device.Level,
				r.plan.Device.NeedMiB, r.plan.Device.OfferMiB, strings.Join(r.plan.Device.Placement.Partition.Devices, ","), r.plan.Fit.Verdict)
		}
		if len(rows) == 0 {
			t.Errorf("%s: no model planned", profile)
		}
	}
	path := filepath.Join("testdata", "vdevice-fit.txt")
	if os.Getenv("TINGLY_UPDATE_GOLDEN") != "" {
		if err := os.MkdirAll("testdata", 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(table.String()), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if string(want) != table.String() {
		t.Fatalf("fit table differs from %s (TINGLY_UPDATE_GOLDEN=1 to rewrite):\n%s", path, table.String())
	}
}
