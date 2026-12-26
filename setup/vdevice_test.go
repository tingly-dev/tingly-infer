package setup

import (
	"context"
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
