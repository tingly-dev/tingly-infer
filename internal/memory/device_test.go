package memory

import (
	"errors"
	"sync"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

func TestDeviceBudget(t *testing.T) {
	b, err := NewDeviceBudget(1024, 128)
	if err != nil {
		t.Fatal(err)
	}
	free := uint64(2048)
	read := func() uint64 { return free << 20 }
	a := &Account{budget: b, devices: []accountDevice{{ref: DeviceRef{Name: "0"}, free: read}}, held: make([]uint64, 1)}
	other := &Account{budget: b, devices: []accountDevice{{ref: DeviceRef{Name: "1"}, free: read}}, held: make([]uint64, 1)}
	if _, err := a.Reserve(900, 128); !errors.Is(err, scheduler.ErrBusy) {
		t.Fatal(err)
	}
	weights, err := a.Reserve(768, 128)
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	leases := make(chan *Reservation, 8)
	for range 8 {
		wg.Go(func() {
			l, err := a.Contexts(1)
			if err == nil {
				leases <- l
			} else if !errors.Is(err, scheduler.ErrBusy) {
				t.Error(err)
			}
		})
	}
	wg.Wait()
	close(leases)
	if len(leases) != 2 || a.Status().Reserved != 1024 || other.Status().Reserved != 0 {
		t.Fatal(a.Status())
	}
	for l := range leases {
		l.Release()
	}
	weights.Release()
	if a.Status().Reserved != 0 {
		t.Fatal(a.Status())
	}
	for _, free = range []uint64{0, 127} {
		if _, err := a.Contexts(1); !errors.Is(err, scheduler.ErrBusy) {
			t.Fatal(err)
		}
	}
}

func TestReclaimForContext(t *testing.T) {
	b, _ := NewDeviceBudget(100, 20)
	w, err := ReserveModel(b, DeviceRef{Name: "MTL0"}, func() uint64 { return 100 << 20 }, 80<<20)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Release()
	a := w.Account()
	idle, err := a.Contexts(1)
	if err != nil {
		t.Fatal(err)
	}
	released := false
	a.SetReclaimer(func() bool {
		if released {
			return false
		}
		idle.Release()
		released = true
		return true
	})
	next, err := a.Contexts(1)
	if err != nil || !released || a.Status().Reserved != 100 {
		t.Fatal(err, a.Status())
	}
	defer next.Release()
	if _, err := a.Contexts(1); !errors.Is(err, scheduler.ErrBusy) {
		t.Fatal(err)
	}
}

func TestGroupAtomic(t *testing.T) {
	b, _ := NewDeviceBudget(100, 10)
	free := func() uint64 { return 100 << 20 }
	ds := []DeviceCharge{{Name: "a", FreeBytes: free, WeightMiB: 40}, {Name: "b", FreeBytes: free, WeightMiB: 95}}
	if _, err := ReserveDevices(b, ds); !errors.Is(err, scheduler.ErrBusy) || b.used["a"] != 0 {
		t.Fatal(err, b.used)
	}
	ds[1].WeightMiB = 90
	w, err := ReserveDevices(b, ds)
	if err != nil {
		t.Fatal(err)
	}
	a := w.Account()
	if _, err = a.Contexts(2); !errors.Is(err, scheduler.ErrBusy) || a.Status().Reserved != 130 {
		t.Fatal(err, a.Status())
	}
	c, err := a.Contexts(1)
	if err != nil || a.Status().Devices[0].Reserved != 50 || a.Status().Devices[0].Instance != 50 {
		t.Fatal(err, a.Status())
	}
	c.Release()
	c.Release()
	w.Release()
	if a.Status().Reserved != 0 {
		t.Fatal(a.Status())
	}
}

// TestLedgerKeyedByID charges the same card under two engine names (CUDA0 and
// Vulkan0 with one PCI bus id) and checks that they share one ledger entry,
// that a name-only charge uses the learned ID, and that per-device limits
// apply by ID or name.
func TestLedgerKeyedByID(t *testing.T) {
	b, _ := NewDeviceBudget(100, 10)
	free := func() uint64 { return 1 << 40 }
	card := "local/ggml/0000:01:00.0"
	cuda, err := ReserveDevices(b, []DeviceCharge{{ID: card, Name: "CUDA0", FreeBytes: free, WeightMiB: 60}})
	if err != nil {
		t.Fatal(err)
	}
	// Vulkan0 is the same card: 60 used + 30 + 10 headroom exceeds 100.
	if _, err := ReserveDevices(b, []DeviceCharge{{ID: card, Name: "Vulkan0", FreeBytes: free, WeightMiB: 31}}); !errors.Is(err, scheduler.ErrBusy) {
		t.Fatalf("same card under another name was not shared: %v", err)
	}
	// A name-only charge (image model with -devices CUDA0) resolves to the ID.
	img, err := ReserveDevices(b, []DeviceCharge{{Name: "CUDA0", FreeBytes: free, WeightMiB: 20}})
	if err != nil {
		t.Fatal(err)
	}
	if got := b.Remaining(DeviceRef{ID: card}); got != 20 {
		t.Fatalf("remaining by ID = %d, want 20", got)
	}
	if got := b.Remaining(DeviceRef{Name: "Vulkan0"}); got != 20 {
		t.Fatalf("remaining by learned name = %d, want 20", got)
	}
	st := img.Account().Status()
	if len(st.Devices) != 1 || st.Devices[0].ID != card || st.Devices[0].Instance != 20 || st.Devices[0].Reserved != 80 {
		t.Fatalf("status %+v", st)
	}
	img.Release()
	cuda.Release()

	// Per-device limits: by name, then an ID override wins.
	if err := b.SetDeviceLimit("CUDA1", 50); err != nil {
		t.Fatal(err)
	}
	if err := b.SetDeviceLimit("CUDA1", 5); err == nil {
		t.Fatal("limit below the context cost accepted")
	}
	other := "local/ggml/0000:02:00.0"
	b.Learn(DeviceRef{ID: other, Name: "CUDA1"})
	if got := b.DeviceLimit(DeviceRef{ID: other}); got != 50 {
		t.Fatalf("name limit = %d, want 50", got)
	}
	if _, err := ReserveDevices(b, []DeviceCharge{{ID: other, Name: "CUDA1", FreeBytes: free, WeightMiB: 45}}); !errors.Is(err, scheduler.ErrBusy) {
		t.Fatalf("per-device limit ignored: %v", err)
	}
	if err := b.SetDeviceLimit(other, 80); err != nil {
		t.Fatal(err)
	}
	r, err := ReserveDevices(b, []DeviceCharge{{ID: other, Name: "CUDA1", FreeBytes: free, WeightMiB: 45}})
	if err != nil {
		t.Fatal(err)
	}
	snap := b.Snapshot()
	if len(snap) != 2 || snap[1].ID != other || snap[1].Name != "CUDA1" || snap[1].Limit != 80 || snap[1].Reserved != 45 || snap[0].Reserved != 0 {
		t.Fatalf("snapshot %+v", snap)
	}
	r.Release()
}

// TestSameCardTwiceRejected refuses one instance charging one card twice.
func TestSameCardTwiceRejected(t *testing.T) {
	b, _ := NewDeviceBudget(100, 10)
	free := func() uint64 { return 1 << 40 }
	card := "local/ggml/0000:01:00.0"
	if _, err := ReserveDevices(b, []DeviceCharge{{ID: card, Name: "CUDA0", FreeBytes: free}, {ID: card, Name: "Vulkan0", FreeBytes: free}}); err == nil || errors.Is(err, scheduler.ErrBusy) {
		t.Fatalf("duplicate card: %v", err)
	}
}

// TestLateLearnedPairing charges a card by name before any charge has
// taught the ledger its ID, then by ID: both land on one entry, the card is
// not oversubscribed, and releasing the name-only charge returns it to the
// ID entry.
func TestLateLearnedPairing(t *testing.T) {
	b, _ := NewDeviceBudget(100, 10)
	free := func() uint64 { return 1 << 40 }
	card := "local/ggml/0000:01:00.0"
	iso, err := ReserveDevices(b, []DeviceCharge{{Name: "CUDA0", FreeBytes: free, WeightMiB: 60}})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ReserveDevices(b, []DeviceCharge{{ID: card, Name: "CUDA0", FreeBytes: free, WeightMiB: 31}}); !errors.Is(err, scheduler.ErrBusy) {
		t.Fatalf("card oversubscribed across a late-learned pairing: %v", err)
	}
	snap := b.Snapshot()
	if len(snap) != 1 || snap[0].ID != card || snap[0].Reserved != 60 || snap[0].Name != "CUDA0" {
		t.Fatalf("snapshot %+v", snap)
	}
	if st := iso.Account().Status(); st.Devices[0].ID != card || st.Devices[0].Instance != 60 {
		t.Fatalf("name-only account did not follow the learned ID: %+v", st)
	}
	iso.Release()
	if got := b.Remaining(DeviceRef{ID: card}); got != 100 {
		t.Fatalf("remaining after release = %d, want 100", got)
	}
}

// TestNameLimitsAcrossAliases keeps a name override when the card is later
// seen under another engine name, and applies the smallest of several.
func TestNameLimitsAcrossAliases(t *testing.T) {
	b, _ := NewDeviceBudget(100, 10)
	card := "local/ggml/0000:01:00.0"
	if err := b.SetDeviceLimit("CUDA0", 40); err != nil {
		t.Fatal(err)
	}
	b.Learn(DeviceRef{ID: card, Name: "CUDA0"})
	b.Learn(DeviceRef{ID: card, Name: "Vulkan0"})
	if got := b.DeviceLimit(DeviceRef{ID: card}); got != 40 {
		t.Fatalf("limit after alias = %d, want 40", got)
	}
	if err := b.SetDeviceLimit("Vulkan0", 30); err != nil {
		t.Fatal(err)
	}
	if got := b.DeviceLimit(DeviceRef{Name: "CUDA0"}); got != 30 {
		t.Fatalf("limit = %d, want the smaller 30", got)
	}
	if snap := b.Snapshot(); len(snap) != 0 {
		t.Fatalf("learning alone created entries: %+v", snap)
	}
}
