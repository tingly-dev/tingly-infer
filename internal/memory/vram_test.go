package memory

import (
	"errors"
	"sync"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

func TestVRAMBudget(t *testing.T) {
	b, err := NewVRAMBudget(1024, 128)
	if err != nil {
		t.Fatal(err)
	}
	free := uint64(2048)
	a := &Account{b, "0", func() uint64 { return free << 20 }, nil}
	other := &Account{b, "1", a.freeBytes, nil}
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
	b, _ := NewVRAMBudget(100, 20)
	w, err := ReserveModel(b, "MTL0", func() uint64 { return 100 << 20 }, 80<<20)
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
