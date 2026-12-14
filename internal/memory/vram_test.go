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
	a := &Account{b, "0", func() uint64 { return free << 20 }}
	other := &Account{b, "1", a.freeBytes}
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
