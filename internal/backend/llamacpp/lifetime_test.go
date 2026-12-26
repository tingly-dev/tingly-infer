package llamacpp

import (
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/memory"
)

func TestSessionReservationLifetime(t *testing.T) {
	b, _ := memory.NewDeviceBudget(1024, 128)
	weights, err := memory.ReserveModel(b, memory.DeviceRef{Name: "gpu"}, func() uint64 { return 1024 << 20 }, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer weights.Release()
	a := weights.Account()
	pool := cache.New(1, 0, 0, func() cache.State {
		lease, err := a.Contexts(1)
		if err != nil {
			t.Fatal(err)
		}
		return &ownKV{lease: lease}
	})
	for _, keep := range []bool{true, false, true} {
		key, _, err := pool.Take("new", "alice", cache.Identity{})
		if err != nil {
			t.Fatal(err)
		}
		if a.Status().Reserved != 128 {
			t.Fatal(a.Status())
		}
		pool.Finish(key, keep, 0, 0)
		if (a.Status().Reserved == 128) != keep {
			t.Fatal(a.Status())
		}
	}
	pool.Close()
	if a.Status().Reserved != 0 {
		t.Fatal(a.Status())
	}
}
