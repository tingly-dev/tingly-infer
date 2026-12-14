package cache

import (
	"errors"
	"testing"
	"testing/synctest"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

func TestSessionOwnershipAndExpiry(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		p := &Pool{limit: 1, entries: map[string]*cacheEntry{}, create: func() State { return nil }}
		defer p.Close()
		key, _, err := p.Take("new", "owner", Identity{})
		if err != nil {
			t.Fatal(err)
		}
		check := func(id, auth string, want error) {
			t.Helper()
			if _, _, err := p.Take(id, auth, Identity{}); !errors.Is(err, want) {
				t.Fatalf("got %v want %v", err, want)
			}
		}
		check(key, "other", ErrStale)
		check(key, "owner", scheduler.ErrBusy)
		check("new", "owner", scheduler.ErrBusy)
		p.Finish(key, true, 0, 0)
		check(key, "owner", nil)
		time.Sleep(sessionTTL + time.Second)
		check(key, "owner", scheduler.ErrBusy)
		p.Finish(key, true, 0, 0)
		newer, _, err := p.Take("new", "owner", Identity{})
		if err != nil {
			t.Fatal(err)
		}
		check(key, "owner", ErrStale)
		p.Finish(newer, true, 0, 0)
		time.Sleep(sessionTTL + time.Second)
		synctest.Wait()
		if len(p.entries) != 0 {
			t.Fatal("idle session retained")
		}
		check(newer, "owner", ErrStale)
	})
}
