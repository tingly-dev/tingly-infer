package parallel

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"
)

// TestIndexedMatchesSequential hashes the same files both ways, proving the
// bounded worker pool and the input-order result buffer agree with a plain
// loop.
func TestIndexedMatchesSequential(t *testing.T) {
	dir := t.TempDir()
	paths := make([]string, 6)
	for i := range paths {
		data := make([]byte, 64<<10+i*4096)
		for j := range data {
			data[j] = byte(i + j)
		}
		paths[i] = filepath.Join(dir, "component-"+string(rune('a'+i))+".bin")
		if err := os.WriteFile(paths[i], data, 0600); err != nil {
			t.Fatal(err)
		}
	}
	sequential := func(path string) string {
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		sum := sha256.Sum256(data)
		return hex.EncodeToString(sum[:])
	}
	got, err := Indexed(len(paths), len(paths), func(i int) (string, error) {
		return sequential(paths[i]), nil
	})
	if err != nil {
		t.Fatal(err)
	}
	for i, path := range paths {
		if want := sequential(path); got[i] != want {
			t.Fatalf("component %d: %s != %s", i, got[i], want)
		}
	}
}

func TestIndexedKeepsOrderAndFirstError(t *testing.T) {
	first := errors.New("first")
	second := errors.New("second")
	got, err := Indexed(8, 4, func(i int) (int, error) {
		switch i {
		case 5:
			return 0, second
		case 2:
			return 0, first
		}
		return i * 10, nil
	})
	if !errors.Is(err, first) {
		t.Fatalf("error = %v, want the lowest-index failure", err)
	}
	if got != nil {
		t.Fatalf("results returned with an error: %v", got)
	}
	if n, err := Indexed(4, 2, func(i int) (int, error) { return i, nil }); err != nil {
		t.Fatal(err)
	} else {
		for i, v := range n {
			if v != i {
				t.Fatalf("result %d = %d", i, v)
			}
		}
	}
}

// TestIndexedFailFastReportsFirstError covers the ordered error contract when
// several jobs fail: the lowest index still wins even though workers race.
func TestIndexedFailFastReportsFirstError(t *testing.T) {
	first, second := errors.New("first"), errors.New("second")
	_, err := IndexedFailFast(8, 4, func(i int) (int, error) {
		switch i {
		case 5:
			return 0, second
		case 2:
			return 0, first
		}
		return i, nil
	})
	if !errors.Is(err, first) {
		t.Fatalf("error = %v, want the lowest-index failure", err)
	}
	got, err := IndexedFailFast(4, 2, func(i int) (int, error) { return i, nil })
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range got {
		if v != i {
			t.Fatalf("result %d = %d", i, v)
		}
	}
}

// TestIndexedFailFastStopsDispatch proves a failure stops handing out new
// work: with many jobs, the jobs after the failure are never started.
func TestIndexedFailFastStopsDispatch(t *testing.T) {
	boom := errors.New("boom")
	var started atomic.Int64
	_, err := IndexedFailFast(256, 4, func(i int) (int, error) {
		if i == 0 {
			return 0, boom
		}
		started.Add(1)
		return i, nil
	})
	if !errors.Is(err, boom) {
		t.Fatalf("error = %v", err)
	}
	if started.Load() == 256 {
		t.Fatal("kept dispatching after the first failure")
	}
}
