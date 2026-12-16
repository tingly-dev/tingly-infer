// Package parallel runs independent, CPU-bound jobs on a small bounded number
// of goroutines. It exists so component hashing does not saturate the host and
// so callers keep deterministic error order.
package parallel

import (
	"runtime"
	"sync"
	"sync/atomic"
)

// Workers bounds how many independent files are hashed at once. Digest
// throughput is CPU-bound per file, so a few workers recover most of the wall
// time of a multi-component model without saturating the host.
func Workers(n int) int {
	return max(1, min(n, min(runtime.GOMAXPROCS(0), 4)))
}

// Indexed runs job for every index on at most limit goroutines and returns the
// results in input order. The first error in index order wins, so a parallel
// and a sequential run report the same failure.
func Indexed[T any](n, limit int, job func(i int) (T, error)) ([]T, error) {
	if n == 0 {
		return nil, nil
	}
	out := make([]T, n)
	errs := make([]error, n)
	workers := Workers(min(n, max(1, limit)))
	jobs := make(chan int)
	var wg sync.WaitGroup
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range jobs {
				out[i], errs[i] = job(i)
			}
		}()
	}
	for i := 0; i < n; i++ {
		jobs <- i
	}
	close(jobs)
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

// IndexedFailFast is Indexed but stops starting new jobs after the first job
// fails. Jobs already running finish and are joined, so no caller-visible
// goroutine outlives the call; up to Workers(n) extra jobs may still start
// because dispatch and failure race. Like Indexed it returns a nil result slice
// with an error; callers that need results from the jobs that did run must
// capture them in their own buffer.
func IndexedFailFast[T any](n, limit int, job func(i int) (T, error)) ([]T, error) {
	if n == 0 {
		return nil, nil
	}
	out := make([]T, n)
	errs := make([]error, n)
	var stop atomic.Bool
	workers := Workers(min(n, max(1, limit)))
	jobs := make(chan int)
	var wg sync.WaitGroup
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range jobs {
				out[i], errs[i] = job(i)
				if errs[i] != nil {
					stop.Store(true)
				}
			}
		}()
	}
	dispatched := 0
	for i := 0; i < n; i++ {
		if stop.Load() {
			break
		}
		jobs <- i
		dispatched++
	}
	close(jobs)
	wg.Wait()
	for _, err := range errs[:dispatched] {
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}
