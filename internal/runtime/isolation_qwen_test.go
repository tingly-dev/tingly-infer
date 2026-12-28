package runtime

import (
	"errors"
	"slices"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
)

// TestIsolatedQwen compares in-process and isolated llama.cpp on real
// weights: identical greedy output, the streamed inter-token latency seen by
// the caller, KV session reuse inside the worker, and recovery after the
// worker is killed mid-stream.
func TestIsolatedQwen(t *testing.T) {
	path, lib := testassets.Getenv("TINGLY_QWEN"), testassets.Getenv("YZMA_LIB")
	if path == "" || lib == "" {
		testassets.Skip(t, "set TINGLY_QWEN and YZMA_LIB")
	}
	base := CPUOptions{Backend: "llama", Library: lib, Context: 1024, Sessions: 1}
	local, err := Open(path, base)
	if err != nil {
		t.Fatal(err)
	}
	defer local.Close()
	iso := base
	iso.Isolation = &Isolation{}
	remote, err := Open(path, iso)
	if err != nil {
		t.Fatal(err)
	}
	defer remote.Close()

	msgs := say("Count from 1 to 40, separated by commas.")
	opt := contracts.ChatOptions{MaxTokens: 96}
	// gap streams one request and returns its text and mean inter-token gap.
	gap := func(r *Runtime) (string, time.Duration) {
		var stamps []time.Time
		res, err := r.Chat(t.Context(), msgs, opt, func(string) error { stamps = append(stamps, time.Now()); return nil })
		if err != nil || len(stamps) < 8 {
			t.Fatal(res, err)
		}
		return res.Text, stamps[len(stamps)-1].Sub(stamps[0]) / time.Duration(len(stamps)-1)
	}
	var localGaps, remoteGaps []time.Duration
	for range 5 {
		a, la := gap(local)
		b, rb := gap(remote)
		if a != b {
			t.Fatalf("outputs differ:\nin-process %q\nisolated   %q", a, b)
		}
		localGaps, remoteGaps = append(localGaps, la), append(remoteGaps, rb)
	}
	slices.Sort(localGaps)
	slices.Sort(remoteGaps)
	l, r := localGaps[2], remoteGaps[2]
	t.Logf("median inter-token gap: in-process %v, isolated %v, overhead %+.1f%%", l, r, 100*(float64(r)/float64(l)-1))
	lm, rm := local.Metrics(), remote.Metrics()
	t.Logf("mean TTFT: in-process %.1f ms, isolated %.1f ms", lm.TTFT/float64(lm.FirstTokens), rm.TTFT/float64(rm.FirstTokens))

	// The session's KV lives in the worker and is reused there.
	first, key, err := remote.ChatSession(t.Context(), "tb", "", say("Name a primary color."), contracts.ChatOptions{MaxTokens: 8}, nil)
	if err != nil {
		t.Fatal(err)
	}
	turn := append(say("Name a primary color."), contracts.Message{Role: "assistant", Content: first.Text}, contracts.Message{Role: "user", Content: "Another one?"})
	second, _, err := remote.ChatSession(t.Context(), "tb", key, turn, contracts.ChatOptions{MaxTokens: 8}, nil)
	if err != nil || second.CachedTokens == 0 {
		t.Fatalf("no KV reuse in the worker: %+v %v", second, err)
	}

	// Kill the worker mid-stream, as a native crash would.
	n := 0
	_, err = remote.Chat(t.Context(), msgs, opt, func(string) error {
		if n++; n == 4 {
			remote.ep.remote.worker.Kill()
		}
		return nil
	})
	if !errors.Is(err, ErrWorker) {
		t.Fatal(err)
	}
	a, _ := gap(local)
	b, _ := gap(remote)
	if a != b {
		t.Fatalf("output after restart differs: %q %q", a, b)
	}
	if st := remote.Status(); st.Worker.Crashes != 1 || st.Worker.Restarts != 1 {
		t.Fatalf("%+v", st.Worker)
	}
}
