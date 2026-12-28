package runtime

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
	vdev "github.com/tingly-dev/tingly-infer/internal/vdevice"
)

// TestVDeviceIsolatedWorker runs the simulated engine inside real isolated
// worker processes: a worker-crash fault is a real exit the supervisor
// restarts from, a worker-hang trips the watchdog, and the host's Sim holds
// the placement's memory for the worker's lifetime. It needs only a GGUF
// header (no llama.cpp library).
func TestVDeviceIsolatedWorker(t *testing.T) {
	path := testassets.Getenv("TINGLY_QWEN")
	if path == "" {
		testassets.Skip(t, "set TINGLY_QWEN to a GGUF (only its header and tokenizer are read)")
	}
	scenario := filepath.Join(t.TempDir(), "crashy.yaml")
	if err := os.WriteFile(scenario, []byte(`
extends: 2x-rtx4090-pcie4
name: crashy
timeScale: 0.001
faults:
  - {kind: worker-crash, afterSteps: 3}
`), 0o600); err != nil {
		t.Fatal(err)
	}
	opts := CPUOptions{VDevice: scenario, OffloadLayers: -1, Devices: "CUDA0", Context: 1024,
		Isolation: &Isolation{HangTimeout: 2 * time.Second, MaxBackoff: 200 * time.Millisecond}}
	r, err := Open(path, opts)
	if err != nil {
		t.Fatal(err)
	}
	host, err := vdev.Shared(scenario)
	if err != nil {
		t.Fatal(err)
	}
	if d, _, _ := host.Device("CUDA0"); d.UsedBytes == 0 {
		t.Fatal("the host did not charge the worker's placement")
	}
	if st := r.Status(); st.Backend != "sim" || st.Worker == nil {
		t.Fatalf("%+v", st)
	}
	if p := r.Status().Placement; p == nil || len(p.Devices) != 1 || p.Devices[0].MeasuredMiB == 0 || p.Devices[0].MeasuredMiB > 2*p.Devices[0].EstimatedMiB+1 || p.Devices[0].FreeAfterMiB == 0 {
		t.Fatalf("host-measured placement: %+v", p)
	}
	msgs := say("hello")
	_, err = r.Chat(t.Context(), msgs, contracts.ChatOptions{MaxTokens: 8}, nil)
	if !errors.Is(err, ErrWorker) || !strings.Contains(err.Error(), "exit status 3") {
		t.Fatal("expected a real worker exit:", err)
	}
	// The restarted worker (life 1) runs without the crash fault.
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	res, err := r.Chat(ctx, msgs, contracts.ChatOptions{MaxTokens: 8}, nil)
	if err != nil || res.CompletionTokens != 8 {
		t.Fatal(res, err)
	}
	if st := r.Status(); st.Worker.Crashes != 1 || st.Worker.Restarts != 1 {
		t.Fatalf("%+v", st.Worker)
	}
	r.Close()
	if d, _, _ := host.Device("CUDA0"); d.UsedBytes != 0 {
		t.Fatal("closing the isolated instance kept simulated memory", d.UsedBytes)
	}
}

// TestVDeviceIsolatedHang: a worker-hang ignores cancellation inside the
// worker, so the host's watchdog kills and restarts it.
func TestVDeviceIsolatedHang(t *testing.T) {
	path := testassets.Getenv("TINGLY_QWEN")
	if path == "" {
		testassets.Skip(t, "set TINGLY_QWEN to a GGUF (only its header and tokenizer are read)")
	}
	scenario := filepath.Join(t.TempDir(), "hangs.yaml")
	if err := os.WriteFile(scenario, []byte("extends: cpu-laptop-16g\ntimeScale: 0.001\nfaults:\n  - {kind: worker-hang, afterSteps: 2}\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	r, err := Open(path, CPUOptions{VDevice: scenario, Context: 1024, Isolation: &Isolation{HangTimeout: 500 * time.Millisecond, MaxBackoff: 200 * time.Millisecond}})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	started := time.Now()
	_, err = r.Chat(t.Context(), say("hello"), contracts.ChatOptions{MaxTokens: 8}, nil)
	if !errors.Is(err, ErrWorker) || !strings.Contains(err.Error(), "hung") || time.Since(started) > 20*time.Second {
		t.Fatal(err, time.Since(started))
	}
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	if _, err := r.Chat(ctx, say("hello"), contracts.ChatOptions{MaxTokens: 8}, nil); err != nil {
		t.Fatal(err)
	}
	if st := r.Status(); st.Worker.Hangs != 1 {
		t.Fatalf("%+v", st.Worker)
	}
}

// TestVDeviceIsolationRefs: an isolated worker cannot reach a Sim registered
// in the host process.
func TestVDeviceIsolationRefs(t *testing.T) {
	if _, err := vdev.Portable("2x-rtx4090-pcie4"); err != nil {
		t.Fatal(err)
	}
	if _, err := vdev.Portable("registered-only"); err == nil {
		t.Fatal("in-process name accepted for a worker")
	}
}
