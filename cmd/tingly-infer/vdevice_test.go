package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestVDeviceCommand(t *testing.T) {
	var out bytes.Buffer
	if err := runVDevice([]string{"list"}, &out); err != nil || !strings.Contains(out.String(), "2x-rtx4090-pcie4") {
		t.Fatal(out.String(), err)
	}
	out.Reset()
	if err := runVDevice([]string{"show", "rtx4060-8g-32g", "-json"}, &out); err != nil || !strings.Contains(out.String(), `"free_bytes"`) {
		t.Fatal(out.String(), err)
	}
	path := filepath.Join(t.TempDir(), "s.yaml")
	if err := os.WriteFile(path, []byte("extends: 2x-rtx4090-pcie4\nfaults:\n  - {kind: device-lost, device: CUDA1, at: 10m}\n  - {kind: oom, device: CUDA0, afterAllocs: 3}\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	out.Reset()
	if err := runVDevice([]string{"faults", path, "-until", "5m"}, &out); err != nil || strings.Contains(out.String(), "device-lost") || !strings.Contains(out.String(), "epoch at 5m0s: 0") {
		t.Fatal(out.String(), err)
	}
	out.Reset()
	if err := runVDevice([]string{"faults", path, "-until", "11m"}, &out); err != nil || !strings.Contains(out.String(), `"kind":"device-lost"`) || !strings.Contains(out.String(), "waits for a workload: oom") {
		t.Fatal(out.String(), err)
	}
	for _, bad := range [][]string{nil, {"run"}, {"show"}, {"show", "nope"}} {
		if err := runVDevice(bad, &out); err == nil {
			t.Errorf("%v accepted", bad)
		}
	}
}
