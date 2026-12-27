package setup

import (
	"bufio"
	"bytes"
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/internal/llamapack"
	"github.com/tingly-dev/tingly-infer/internal/placement"
)

// Profiles name the native acceleration target of a runtime.
const (
	ProfileCPU   = "cpu"
	ProfileCUDA  = "cuda"
	ProfileAMD   = "amd" // the Vulkan llama.cpp build, used for AMD GPUs
	ProfileMetal = "metal"
)

// Device sources, noted in Device.Description.
const (
	// DeviceSourceProbe is a pre-install system probe: nvidia-smi, amdgpu
	// sysfs or the Apple Silicon unified memory size. Names are labels; the
	// runtime may number devices differently.
	DeviceSourceProbe = "probe"
	// DeviceSourceRuntime is llama.cpp enumeration from an installed runtime.
	DeviceSourceRuntime = "runtime"
)

// probe is the cheap pre-install accelerator probe, replaceable in tests.
// It must not load a native library.
var probe = probeAccelerators

// probeTimeout bounds nvidia-smi.
const probeTimeout = 3 * time.Second

// detect fills Profile and Devices for the running platform when Profile is
// empty. The detected profile is used only when llama.cpp publishes a pinned
// runtime for it; otherwise the host stays on cpu. Other platforms keep the
// static defaults of resolved.
func (h Host) detect() Host {
	if h.Profile != "" {
		return h
	}
	if (h.GOOS != "" && h.GOOS != runtime.GOOS) || (h.GOARCH != "" && h.GOARCH != runtime.GOARCH) {
		return h
	}
	goos, goarch := runtime.GOOS, runtime.GOARCH
	profile, devices := probe(goos, goarch, h.TotalRAM)
	if profile == "" {
		profile = ProfileCPU
	}
	if _, ok := llamapack.AssetsFor(goos + "-" + goarch + "-" + profile); !ok {
		profile, devices = ProfileCPU, nil
	}
	h.Profile = profile
	h.ProfileDetected = true
	if h.Devices == nil {
		h.Devices = devices
	}
	return h
}

// probeAccelerators returns the acceleration profile and the devices it can
// see without native libraries. It never fails: an inconclusive probe
// returns cpu and no devices.
func probeAccelerators(goos, goarch string, totalRAM uint64) (string, []infer.Device) {
	switch goos {
	case "darwin":
		if goarch != "arm64" {
			return ProfileCPU, nil
		}
		return ProfileMetal, appleDevices(totalRAM)
	case "linux":
		if devices, ok := nvidiaDevices(); ok {
			return ProfileCUDA, devices
		}
		if fileExists("/proc/driver/nvidia/version") {
			return ProfileCUDA, nil
		}
		if devices := amdgpuDevices("/sys/class/drm"); len(devices) > 0 {
			return ProfileAMD, devices
		}
	case "windows":
		if devices, ok := nvidiaDevices(); ok {
			return ProfileCUDA, devices
		}
		if root := os.Getenv("SystemRoot"); root != "" && fileExists(filepath.Join(root, "System32", "nvcuda.dll")) {
			return ProfileCUDA, nil
		}
	}
	return ProfileCPU, nil
}

// appleDevices models Apple Silicon's GPU as one unified-memory device sized
// like Metal's recommendedMaxWorkingSetSize, which llama.cpp reports as the
// MTL0 memory: about two thirds of physical memory up to 36 GB (21.3 GiB on
// a 32 GB Mac) and three quarters above [inferred from macOS defaults].
func appleDevices(totalRAM uint64) []infer.Device {
	if totalRAM == 0 {
		return nil
	}
	limit := totalRAM / 4 * 3
	if totalRAM <= 36<<30 {
		limit = totalRAM / 3 * 2
	}
	return []infer.Device{{
		ID: placement.DeviceID(placement.LocalNode, placement.ProviderHost, "mtl0"), Name: "MTL0", Backend: "Metal", Kind: "unified",
		Description: "Apple Silicon GPU (unified memory, " + DeviceSourceProbe + ")",
		TotalBytes:  limit, FreeBytes: limit,
	}}
}

// nvidiaDevices queries nvidia-smi, which ships with the NVIDIA driver on
// Linux and Windows. ok is false when nvidia-smi is missing or fails.
func nvidiaDevices() ([]infer.Device, bool) {
	path, err := exec.LookPath("nvidia-smi")
	if err != nil {
		return nil, false
	}
	ctx, cancel := context.WithTimeout(context.Background(), probeTimeout)
	defer cancel()
	out, err := exec.CommandContext(ctx, path, "--query-gpu=index,name,pci.bus_id,memory.total,memory.free", "--format=csv,noheader,nounits").Output()
	if err != nil {
		return nil, false
	}
	devices := parseNvidiaSMI(out)
	return devices, len(devices) > 0
}

// parseNvidiaSMI parses "index, name, pci.bus_id, total MiB, free MiB" rows.
func parseNvidiaSMI(out []byte) []infer.Device {
	var devices []infer.Device
	sc := bufio.NewScanner(bytes.NewReader(out))
	for sc.Scan() {
		f := strings.Split(sc.Text(), ",")
		if len(f) != 5 {
			continue
		}
		for i := range f {
			f[i] = strings.TrimSpace(f[i])
		}
		total, err1 := strconv.ParseUint(f[3], 10, 64)
		free, err2 := strconv.ParseUint(f[4], 10, 64)
		if err1 != nil || err2 != nil || total == 0 {
			continue
		}
		devices = append(devices, infer.Device{
			ID: placement.DeviceID(placement.LocalNode, placement.ProviderHost, normalizePCI(f[2])), PhysicalID: normalizePCI(f[2]), Name: "CUDA" + f[0], Backend: "CUDA", Kind: "gpu",
			Description: f[1] + " (" + DeviceSourceProbe + ")",
			TotalBytes:  total << 20, FreeBytes: min(free, total) << 20,
		})
	}
	return devices
}

// normalizePCI lower-cases a bus id and trims nvidia-smi's 8-digit domain to
// the 4-digit form ggml reports, for example 00000000:01:00.0 -> 0000:01:00.0.
func normalizePCI(id string) string {
	id = strings.ToLower(id)
	if dom, rest, ok := strings.Cut(id, ":"); ok && len(dom) == 8 {
		id = dom[4:] + ":" + rest
	}
	return id
}

// amdgpuDevices reads AMD GPUs and their VRAM from amdgpu sysfs. Integrated
// GPUs with a small carve-out are skipped: the Vulkan runtime is chosen only
// for a card with at least 2 GiB of dedicated memory.
func amdgpuDevices(drm string) []infer.Device {
	cards, _ := filepath.Glob(filepath.Join(drm, "card[0-9]*"))
	slices.Sort(cards)
	var devices []infer.Device
	for _, card := range cards {
		if strings.Contains(filepath.Base(card), "-") {
			continue // connectors such as card0-DP-1
		}
		dev := filepath.Join(card, "device")
		if strings.TrimSpace(readSmall(filepath.Join(dev, "vendor"))) != "0x1002" {
			continue
		}
		total, err := strconv.ParseUint(strings.TrimSpace(readSmall(filepath.Join(dev, "mem_info_vram_total"))), 10, 64)
		if err != nil || total < 2<<30 {
			continue
		}
		used, _ := strconv.ParseUint(strings.TrimSpace(readSmall(filepath.Join(dev, "mem_info_vram_used"))), 10, 64)
		pci := ""
		if target, err := os.Readlink(dev); err == nil {
			pci = filepath.Base(target)
		}
		id := pci
		if id == "" {
			id = strings.ToLower(filepath.Base(card))
		}
		devices = append(devices, infer.Device{
			ID: placement.DeviceID(placement.LocalNode, placement.ProviderHost, id), PhysicalID: pci, Name: fmt.Sprintf("Vulkan%d", len(devices)), Backend: "Vulkan", Kind: "gpu",
			Description: "AMD GPU " + pci + " (" + DeviceSourceProbe + ")",
			TotalBytes:  total, FreeBytes: total - min(used, total),
		})
	}
	return devices
}

func readSmall(path string) string {
	f, err := os.Open(path)
	if err != nil {
		return ""
	}
	defer f.Close()
	buf := make([]byte, 64)
	n, _ := f.Read(buf)
	return string(buf[:n])
}

func fileExists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}

// RuntimeDevices enumerates devices through an installed llama.cpp runtime
// (Result.RuntimeDir(RuntimeLlama)). It loads the native library into this
// process, so call it only for a runtime you trust and are about to use;
// it reports exact engine names and free memory, unlike the pre-install
// probe. Assign the result to Host.Devices and re-plan.
func RuntimeDevices(lib string) ([]infer.Device, error) {
	if lib == "" {
		return nil, fmt.Errorf("setup: no llama.cpp runtime directory")
	}
	return infer.LlamaDevices(lib)
}
