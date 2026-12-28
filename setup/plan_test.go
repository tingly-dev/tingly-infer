package setup

import (
	"context"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/catalog"
	"github.com/tingly-dev/tingly-infer/internal/llamapack"
	"github.com/tingly-dev/tingly-infer/internal/mlxpack"
	"github.com/tingly-dev/tingly-infer/internal/sdcpppack"
	"github.com/tingly-dev/tingly-infer/internal/whisperpack"
)

// TestRuntimeResolutionMatrix pins which runtime targets each OS/arch/profile
// combination resolves to, including unsupported platforms.
func TestRuntimeResolutionMatrix(t *testing.T) {
	cases := []struct {
		runtime   Runtime
		goos      string
		goarch    string
		profile   string
		supported bool
		target    string
		version   string
		relDir    string
	}{
		{RuntimeLlama, "linux", "amd64", "cpu", true, "linux-amd64-cpu", llamapack.Version, filepath.Join(llamapack.Version, "linux-amd64-cpu")},
		{RuntimeLlama, "linux", "amd64", "amd", true, "linux-amd64-amd", llamapack.Version, filepath.Join(llamapack.Version, "linux-amd64-amd")},
		{RuntimeLlama, "linux", "amd64", "cuda", true, "linux-amd64-cuda", llamapack.Version, filepath.Join(llamapack.Version, "linux-amd64-cuda")},
		{RuntimeLlama, "linux", "arm64", "cpu", true, "linux-arm64-cpu", llamapack.Version, filepath.Join(llamapack.Version, "linux-arm64-cpu")},
		{RuntimeLlama, "windows", "amd64", "cpu", true, "windows-amd64-cpu", llamapack.Version, filepath.Join(llamapack.Version, "windows-amd64-cpu")},
		{RuntimeLlama, "windows", "amd64", "cuda", true, "windows-amd64-cuda", llamapack.Version, filepath.Join(llamapack.Version, "windows-amd64-cuda")},
		{RuntimeLlama, "darwin", "arm64", "metal", true, "darwin-arm64-metal", llamapack.Version, filepath.Join(llamapack.Version, "darwin-arm64-metal")},
		// An empty profile for another platform: Apple Silicon defaults to Metal.
		{RuntimeLlama, "darwin", "arm64", "", true, "darwin-arm64-metal", llamapack.Version, filepath.Join(llamapack.Version, "darwin-arm64-metal")},
		// Upstream stopped publishing macOS x64 archives.
		{RuntimeLlama, "darwin", "amd64", "cpu", false, "darwin-amd64-cpu", llamapack.Version, filepath.Join(llamapack.Version, "darwin-amd64-cpu")},
		{RuntimeLlama, "linux", "amd64", "tpu", false, "linux-amd64-tpu", llamapack.Version, filepath.Join(llamapack.Version, "linux-amd64-tpu")},

		{RuntimeWhisper, "linux", "amd64", "cpu", true, "linux-amd64-cpu", whisperpack.Version, filepath.Join("whisper", whisperpack.Version, "linux-amd64-cpu")},
		{RuntimeWhisper, "linux", "arm64", "cpu", true, "linux-arm64-cpu", whisperpack.Version, filepath.Join("whisper", whisperpack.Version, "linux-arm64-cpu")},
		{RuntimeWhisper, "windows", "amd64", "cpu", true, "windows-amd64-cpu", whisperpack.Version, filepath.Join("whisper", whisperpack.Version, "windows-amd64-cpu")},
		// No GPU build pinned: speech and image fall back to the CPU build.
		{RuntimeWhisper, "linux", "amd64", "cuda", true, "linux-amd64-cpu", whisperpack.Version, filepath.Join("whisper", whisperpack.Version, "linux-amd64-cpu")},
		{RuntimeWhisper, "darwin", "arm64", "cpu", false, "darwin-arm64-cpu", whisperpack.Version, filepath.Join("whisper", whisperpack.Version, "darwin-arm64-cpu")},

		{RuntimeSDCPP, "linux", "amd64", "cpu", true, "linux-amd64-cpu", sdcpppack.Version, filepath.Join("sdcpp", sdcpppack.Version, "linux-amd64-cpu")},
		{RuntimeSDCPP, "linux", "amd64", "amd", true, "linux-amd64-amd", sdcpppack.Version, filepath.Join("sdcpp", sdcpppack.Version, "linux-amd64-amd")},
		{RuntimeSDCPP, "darwin", "arm64", "metal", true, "darwin-arm64-metal", sdcpppack.Version, filepath.Join("sdcpp", sdcpppack.Version, "darwin-arm64-metal")},
		{RuntimeSDCPP, "darwin", "arm64", "cpu", true, "darwin-arm64-cpu", sdcpppack.Version, filepath.Join("sdcpp", sdcpppack.Version, "darwin-arm64-cpu")},
		{RuntimeSDCPP, "windows", "amd64", "amd", true, "windows-amd64-amd", sdcpppack.Version, filepath.Join("sdcpp", sdcpppack.Version, "windows-amd64-amd")},
		{RuntimeSDCPP, "linux", "arm64", "cpu", false, "linux-arm64-cpu", sdcpppack.Version, filepath.Join("sdcpp", sdcpppack.Version, "linux-arm64-cpu")},
		{RuntimeSDCPP, "linux", "amd64", "cuda", true, "linux-amd64-cpu", sdcpppack.Version, filepath.Join("sdcpp", sdcpppack.Version, "linux-amd64-cpu")},
		{RuntimeSDCPP, "linux", "arm64", "cuda", false, "linux-arm64-cuda", sdcpppack.Version, filepath.Join("sdcpp", sdcpppack.Version, "linux-arm64-cuda")},

		{RuntimeMLX, "darwin", "arm64", "metal", true, "darwin-arm64", mlxpack.Version, filepath.Join("mlx", mlxpack.Version, "darwin-arm64")},
		{RuntimeMLX, "darwin", "arm64", "cpu", true, "darwin-arm64", mlxpack.Version, filepath.Join("mlx", mlxpack.Version, "darwin-arm64")},
		{RuntimeMLX, "linux", "amd64", "cpu", false, "linux-amd64", mlxpack.Version, filepath.Join("mlx", mlxpack.Version, "linux-amd64")},
	}
	for _, c := range cases {
		name := string(c.runtime) + "/" + c.goos + "-" + c.goarch + "-" + c.profile
		rt, err := PlanRuntime(c.runtime, Host{GOOS: c.goos, GOARCH: c.goarch, Profile: c.profile})
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if rt.Supported != c.supported {
			t.Errorf("%s: Supported=%v, want %v (reason %q)", name, rt.Supported, c.supported, rt.Reason)
		}
		if rt.Target != c.target || rt.Version != c.version || rt.RelDir != c.relDir {
			t.Errorf("%s: got target=%q version=%q rel=%q", name, rt.Target, rt.Version, rt.RelDir)
		}
		if rt.Supported {
			if len(rt.Assets) == 0 {
				t.Errorf("%s: supported runtime has no assets", name)
			}
			if rt.Reason != "" {
				t.Errorf("%s: supported runtime has reason %q", name, rt.Reason)
			}
		} else if rt.Reason == "" {
			t.Errorf("%s: unsupported runtime has no reason", name)
		}
	}
	if _, err := PlanRuntime("bogus", Host{}); err == nil {
		t.Fatal("accepted unknown runtime")
	}
}

func TestPlanModelAndWarnings(t *testing.T) {
	ctx := context.Background()
	plan, err := Plan(ctx, "qwen2.5-0.5b", Host{GOOS: "linux", GOARCH: "amd64", Profile: "cpu", TotalRAM: 16 << 30, AvailableRAM: 8 << 30, RAMKnown: true})
	if err != nil {
		t.Fatal(err)
	}
	if plan.Model.Name != "qwen2.5-0.5b" || plan.RAM.Verdict != catalog.RAMOK {
		t.Fatalf("plan = %+v", plan)
	}
	if len(plan.Files) != 1 || plan.Files[0].RelPath != filepath.Join("models", "qwen2.5-0.5b", "model.gguf") {
		t.Fatalf("files = %+v", plan.Files)
	}
	if len(plan.Runtimes) != 1 || plan.Runtimes[0].Runtime != RuntimeLlama || !plan.Runtimes[0].Required || !plan.Runtimes[0].Supported {
		t.Fatalf("runtimes = %+v", plan.Runtimes)
	}
	if len(plan.Warnings) != 0 {
		t.Fatalf("unexpected warnings: %v", plan.Warnings)
	}

	// A tiny host gets a memory warning.
	small, err := Plan(ctx, "qwen2.5-0.5b", Host{GOOS: "linux", GOARCH: "amd64", Profile: "cpu", TotalRAM: 1 << 30, AvailableRAM: 512 << 20, RAMKnown: true})
	if err != nil {
		t.Fatal(err)
	}
	if small.RAM.Verdict != catalog.RAMInsufficient {
		t.Fatalf("verdict = %s", small.RAM.Verdict)
	}
	if len(small.Warnings) == 0 || !strings.Contains(small.Warnings[0], "memory:") {
		t.Fatalf("warnings = %v", small.Warnings)
	}

	// An unsupported target warns instead of failing.
	unsupported, err := Plan(ctx, "qwen2.5-0.5b", Host{GOOS: "plan9", GOARCH: "mips", Profile: "cpu"})
	if err != nil {
		t.Fatal(err)
	}
	if len(unsupported.Runtimes) != 1 || unsupported.Runtimes[0].Supported {
		t.Fatalf("runtimes = %+v", unsupported.Runtimes)
	}
	if !containsString(unsupported.Warnings, "no pinned llama.cpp runtime for plan9-mips-cpu; continuing without it") {
		t.Fatalf("warnings = %v", unsupported.Warnings)
	}

	// speech uses whisper, image uses stable-diffusion.cpp.
	speech, err := Plan(ctx, "whisper-small", hostLinuxCPU())
	if err != nil {
		t.Fatal(err)
	}
	if speech.Runtimes[0].Runtime != RuntimeWhisper || !speech.Runtimes[0].Required {
		t.Fatalf("speech runtime = %+v", speech.Runtimes[0])
	}
	image, err := Plan(ctx, "sd-turbo", hostLinuxCPU())
	if err != nil {
		t.Fatal(err)
	}
	if image.Runtimes[0].Runtime != RuntimeSDCPP || !image.Runtimes[0].Required {
		t.Fatalf("image runtime = %+v", image.Runtimes[0])
	}
	vision, err := Plan(ctx, "smolvlm-256m", hostLinuxCPU())
	if err != nil {
		t.Fatal(err)
	}
	if vision.Runtimes[0].Runtime != RuntimeLlama || !vision.Runtimes[0].Required {
		t.Fatalf("vision runtime = %+v", vision.Runtimes[0])
	}

	// A zero host detects the running host. The accelerator probe is faked so
	// the result is the same on a CPU-only Linux box, a GPU host and a Mac;
	// TestDetectHostProfile and TestPlanDarwinMetal cover detected GPUs.
	fakeProbe(t, ProfileCPU)
	detected, err := Plan(ctx, "", Host{})
	if err != nil {
		t.Fatal(err)
	}
	if detected.Model.Name != "qwen2.5-0.5b" || detected.Host.GOOS != runtime.GOOS || detected.Host.GOARCH != runtime.GOARCH ||
		detected.Host.Profile != ProfileCPU || !detected.Host.ProfileDetected || detected.Host.Devices != nil {
		t.Fatalf("detected host = %+v", detected.Host)
	}

	if _, err := Plan(ctx, "missing-model", hostLinuxCPU()); err == nil || !strings.Contains(err.Error(), "unknown model") {
		t.Fatalf("err = %v", err)
	}
	darwinSpeech, err := Plan(ctx, "whisper-small", Host{GOOS: "darwin", GOARCH: "arm64", Profile: "cpu"})
	if err != nil {
		t.Fatal(err)
	}
	if len(darwinSpeech.Warnings) == 0 || !strings.Contains(strings.Join(darwinSpeech.Warnings, " "), "LLAMA.md") {
		t.Fatalf("darwin whisper warnings = %v", darwinSpeech.Warnings)
	}
}

func TestPlanFromCatalogCustom(t *testing.T) {
	body := []byte("tiny")
	cat := oneFileCatalog("tiny", catalog.HardwareCPU, body)
	plan, err := PlanFromCatalog(context.Background(), cat, "", hostLinuxCPU())
	if err != nil {
		t.Fatal(err)
	}
	if plan.Model.Name != "tiny" || len(plan.Files) != 1 || plan.Files[0].Repo != "org/tiny" {
		t.Fatalf("plan = %+v", plan)
	}
	for _, f := range plan.Files {
		if f.Size != int64(len(body)) || f.SHA256 != shaHex(body) || f.Revision != testRevision {
			t.Fatalf("file = %+v", f)
		}
	}
}

func containsString(list []string, want string) bool {
	for _, s := range list {
		if s == want {
			return true
		}
	}
	return false
}

// TestPlanDarwinMetal plans for a 32 GB Apple Silicon Mac. On Linux CI the
// darwin host is a foreign platform (no probe; the darwin/arm64 default is
// metal); on a Mac the faked probe also selects metal. Devices are given so
// both paths plan the same unified-memory device.
func TestPlanDarwinMetal(t *testing.T) {
	fakeProbe(t, ProfileMetal, appleDevices(32<<30)...)
	plan, err := Plan(context.Background(), "qwen2.5-0.5b", Host{GOOS: "darwin", GOARCH: "arm64",
		TotalRAM: 32 << 30, AvailableRAM: 20 << 30, Devices: appleDevices(32 << 30)})
	if err != nil {
		t.Fatal(err)
	}
	if plan.Host.Profile != ProfileMetal || plan.Runtimes[0].Target != "darwin-arm64-metal" || !plan.Runtimes[0].Supported {
		t.Fatalf("host = %+v, runtime = %+v", plan.Host, plan.Runtimes[0])
	}
	if plan.RAM.Verdict != catalog.RAMOK || plan.Device.Level != infer.FitDevice || plan.Fit.Verdict != FitOK || plan.Fit.Summary != "runs on MTL0" {
		t.Fatalf("ram = %+v, device = %+v, fit = %+v", plan.RAM, plan.Device, plan.Fit)
	}
	if d := plan.Host.Devices[0]; d.ID != "local/host/mtl0" || d.PhysicalID != "" {
		// Apple's GPU has no PCI bus id; the name-derived ID matches the
		// runtime's local/ggml/mtl0 fallback.
		t.Fatalf("device = %+v", d)
	}
}
