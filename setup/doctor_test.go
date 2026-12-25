package setup

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/catalog"
	"github.com/tingly-dev/tingly-infer/internal/llamapack"
	"github.com/tingly-dev/tingly-infer/internal/sdcpppack"
	"github.com/tingly-dev/tingly-infer/internal/whisperpack"
)

func installFakeLlama(t *testing.T, dir string) string {
	t.Helper()
	target := "linux-amd64-cpu"
	rt := filepath.Join(dir, "lib", llamapack.Version, target)
	if err := os.MkdirAll(rt, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(rt, "libllama.so"), []byte("llama"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := llamapack.Seal(rt, target); err != nil {
		t.Fatal(err)
	}
	return rt
}

func writeModelFile(t *testing.T, dir string, plan *ModelPlan, body []byte) string {
	t.Helper()
	dest := filepath.Join(dir, plan.Files[0].RelPath)
	if err := os.MkdirAll(filepath.Dir(dest), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(dest, body, 0o644); err != nil {
		t.Fatal(err)
	}
	return dest
}

func TestDoctorReportsInstalledAndDamage(t *testing.T) {
	body := []byte("installed-model-bytes")
	cat := oneFileCatalog("tiny", catalog.HardwareCPU, body)
	plan, err := PlanFromCatalog(context.Background(), cat, "tiny", hostLinuxCPU())
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	dest := writeModelFile(t, dir, plan, body)
	rt := installFakeLlama(t, dir)

	rep, err := Doctor(context.Background(), plan, Options{Dir: dir})
	if err != nil {
		t.Fatal(err)
	}
	if !rep.OK || len(rep.Errors) != 0 || len(rep.Warnings) != 0 {
		t.Fatalf("report = %+v", rep)
	}
	if rep.Files[0].State != StatePresent || rep.Files[0].Path != dest {
		t.Fatalf("file status = %+v", rep.Files[0])
	}
	if rep.Runtimes[0].State != StatePresent || rep.Runtimes[0].Dir != rt {
		t.Fatalf("runtime status = %+v", rep.Runtimes[0])
	}

	// Tampered file.
	if err := os.WriteFile(dest, []byte("tampered"), 0o644); err != nil {
		t.Fatal(err)
	}
	rep, err = Doctor(context.Background(), plan, Options{Dir: dir})
	if err != nil {
		t.Fatal(err)
	}
	if rep.OK || rep.Files[0].State != StateMismatch || !strings.Contains(strings.Join(rep.Errors, ";"), "model") {
		t.Fatalf("tampered report = %+v", rep)
	}
	if err := os.WriteFile(dest, body, 0o644); err != nil {
		t.Fatal(err)
	}

	// Missing file.
	if err := os.Remove(dest); err != nil {
		t.Fatal(err)
	}
	rep, err = Doctor(context.Background(), plan, Options{Dir: dir})
	if err != nil {
		t.Fatal(err)
	}
	if rep.OK || rep.Files[0].State != StateMissing {
		t.Fatalf("missing file report = %+v", rep)
	}
	writeModelFile(t, dir, plan, body)

	// Corrupted runtime.
	if err := os.WriteFile(filepath.Join(rt, "libllama.so"), []byte("bad"), 0o644); err != nil {
		t.Fatal(err)
	}
	rep, err = Doctor(context.Background(), plan, Options{Dir: dir})
	if err != nil {
		t.Fatal(err)
	}
	if rep.OK || rep.Runtimes[0].State != StateInvalid {
		t.Fatalf("corrupted runtime report = %+v", rep)
	}
}

func TestDoctorReportsOutdatedRuntime(t *testing.T) {
	body := []byte("tiny-model-bytes")
	cat := oneFileCatalog("tiny", catalog.HardwareVision, body)
	plan, err := PlanFromCatalog(context.Background(), cat, "tiny", hostLinuxCPU())
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	writeModelFile(t, dir, plan, body)
	old := filepath.Join(dir, "lib", "b00001", "linux-amd64-cpu")
	if err := os.MkdirAll(old, 0o755); err != nil {
		t.Fatal(err)
	}
	rep, err := Doctor(context.Background(), plan, Options{Dir: dir})
	if err != nil {
		t.Fatal(err)
	}
	if rep.OK || rep.Runtimes[0].State != StateOutdated {
		t.Fatalf("report = %+v (runtime %+v)", rep, rep.Runtimes[0])
	}
	if !strings.Contains(rep.Runtimes[0].Detail, "b00001") || !strings.Contains(rep.Runtimes[0].Detail, llamapack.Version) {
		t.Fatalf("detail = %q", rep.Runtimes[0].Detail)
	}
}

func TestDoctorUnsupportedRuntimeIsWarning(t *testing.T) {
	body := []byte("tiny-model-bytes")
	cat := oneFileCatalog("tiny", catalog.HardwareCPU, body)
	plan, err := PlanFromCatalog(context.Background(), cat, "tiny", Host{GOOS: "plan9", GOARCH: "mips", Profile: "cpu"})
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	writeModelFile(t, dir, plan, body)
	rep, err := Doctor(context.Background(), plan, Options{Dir: dir})
	if err != nil {
		t.Fatal(err)
	}
	if !rep.OK {
		t.Fatalf("unsupported runtime should be a warning, got errors %v", rep.Errors)
	}
	if rep.Runtimes[0].State != StateUnsupported || len(rep.Warnings) == 0 {
		t.Fatalf("report = %+v", rep)
	}
}

func TestCheckRuntimeOtherPacks(t *testing.T) {
	dir := t.TempDir()
	const target = "linux-amd64-cpu"
	// whisper
	wdir := filepath.Join(dir, "lib", "whisper", whisperpack.Version, target)
	if err := os.MkdirAll(wdir, 0o755); err != nil {
		t.Fatal(err)
	}
	for name, body := range map[string]string{"libwhisper.so": "w", "libggml.so": "g"} {
		if err := os.WriteFile(filepath.Join(wdir, name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := whisperpack.Seal(wdir, target); err != nil {
		t.Fatal(err)
	}
	// sdcpp
	sdir := filepath.Join(dir, "lib", "sdcpp", sdcpppack.Version, target)
	if err := os.MkdirAll(sdir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(sdir, "libstable-diffusion.so"), []byte("sd"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := sdcpppack.Seal(sdir, target); err != nil {
		t.Fatal(err)
	}

	for _, kind := range []Runtime{RuntimeWhisper, RuntimeSDCPP} {
		rt, err := PlanRuntime(kind, hostLinuxCPU())
		if err != nil {
			t.Fatal(err)
		}
		st := CheckRuntime(rt, Options{Dir: dir})
		if st.State != StatePresent {
			t.Errorf("%s status = %+v", kind, st)
		}
	}
	// Missing directory reports missing.
	st := CheckRuntime(RuntimePlan{Runtime: RuntimeLlama, Version: llamapack.Version, Target: target, RelDir: filepath.Join("missingver", target), Supported: true, Required: true}, Options{Dir: dir})
	if st.State != StateMissing {
		t.Fatalf("missing status = %+v", st)
	}
}

func TestRemoveOwnedResourcesOnly(t *testing.T) {
	body := []byte("removable-model-bytes")
	cat := oneFileCatalog("tiny", catalog.HardwareCPU, body)
	plan, err := PlanFromCatalog(context.Background(), cat, "tiny", hostLinuxCPU())
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	dest := writeModelFile(t, dir, plan, body)
	extra := filepath.Join(filepath.Dir(dest), "notes.txt")
	if err := os.WriteFile(extra, []byte("keep"), 0o644); err != nil {
		t.Fatal(err)
	}
	rt := installFakeLlama(t, dir)
	cache := t.TempDir()
	sentinel := filepath.Join(cache, "keep")
	if err := os.WriteFile(sentinel, []byte("cache"), 0o644); err != nil {
		t.Fatal(err)
	}

	removed, err := Remove(context.Background(), plan, Options{Dir: dir, CacheDir: cache})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(dest); !os.IsNotExist(err) {
		t.Fatal("model file was not removed")
	}
	if _, err := os.Stat(extra); err != nil {
		t.Fatal("Remove deleted a file it does not own")
	}
	if _, err := os.Stat(rt); err != nil {
		t.Fatal("Remove deleted the shared runtime by default")
	}
	if _, err := os.Stat(sentinel); err != nil {
		t.Fatal("Remove touched the HF cache")
	}
	if len(removed) != 1 {
		t.Fatalf("removed = %v", removed)
	}
	removed, err = Remove(context.Background(), plan, Options{Dir: dir, CacheDir: cache, RemoveRuntimes: true})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(rt); !os.IsNotExist(err) {
		t.Fatal("runtime directory was not removed with RemoveRuntimes")
	}
	if len(removed) != 1 {
		t.Fatalf("RemoveRuntimes removed = %v", removed)
	}

	// A path escaping the install root is refused.
	bad := &ModelPlan{Model: plan.Model, Files: []FilePlan{{Role: catalog.RoleWeights, RelPath: "../outside"}}}
	if _, err := Remove(context.Background(), bad, Options{Dir: dir}); err == nil || !strings.Contains(err.Error(), "refusing") {
		t.Fatalf("escaping path error = %v", err)
	}
	badRT := &ModelPlan{Model: plan.Model, Runtimes: []RuntimePlan{{Runtime: RuntimeLlama, Version: "x", Target: "y", RelDir: "../../escape", Supported: true}}}
	if _, err := Remove(context.Background(), badRT, Options{Dir: dir, RemoveRuntimes: true}); err == nil || !strings.Contains(err.Error(), "refusing") {
		t.Fatalf("escaping runtime error = %v", err)
	}
	badModel := &ModelPlan{Model: catalog.Model{Name: "../../outside"}}
	if _, err := Remove(context.Background(), badModel, Options{Dir: dir}); err == nil || !strings.Contains(err.Error(), "refusing") {
		t.Fatalf("escaping model name error = %v", err)
	}
}

func TestModelConfigVariants(t *testing.T) {
	// Vision text model: projector and llama library are wired.
	vision := &Result{
		Model:     catalog.Model{Name: "vlm", Hardware: catalog.HardwareVision},
		Path:      "/models/vlm/model.gguf",
		Projector: "/models/vlm/mmproj.gguf",
		Runtimes:  []RuntimeResult{{Runtime: RuntimeLlama, Dir: "/lib/llama", State: StatePresent}},
	}
	cfg, err := vision.ModelConfig("")
	if err != nil {
		t.Fatal(err)
	}
	if cfg.ID != "vlm" || cfg.Path != vision.Path || cfg.Options.Library != "/lib/llama" || cfg.Options.MMProj != vision.Projector {
		t.Fatalf("vision config = %+v", cfg)
	}
	// Vision without llama runtime is an error.
	vision.Runtimes = nil
	if _, err := vision.ModelConfig("vlm"); err == nil {
		t.Fatal("vision model accepted a missing llama runtime")
	}

	// CPU chat model without a runtime falls back to GoInfer.
	cpu := &Result{
		Model:    catalog.Model{Name: "chat", Hardware: catalog.HardwareCPU},
		Path:     "/models/chat/model.gguf",
		Runtimes: []RuntimeResult{{Runtime: RuntimeLlama, State: StateSkipped}},
	}
	cfg, err = cpu.ModelConfig("local-chat")
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Options.Library != "" || cfg.Path != cpu.Path {
		t.Fatalf("cpu config = %+v", cfg)
	}

	// Speech.
	speech := &Result{
		Model:    catalog.Model{Name: "whisper", Hardware: catalog.HardwareSpeech},
		Path:     "/models/whisper/model.bin",
		Runtimes: []RuntimeResult{{Runtime: RuntimeWhisper, Dir: "/lib/whisper", State: StateInstalled}},
	}
	cfg, err = speech.ModelConfig("whisper")
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Speech == nil || cfg.Speech.Path != speech.Path || cfg.Speech.Library != "/lib/whisper" {
		t.Fatalf("speech config = %+v", cfg.Speech)
	}
	speech.Runtimes = nil
	if _, err := speech.ModelConfig("whisper"); err == nil {
		t.Fatal("speech model accepted a missing whisper runtime")
	}

	// Image with components.
	image := &Result{
		Model: catalog.Model{Name: "sd", Hardware: catalog.HardwareImage},
		Path:  "/models/sd/diffusion.gguf",
		Files: []FileResult{
			{Role: catalog.RoleDiffusion, Path: "/models/sd/diffusion.gguf"},
			{Role: catalog.RoleTextEncoder, Path: "/models/sd/te.gguf"},
			{Role: catalog.RoleVAE, Path: "/models/sd/vae.gguf"},
			{Role: catalog.RoleVision, Path: "/models/sd/vision.gguf"},
		},
		Runtimes: []RuntimeResult{{Runtime: RuntimeSDCPP, Dir: "/lib/sdcpp", State: StatePresent}},
	}
	cfg, err = image.ModelConfig("sd")
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Image == nil || cfg.Image.Diffusion != image.Path || cfg.Image.Library != "/lib/sdcpp" ||
		cfg.Image.TextEncoder != "/models/sd/te.gguf" || cfg.Image.VAE != "/models/sd/vae.gguf" || cfg.Image.Vision != "/models/sd/vision.gguf" {
		t.Fatalf("image config = %+v", cfg.Image)
	}
	image.Runtimes = nil
	if _, err := image.ModelConfig("sd"); err == nil {
		t.Fatal("image model accepted a missing sd.cpp runtime")
	}

	var nilResult *Result
	if _, err := nilResult.ModelConfig("x"); err == nil {
		t.Fatal("nil result accepted")
	}
}

func TestDoctorCPUFallbackRuntimeIsWarning(t *testing.T) {
	body := []byte("tiny-model-bytes")
	cat := oneFileCatalog("tiny", catalog.HardwareCPU, body)
	plan, err := PlanFromCatalog(context.Background(), cat, "tiny", hostLinuxCPU())
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	writeModelFile(t, dir, plan, body)
	rep, err := Doctor(context.Background(), plan, Options{Dir: dir})
	if err != nil {
		t.Fatal(err)
	}
	if !rep.OK || len(rep.Errors) != 0 {
		t.Fatalf("CPU model without llama.cpp should be runnable via GoInfer: %+v", rep)
	}
	if rep.Runtimes[0].State != StateMissing || len(rep.Warnings) == 0 {
		t.Fatalf("report = %+v", rep)
	}
}
