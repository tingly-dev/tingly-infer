package evalrun

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/hfcache"
	"github.com/tingly-dev/tingly-infer/internal/eval"
	"github.com/tingly-dev/tingly-infer/internal/llamapack"
	"github.com/tingly-dev/tingly-infer/internal/mlxpack"
	"github.com/tingly-dev/tingly-infer/internal/sdcpppack"
)

func mustSuite(t *testing.T, src string) *eval.Suite {
	t.Helper()
	s, err := eval.Parse([]byte(src))
	if err != nil {
		t.Fatalf("parse suite: %v", err)
	}
	return s
}

func textSuite(t *testing.T) *eval.Suite {
	return mustSuite(t, `suite: text
version: 1
models: {catalog: qwen2.5-0.5b}
cases:
  - id: q
    tags: [text]
    messages: [{role: user, content: hi}]
    checks: [{type: contains, name: hi, value: hi}]
`)
}

func embedSuite(t *testing.T) *eval.Suite {
	return mustSuite(t, `suite: embed
version: 1
models: {catalog: bge-small}
cases:
  - id: e
    tags: [embed]
    kind: embed
    texts: [hello]
    checks: [{type: numeric, name: count, field: count, target: 1, tolerance: 0}]
`)
}

func visionSuite(t *testing.T) *eval.Suite {
	return mustSuite(t, `suite: vision
version: 1
models: {catalog: smolvlm-256m, env: TINGLY_VLM, projector_env: TINGLY_MMPROJ}
cases:
  - id: v
    tags: [vision]
    messages: [{role: user, content: hi}]
    checks: [{type: contains, name: hi, value: hi}]
`)
}

func imageSuite(t *testing.T) *eval.Suite {
	return mustSuite(t, `suite: image
version: 1
models: {catalog: sd-turbo}
cases:
  - id: i
    tags: [image]
    kind: image
    prompt: a cat
    width: 64
    height: 64
    steps: 1
    checks: [{type: numeric, name: w, field: width, target: 64, tolerance: 0}]
`)
}

func loraSuite(t *testing.T) *eval.Suite {
	return mustSuite(t, `suite: lora
version: 1
models: {catalog: qwen2.5-0.5b, env: TINGLY_QWEN, adapter_env: TINGLY_TEST_LORA, adapter: astro}
cases:
  - id: l
    tags: [lora]
    messages: [{role: user, content: hi}]
    checks: [{type: contains, name: hi, value: hi}]
`)
}

type fakeState struct {
	installedLlama []string
	installedSDCPP []string
	installedMLX   int
	llamaVerify    map[string]bool
	sdcppVerify    map[string]bool
	mlxVerify      bool
	modelOpts      []eval.ResolveOptions
	resolvedInputs []string
	mlxSpec        string
	mlxRevision    string
	mlxPull        bool
	mlxOffline     bool
	mlxErr         error
	logs           []string
}

func fakeDeps(t *testing.T, platform Platform, root string, env map[string]string, st *fakeState) Deps {
	t.Helper()
	if st.llamaVerify == nil {
		st.llamaVerify = map[string]bool{}
	}
	if st.sdcppVerify == nil {
		st.sdcppVerify = map[string]bool{}
	}
	return Deps{
		Platform: platform,
		Root:     root,
		LookupEnv: func(k string) string {
			if env != nil {
				return env[k]
			}
			return ""
		},
		Logf: func(format string, a ...any) {
			msg := format
			if len(a) > 0 {
				msg = strings.TrimSpace(fmt.Sprintf(format, a...))
			}
			st.logs = append(st.logs, msg)
		},
		ResolveModel: func(ctx context.Context, input string, hints []eval.ModelHint, opts eval.ResolveOptions) (eval.ModelRef, error) {
			st.modelOpts = append(st.modelOpts, opts)
			st.resolvedInputs = append(st.resolvedInputs, input)
			if input == "missing-model" {
				return eval.ModelRef{}, &eval.ModelNotFoundError{Model: input, Detail: "not installed"}
			}
			cat := ""
			if strings.Contains(input, ".") || strings.Contains(input, "-") {
				// Treat known catalog names as catalog models for naming.
				switch input {
				case "qwen2.5-0.5b", "bge-small", "smolvlm-256m", "sd-turbo", "qwen3-0.6b":
					cat = input
				}
			}
			name := input
			if i := strings.LastIndex(name, "/"); i >= 0 {
				name = name[i+1:]
			}
			path := filepath.Join(root, "models", input, "model.gguf")
			if opts.DryRun && opts.Pull {
				path = filepath.Join(root, "models", input, "model.gguf")
			}
			return eval.ModelRef{Name: name, Catalog: cat, Path: path, Source: "fake", Image: cat == "sd-turbo"}, nil
		},
		CatalogIdentity: func(ctx context.Context, input string, hints []eval.ModelHint) string {
			switch input {
			case "qwen2.5-0.5b", "bge-small", "smolvlm-256m", "sd-turbo", "qwen3-0.6b":
				return input
			case "/data/qwen2.5-0.5b.gguf":
				return "qwen2.5-0.5b"
			}
			return ""
		},
		InstallLlama: func(ctx context.Context, root, target string) (string, error) {
			st.installedLlama = append(st.installedLlama, target)
			st.llamaVerify[target] = true
			return llamapack.DirIn(root, target), nil
		},
		VerifyLlama: func(root, target string) error {
			if !st.llamaVerify[target] {
				return errors.New("fake llama verify failed")
			}
			return nil
		},
		InstallSDCPP: func(ctx context.Context, root, target string) (string, error) {
			st.installedSDCPP = append(st.installedSDCPP, target)
			st.sdcppVerify[target] = true
			return filepath.Join(root, sdcpppack.Dir(target)), nil
		},
		VerifySDCPP: func(dir, target string) error {
			if !st.sdcppVerify[target] {
				return errors.New("fake sdcpp verify failed")
			}
			return nil
		},
		InstallMLX: func(ctx context.Context, root string) (string, error) {
			st.installedMLX++
			st.mlxVerify = true
			return absPath(root, mlxpack.Dir("darwin-arm64")), nil
		},
		VerifyMLX: func(dir string) error {
			if !st.mlxVerify {
				return errors.New("fake mlx verify failed")
			}
			return nil
		},
		ResolveMLXModel: func(ctx context.Context, spec, revision, endpoint string, pull, offline bool, progress func(hfcache.Progress)) (string, error) {
			st.mlxSpec, st.mlxRevision, st.mlxPull, st.mlxOffline = spec, revision, pull, offline
			if st.mlxErr != nil {
				return "", st.mlxErr
			}
			dir := filepath.Join(root, "mlx-model")
			if err := os.MkdirAll(dir, 0o755); err != nil {
				return "", err
			}
			return dir, nil
		},
	}
}

func createLlamaDir(t *testing.T, root, target string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Join(root, "lib", llamapack.Version, target), 0o755); err != nil {
		t.Fatal(err)
	}
}

func createSDCPPDir(t *testing.T, root, target string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Join(root, sdcpppack.Dir(target)), 0o755); err != nil {
		t.Fatal(err)
	}
}

func createMLXDir(t *testing.T, root string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Join(root, mlxpack.Dir("darwin-arm64")), 0o755); err != nil {
		t.Fatal(err)
	}
}

func TestAutoPlanLinuxWithoutLibraries(t *testing.T) {
	root := t.TempDir()
	st := &fakeState{}
	ctx := context.Background()
	t.Setenv("TINGLY_TEST_LORA", "")
	opts := Options{
		Suites:    []*eval.Suite{textSuite(t), embedSuite(t), imageSuite(t)},
		AllSuites: true, Engine: EngineAuto, Pull: false,
	}
	plan, err := BuildPlan(ctx, opts, fakeDeps(t, Platform{"linux", "amd64"}, root, nil, st))
	if err != nil {
		t.Fatalf("BuildPlan: %v", err)
	}
	if len(plan.Suites) != 3 {
		t.Fatalf("plans = %d", len(plan.Suites))
	}
	if sp := plan.Suites[0]; sp.SkipKind != SkipNone || sp.Engine != EngineCPU || sp.Backend != "cpu" || sp.Library != "" {
		t.Errorf("text plan: %+v", sp)
	}
	if sp := plan.Suites[1]; sp.SkipKind != SkipUnavailable || !strings.Contains(sp.SkipReason, "llama") {
		t.Errorf("embed should skip for missing llama: %+v", sp)
	}
	if sp := plan.Suites[2]; sp.SkipKind != SkipUnavailable || !strings.Contains(sp.SkipReason, "stable-diffusion") {
		t.Errorf("image should skip for missing sdcpp: %+v", sp)
	}
	if len(st.installedLlama) != 0 || len(st.installedSDCPP) != 0 {
		t.Fatalf("installers called with Pull=false: %+v", st)
	}
}

func TestAutoPlanInstalledLibraries(t *testing.T) {
	root := t.TempDir()
	st := &fakeState{llamaVerify: map[string]bool{"linux-amd64-cpu": true}, sdcppVerify: map[string]bool{"linux-amd64-cpu": true}}
	createLlamaDir(t, root, "linux-amd64-cpu")
	createSDCPPDir(t, root, "linux-amd64-cpu")
	t.Setenv("TINGLY_TEST_LORA", "")
	opts := Options{
		Suites:    []*eval.Suite{textSuite(t), embedSuite(t), visionSuite(t), imageSuite(t)},
		AllSuites: true, Engine: EngineAuto, Pull: false,
	}
	plan, err := BuildPlan(context.Background(), opts, fakeDeps(t, Platform{"linux", "amd64"}, root, nil, st))
	if err != nil {
		t.Fatalf("BuildPlan: %v", err)
	}
	// text -> GoInfer CPU; embed/vision -> llama; image -> sdcpp.
	if sp := plan.Suites[0]; sp.Engine != EngineCPU {
		t.Errorf("text engine = %s", sp.Engine)
	}
	for _, i := range []int{1, 2} {
		sp := plan.Suites[i]
		if sp.SkipKind != SkipNone || sp.Engine != EngineLlama || sp.Backend != "llama" {
			t.Errorf("suite %s plan: %+v", sp.Suite.Name, sp)
		}
		if !strings.Contains(sp.Library, "b13368") || !strings.HasSuffix(sp.Library, "linux-amd64-cpu") {
			t.Errorf("suite %s library = %q", sp.Suite.Name, sp.Library)
		}
	}
	if sp := plan.Suites[3]; sp.SkipKind != SkipNone || sp.Engine != EngineSDCPP || !strings.Contains(sp.Library, "sdcpp") {
		t.Errorf("image plan: %+v", sp)
	}
}

func TestAutoPlanDarwinPlatformProfiles(t *testing.T) {
	root := t.TempDir()
	st := &fakeState{
		llamaVerify: map[string]bool{"darwin-arm64-metal": true, "darwin-arm64-cpu": true},
	}
	createLlamaDir(t, root, "darwin-arm64-metal")
	createLlamaDir(t, root, "darwin-arm64-cpu")
	platform := Platform{"darwin", "arm64"}

	cases := []struct {
		name     string
		engine   string
		profile  string
		wantLib  string
		wantSkip bool
	}{
		{"auto prefers metal", EngineAuto, "", "darwin-arm64-metal", false},
		{"metal explicit", EngineMetal, "", "darwin-arm64-metal", false},
		{"llama auto prefers metal", EngineLlama, "", "darwin-arm64-metal", false},
		{"llama cpu profile", EngineLlama, "cpu", "darwin-arm64-cpu", false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			opts := Options{Suites: []*eval.Suite{embedSuite(t)}, Engine: tc.engine, Profile: tc.profile, Pull: false}
			plan, err := BuildPlan(context.Background(), opts, fakeDeps(t, platform, root, nil, st))
			if err != nil {
				t.Fatalf("BuildPlan: %v", err)
			}
			sp := plan.Suites[0]
			if tc.wantSkip {
				if sp.SkipKind == SkipNone {
					t.Fatalf("expected skip: %+v", sp)
				}
				return
			}
			if sp.SkipKind != SkipNone || !strings.HasSuffix(sp.Library, tc.wantLib) {
				t.Fatalf("plan = %+v, want library ending %s", sp, tc.wantLib)
			}
		})
	}
	// metal is not pinned for Linux: clear skip reason, no install.
	linux := Options{Suites: []*eval.Suite{embedSuite(t)}, Engine: EngineMetal, Pull: true}
	plan, err := BuildPlan(context.Background(), linux, fakeDeps(t, Platform{"linux", "amd64"}, t.TempDir(), nil, &fakeState{}))
	if err != nil {
		t.Fatalf("BuildPlan: %v", err)
	}
	if sp := plan.Suites[0]; sp.SkipKind != SkipUnavailable || !strings.Contains(sp.SkipReason, "linux-amd64-metal") {
		t.Fatalf("metal on linux should skip clearly: %+v", sp)
	}
}

func TestAutoPrepareLlamaAndDryRun(t *testing.T) {
	t.Setenv("TINGLY_TEST_LORA", "")
	ctx := context.Background()

	// Pull installs the pinned target once.
	root := t.TempDir()
	st := &fakeState{}
	opts := Options{Suites: []*eval.Suite{embedSuite(t), visionSuite(t)}, Engine: EngineAuto, Pull: true}
	plan, err := BuildPlan(ctx, opts, fakeDeps(t, Platform{"linux", "amd64"}, root, nil, st))
	if err != nil {
		t.Fatalf("BuildPlan: %v", err)
	}
	if len(st.installedLlama) != 1 || st.installedLlama[0] != "linux-amd64-cpu" {
		t.Fatalf("installs = %v", st.installedLlama)
	}
	for _, sp := range plan.Suites {
		if sp.SkipKind != SkipNone || sp.Engine != EngineLlama {
			t.Errorf("suite %s plan: %+v", sp.Suite.Name, sp)
		}
	}
	// Both suites resolved the same library without reinstalling.
	if len(st.installedLlama) != 1 {
		t.Fatalf("library resolved more than once: %v", st.installedLlama)
	}

	// Dry-run plans the install without calling it.
	root2 := t.TempDir()
	st2 := &fakeState{}
	opts2 := Options{Suites: []*eval.Suite{embedSuite(t)}, Engine: EngineAuto, Pull: true, DryRun: true}
	plan2, err := BuildPlan(ctx, opts2, fakeDeps(t, Platform{"linux", "amd64"}, root2, nil, st2))
	if err != nil {
		t.Fatalf("BuildPlan dry-run: %v", err)
	}
	if len(st2.installedLlama) != 0 {
		t.Fatalf("dry-run installed: %v", st2.installedLlama)
	}
	if sp := plan2.Suites[0]; sp.SkipKind != SkipNone || !strings.HasSuffix(sp.Library, "linux-amd64-cpu") {
		t.Fatalf("dry-run plan: %+v", sp)
	}
	joined := strings.Join(st2.logs, "\n")
	if !strings.Contains(joined, "would install") {
		t.Fatalf("dry-run logs missing planned install:\n%s", joined)
	}

	// Offline never installs and explains the remedy.
	st3 := &fakeState{}
	opts3 := Options{Suites: []*eval.Suite{embedSuite(t)}, Engine: EngineAuto, Pull: true, Offline: true}
	plan3, err := BuildPlan(ctx, opts3, fakeDeps(t, Platform{"linux", "amd64"}, t.TempDir(), nil, st3))
	if err != nil {
		t.Fatalf("BuildPlan offline: %v", err)
	}
	if len(st3.installedLlama) != 0 {
		t.Fatalf("offline installed: %v", st3.installedLlama)
	}
	if sp := plan3.Suites[0]; sp.SkipKind != SkipUnavailable || !strings.Contains(sp.SkipReason, "llama:fetch") || !strings.Contains(sp.SkipReason, "PULL=1") {
		t.Fatalf("offline skip reason: %+v", sp)
	}
	// Model resolution must also have seen Pull=false when offline.
	if len(st3.modelOpts) == 0 || st3.modelOpts[0].Pull || !st3.modelOpts[0].Offline {
		t.Fatalf("offline model options = %+v", st3.modelOpts)
	}
}

func TestEngineOverridesAndMLXSkip(t *testing.T) {
	root := t.TempDir()
	st := &fakeState{
		llamaVerify: map[string]bool{"linux-amd64-cpu": true},
		sdcppVerify: map[string]bool{"linux-amd64-cpu": true},
	}
	createLlamaDir(t, root, "linux-amd64-cpu")
	createSDCPPDir(t, root, "linux-amd64-cpu")
	t.Setenv("TINGLY_TEST_LORA", "")
	platform := Platform{"linux", "amd64"}

	// ENGINE=cpu runs only GoInfer-CPU suites and skips the rest clearly.
	plan, err := BuildPlan(context.Background(), Options{
		Suites: []*eval.Suite{textSuite(t), embedSuite(t), imageSuite(t)}, Engine: EngineCPU, Pull: false,
	}, fakeDeps(t, platform, root, nil, st))
	if err != nil {
		t.Fatalf("BuildPlan cpu: %v", err)
	}
	if plan.Suites[0].SkipKind != SkipNone || plan.Suites[0].Engine != EngineCPU {
		t.Errorf("text under cpu: %+v", plan.Suites[0])
	}
	if sp := plan.Suites[1]; sp.SkipKind != SkipUnavailable || !strings.Contains(sp.SkipReason, "ENGINE=cpu") || !strings.Contains(sp.SkipReason, "llama") {
		t.Errorf("embed under cpu: %+v", sp)
	}
	if sp := plan.Suites[2]; sp.SkipKind != SkipUnavailable || !strings.Contains(sp.SkipReason, "ENGINE=cpu") {
		t.Errorf("image under cpu: %+v", sp)
	}

	// ENGINE=llama runs text on llama too, but still skips image (sdcpp).
	plan, err = BuildPlan(context.Background(), Options{
		Suites: []*eval.Suite{textSuite(t), embedSuite(t), imageSuite(t)}, Engine: EngineLlama, Pull: false,
	}, fakeDeps(t, platform, root, nil, st))
	if err != nil {
		t.Fatalf("BuildPlan llama: %v", err)
	}
	if sp := plan.Suites[0]; sp.SkipKind != SkipNone || sp.Engine != EngineLlama || sp.Backend != "llama" {
		t.Errorf("text under llama: %+v", sp)
	}
	if sp := plan.Suites[2]; sp.SkipKind != SkipUnavailable || !strings.Contains(sp.SkipReason, "sdcpp") {
		t.Errorf("image under llama: %+v", sp)
	}

	// ENGINE=sdcpp runs only image suites.
	plan, err = BuildPlan(context.Background(), Options{
		Suites: []*eval.Suite{textSuite(t), imageSuite(t)}, Engine: EngineSDCPP, Pull: false,
	}, fakeDeps(t, platform, root, nil, st))
	if err != nil {
		t.Fatalf("BuildPlan sdcpp: %v", err)
	}
	if sp := plan.Suites[0]; sp.SkipKind != SkipUnavailable || !strings.Contains(sp.SkipReason, "ENGINE=sdcpp") {
		t.Errorf("text under sdcpp: %+v", sp)
	}
	if sp := plan.Suites[1]; sp.SkipKind != SkipNone || sp.Engine != EngineSDCPP {
		t.Errorf("image under sdcpp: %+v", sp)
	}
}

func TestPerfPlanEngineSelection(t *testing.T) {
	ctx := context.Background()
	platform := Platform{"linux", "amd64"}

	// No llama library: auto selects GoInfer CPU.
	st := &fakeState{}
	plan, err := BuildPlan(ctx, Options{Engine: EngineAuto, Perf: true, Pull: false}, fakeDeps(t, platform, t.TempDir(), nil, st))
	if err != nil {
		t.Fatalf("BuildPlan perf auto: %v", err)
	}
	if !plan.Perf.Enabled || plan.Perf.Engine != EngineCPU {
		t.Fatalf("perf = %+v", plan.Perf)
	}
	if plan.Perf.Model.Catalog != "qwen2.5-0.5b" {
		t.Fatalf("default perf model = %+v", plan.Perf.Model)
	}
	args := strings.Join(plan.Perf.Args, " ")
	for _, want := range []string{"-model ", "-engine cpu", "-lib none", "-name qwen2.5-0.5b"} {
		if !strings.Contains(args, want) {
			t.Errorf("perf args missing %q: %s", want, args)
		}
	}

	// Installed llama library: auto selects llama.
	root := t.TempDir()
	st2 := &fakeState{llamaVerify: map[string]bool{"linux-amd64-cpu": true}}
	createLlamaDir(t, root, "linux-amd64-cpu")
	plan, err = BuildPlan(ctx, Options{Engine: EngineAuto, Perf: true, Pull: false, PerfOptions: PerfOptions{Out: "x.json", Extra: []string{"-threads=4"}}}, fakeDeps(t, platform, root, nil, st2))
	if err != nil {
		t.Fatalf("BuildPlan perf llama auto: %v", err)
	}
	if plan.Perf.Engine != EngineLlama || !strings.Contains(strings.Join(plan.Perf.Args, " "), "-lib ") || !strings.HasSuffix(plan.Perf.Args[indexOf(plan.Perf.Args, "-lib")+1], "linux-amd64-cpu") {
		t.Fatalf("perf llama args = %v", plan.Perf.Args)
	}
	joined := strings.Join(plan.Perf.Args, " ")
	for _, want := range []string{"-out x.json", "-threads=4"} {
		if !strings.Contains(joined, want) {
			t.Errorf("perf args missing %q: %s", want, joined)
		}
	}

	// Explicit llama with Pull installs the managed runtime.
	st3 := &fakeState{}
	plan, err = BuildPlan(ctx, Options{Engine: EngineLlama, Perf: true, Pull: true}, fakeDeps(t, platform, t.TempDir(), nil, st3))
	if err != nil {
		t.Fatalf("BuildPlan perf llama pull: %v", err)
	}
	if len(st3.installedLlama) != 1 || plan.Perf.Engine != EngineLlama {
		t.Fatalf("perf llama pull: installs=%v plan=%+v", st3.installedLlama, plan.Perf)
	}

	// Explicit engine override and sdcpp usage error.
	if _, err := BuildPlan(ctx, Options{Engine: EngineSDCPP, Perf: true}, fakeDeps(t, platform, t.TempDir(), nil, &fakeState{})); err == nil {
		t.Fatal("expected usage error for perf with sdcpp")
	} else {
		var ue *UsageError
		if !errors.As(err, &ue) {
			t.Fatalf("expected UsageError, got %T %v", err, err)
		}
	}
}

func indexOf(list []string, s string) int {
	for i, v := range list {
		if v == s {
			return i
		}
	}
	return -1
}

func TestMLXPlan(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	// Committed reference pin for the default model in the real repository;
	// create the same layout in the temp root.
	refPath := filepath.Join(root, "script", "mlxexport", "refs", strings.ReplaceAll(DefaultMLXModel, "/", "--")+".json")
	if err := os.MkdirAll(filepath.Dir(refPath), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(refPath, []byte(`{"format":1,"revision":"a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	createMLXDir(t, root)
	mlxLib := absPath(root, mlxpack.Dir("darwin-arm64"))

	st := &fakeState{mlxVerify: true}
	plan, err := BuildPlan(ctx, Options{
		Engine: EngineMLX, Pull: true,
		Suites: []*eval.Suite{textSuite(t)},
	}, fakeDeps(t, Platform{"darwin", "arm64"}, root, nil, st))
	if err != nil {
		t.Fatalf("BuildPlan mlx: %v", err)
	}
	if sp := plan.Suites[0]; sp.SkipKind != SkipUnavailable || !strings.Contains(sp.SkipReason, "MLX engine") {
		t.Errorf("quality suite under mlx should skip: %+v", sp)
	}
	if !plan.MLX.Enabled {
		t.Fatal("MLX plan not enabled")
	}
	if st.mlxSpec != DefaultMLXModel || st.mlxRevision != "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3" || !st.mlxPull || st.mlxOffline {
		t.Fatalf("mlx resolve args: %+v", st)
	}
	if plan.MLX.Env["MLX_LIB"] != mlxLib {
		t.Errorf("MLX_LIB = %q, want %q", plan.MLX.Env["MLX_LIB"], mlxLib)
	}
	// With no OUT/MLX_OUT override, MLX_PERF_OUT stays unset so the benchmark
	// derives the shared versioned eval/perf/<model>.<hardware>-mlx-... path.
	if _, ok := plan.MLX.Env["MLX_PERF_OUT"]; ok || plan.MLX.Out != "" {
		t.Errorf("default MLX output should be deferred to benchmlx: env=%q out=%q", plan.MLX.Env["MLX_PERF_OUT"], plan.MLX.Out)
	}
	if plan.MLX.Env["MLX_PERF_DEVICE"] != "gpu" {
		t.Errorf("device = %q", plan.MLX.Env["MLX_PERF_DEVICE"])
	}
	if plan.MLX.ModelDir == "" || plan.MLX.Env["MLX_PERF_MODEL_DIR"] == "" {
		t.Errorf("model dir missing: %+v", plan.MLX)
	}
	if plan.MLX.Env["MLX_PERF_MODEL"] != DefaultMLXModel || plan.MLX.Env["MLX_PERF_REVISION"] != "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3" {
		t.Errorf("MLX model metadata env = %v", plan.MLX.Env)
	}
	for _, k := range plan.MLX.Unset {
		if k == "MLX_PERF_MODEL" || k == "MLX_PERF_REVISION" {
			t.Errorf("repo plan unexpectedly unsets %s", k)
		}
	}
	if !strings.Contains(strings.Join(plan.MLX.Command, " "), "TestPerformance") {
		t.Errorf("command = %v", plan.MLX.Command)
	}

	// Device override and local model directory.
	modelDir := filepath.Join(root, "local-mlx-model")
	if err := os.MkdirAll(modelDir, 0o755); err != nil {
		t.Fatal(err)
	}
	st2 := &fakeState{mlxVerify: true}
	plan, err = BuildPlan(ctx, Options{
		Engine: EngineMLX, Pull: false,
		MLXOptions: MLXOptions{Model: modelDir, Device: "cpu", Out: "custom.json", Prompts: "64", Steps: 4},
	}, fakeDeps(t, Platform{"darwin", "arm64"}, root, nil, st2))
	if err != nil {
		t.Fatalf("BuildPlan mlx local: %v", err)
	}
	if st2.mlxSpec != "" {
		t.Errorf("local model should not resolve HF: spec=%q", st2.mlxSpec)
	}
	if plan.MLX.Device != "cpu" || plan.MLX.Env["MLX_PERF_DEVICE"] != "cpu" {
		t.Errorf("device override: %+v", plan.MLX)
	}
	if plan.MLX.Env["MLX_PERF_PROMPTS"] != "64" || plan.MLX.Env["MLX_PERF_STEPS"] != "4" {
		t.Errorf("prompts/steps: %+v", plan.MLX.Env)
	}
	if plan.MLX.Out != absPath(root, "custom.json") || plan.MLX.Env["MLX_PERF_OUT"] != plan.MLX.Out {
		t.Errorf("out = %q env=%q", plan.MLX.Out, plan.MLX.Env["MLX_PERF_OUT"])
	}
	if _, ok := plan.MLX.Env["MLX_PERF_MODEL"]; ok {
		t.Errorf("local model plan should not set MLX_PERF_MODEL: %v", plan.MLX.Env)
	}
	hasUnset := func(list []string, want string) bool {
		for _, v := range list {
			if v == want {
				return true
			}
		}
		return false
	}
	if !hasUnset(plan.MLX.Unset, "MLX_PERF_MODEL") {
		t.Errorf("local model plan should unset MLX_PERF_MODEL: %v", plan.MLX.Unset)
	}

	// Refuse unpinned downloads.
	st3 := &fakeState{mlxVerify: true}
	_, err = BuildPlan(ctx, Options{
		Engine: EngineMLX, Pull: true, MLXOptions: MLXOptions{Model: "org/unpinned"},
	}, fakeDeps(t, Platform{"darwin", "arm64"}, root, nil, st3))
	if err == nil || !strings.Contains(err.Error(), "refusing to download unpinned") {
		t.Fatalf("unpinned: %v", err)
	}
	if st3.mlxSpec != "" {
		t.Fatalf("unpinned repo should not call resolver: %+v", st3)
	}

	// Offline cache miss explains the remedy.
	st4 := &fakeState{mlxVerify: true, mlxErr: hfcache.ErrOffline}
	_, err = BuildPlan(ctx, Options{
		Engine: EngineMLX, Pull: true, Offline: true,
		MLXOptions: MLXOptions{Model: DefaultMLXModel},
	}, fakeDeps(t, Platform{"darwin", "arm64"}, root, nil, st4))
	if err == nil || !strings.Contains(err.Error(), "not available locally") {
		t.Fatalf("offline: %v", err)
	}
	if st4.mlxPull || !st4.mlxOffline {
		t.Fatalf("offline resolve args: %+v", st4)
	}

	// Linux without MLX_LIB has no pinned runtime.
	st5 := &fakeState{}
	_, err = BuildPlan(ctx, Options{
		Engine: EngineMLX, Pull: false, MLXOptions: MLXOptions{Model: modelDir},
	}, fakeDeps(t, Platform{"linux", "amd64"}, root, nil, st5))
	if err == nil || !strings.Contains(err.Error(), "macOS arm64") {
		t.Fatalf("linux mlx: %v", err)
	}

	// Missing runtime on darwin arm64 installs when pulling; dry-run plans it.
	rootNoLib := t.TempDir()
	st6 := &fakeState{}
	plan, err = BuildPlan(ctx, Options{Engine: EngineMLX, Pull: true, DryRun: true, MLXOptions: MLXOptions{Model: DefaultMLXModel, Revision: "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3"}}, fakeDeps(t, Platform{"darwin", "arm64"}, rootNoLib, nil, st6))
	if err != nil {
		t.Fatalf("BuildPlan mlx dry-run: %v", err)
	}
	if st6.installedMLX != 0 || !plan.MLX.Enabled {
		t.Fatalf("dry-run installed MLX: %+v", st6)
	}
	if !strings.Contains(strings.Join(st6.logs, "\n"), "would install pinned MLX runtime") {
		t.Errorf("dry-run logs: %v", st6.logs)
	}
	st7 := &fakeState{}
	if _, err := BuildPlan(ctx, Options{Engine: EngineMLX, Pull: true, MLXOptions: MLXOptions{Model: DefaultMLXModel, Revision: "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3"}}, fakeDeps(t, Platform{"darwin", "arm64"}, t.TempDir(), nil, st7)); err != nil {
		t.Fatalf("BuildPlan mlx install: %v", err)
	}
	if st7.installedMLX != 1 {
		t.Fatalf("installMLX calls = %d", st7.installedMLX)
	}
}

func TestHTTPPlanSkipsEngineRequirements(t *testing.T) {
	t.Setenv("TINGLY_TEST_LORA", "")
	st := &fakeState{}
	opts := Options{
		Suites: []*eval.Suite{textSuite(t), embedSuite(t), imageSuite(t)},
		HTTP:   true, Engine: EngineAuto, Pull: true,
	}
	plan, err := BuildPlan(context.Background(), opts, fakeDeps(t, Platform{"linux", "amd64"}, t.TempDir(), nil, st))
	if err != nil {
		t.Fatalf("BuildPlan http: %v", err)
	}
	for _, sp := range plan.Suites {
		if sp.SkipKind != SkipNone || sp.Engine != "http" {
			t.Errorf("http suite %s plan: %+v", sp.Suite.Name, sp)
		}
	}
	// HTTP identity resolution must never download.
	for _, o := range st.modelOpts {
		if o.Pull || !o.Offline {
			t.Errorf("http resolve options = %+v", o)
		}
	}
}

func TestCatalogMismatchSkipOnlyForAll(t *testing.T) {
	st := &fakeState{}
	ctx := context.Background()
	root := t.TempDir()
	platform := Platform{"linux", "amd64"}

	plan, err := BuildPlan(ctx, Options{
		Suites:    []*eval.Suite{textSuite(t), embedSuite(t)},
		AllSuites: true, Model: "qwen2.5-0.5b", Engine: EngineAuto, Pull: false,
	}, fakeDeps(t, platform, root, nil, st))
	if err != nil {
		t.Fatalf("BuildPlan: %v", err)
	}
	if sp := plan.Suites[0]; sp.SkipKind != SkipNone {
		t.Errorf("matching suite should run: %+v", sp)
	}
	if sp := plan.Suites[1]; sp.SkipKind != SkipOptional || !strings.Contains(sp.SkipReason, "bge-small") {
		t.Errorf("mismatched suite should skip optional: %+v", sp)
	}

	// Explicit selection runs even when the model does not match the catalog.
	plan, err = BuildPlan(ctx, Options{
		Suites: []*eval.Suite{embedSuite(t)}, AllSuites: false, Model: "qwen2.5-0.5b", Engine: EngineAuto, Pull: false,
	}, fakeDeps(t, platform, root, nil, st))
	if err != nil {
		t.Fatalf("BuildPlan explicit: %v", err)
	}
	if sp := plan.Suites[0]; !strings.Contains(sp.SkipReason, "llama") && sp.SkipKind == SkipNone {
		// Engine auto requires llama; with no lib this skips, but not for catalog mismatch.
		t.Errorf("explicit mismatched suite unexpected: %+v", sp)
	}
	if sp := plan.Suites[0]; strings.Contains(sp.SkipReason, "catalog") {
		t.Errorf("explicit suite should not skip for catalog mismatch: %+v", sp)
	}
}

func TestExplicitCatalogMatchedModelKeepsCatalogIdentity(t *testing.T) {
	st := &fakeState{}
	plan, err := BuildPlan(context.Background(), Options{
		Suites:    []*eval.Suite{textSuite(t)},
		AllSuites: false,
		Model:     "/data/qwen2.5-0.5b.gguf",
		Engine:    EngineCPU,
		Pull:      false,
	}, fakeDeps(t, Platform{"linux", "amd64"}, t.TempDir(), nil, st))
	if err != nil {
		t.Fatalf("BuildPlan: %v", err)
	}
	if plan.RequestedCatalog != "qwen2.5-0.5b" {
		t.Fatalf("RequestedCatalog = %q, want qwen2.5-0.5b", plan.RequestedCatalog)
	}
	sp := plan.Suites[0]
	if sp.SkipKind != SkipNone || sp.ModelArg != "/data/qwen2.5-0.5b.gguf" {
		t.Fatalf("explicit suite plan: %+v", sp)
	}
	// Explicitly named suite with a different catalog model also still runs.
	plan, err = BuildPlan(context.Background(), Options{
		Suites: []*eval.Suite{embedSuite(t)}, Model: "/data/qwen2.5-0.5b.gguf", Engine: EngineCPU, Pull: false,
	}, fakeDeps(t, Platform{"linux", "amd64"}, t.TempDir(), nil, st))
	if err != nil {
		t.Fatalf("BuildPlan explicit: %v", err)
	}
	if sp := plan.Suites[0]; strings.Contains(sp.SkipReason, "catalog") {
		t.Fatalf("explicit suite skipped for catalog mismatch: %+v", sp)
	}
}

func TestMLXHonorsHFHubOffline(t *testing.T) {
	root := t.TempDir()
	createMLXDir(t, root)
	st := &fakeState{mlxVerify: true}
	plan, err := BuildPlan(context.Background(), Options{
		Engine: EngineMLX, Pull: true,
		MLXOptions: MLXOptions{Model: "org/cached-unpinned"},
	}, fakeDeps(t, Platform{"darwin", "arm64"}, root, map[string]string{"HF_HUB_OFFLINE": "1"}, st))
	if err != nil {
		t.Fatalf("BuildPlan with HF_HUB_OFFLINE: %v", err)
	}
	if st.mlxPull || !st.mlxOffline {
		t.Fatalf("HF_HUB_OFFLINE did not force offline resolution: pull=%v offline=%v", st.mlxPull, st.mlxOffline)
	}
	if plan.MLX.Env["MLX_PERF_OFFLINE"] != "1" {
		t.Fatalf("MLX_PERF_OFFLINE = %q", plan.MLX.Env["MLX_PERF_OFFLINE"])
	}
}

func TestCorruptManagedLibraryReportsVerificationFailure(t *testing.T) {
	root := t.TempDir()
	createLlamaDir(t, root, "linux-amd64-cpu")
	st := &fakeState{llamaVerify: map[string]bool{}} // existing dir fails verification
	plan, err := BuildPlan(context.Background(), Options{
		Suites: []*eval.Suite{embedSuite(t)}, Engine: EngineAuto, Pull: false,
	}, fakeDeps(t, Platform{"linux", "amd64"}, root, nil, st))
	if err != nil {
		t.Fatalf("BuildPlan: %v", err)
	}
	sp := plan.Suites[0]
	if sp.SkipKind != SkipUnavailable || !strings.Contains(sp.SkipReason, "failed verification") || strings.Contains(sp.SkipReason, "not installed") {
		t.Fatalf("corrupt runtime reason = %+v", sp)
	}

	sdRoot := t.TempDir()
	createSDCPPDir(t, sdRoot, "linux-amd64-cpu")
	st2 := &fakeState{sdcppVerify: map[string]bool{}}
	plan, err = BuildPlan(context.Background(), Options{
		Suites: []*eval.Suite{imageSuite(t)}, Engine: EngineAuto, Pull: false,
	}, fakeDeps(t, Platform{"linux", "amd64"}, sdRoot, nil, st2))
	if err != nil {
		t.Fatalf("BuildPlan sdcpp: %v", err)
	}
	sp = plan.Suites[0]
	if sp.SkipKind != SkipUnavailable || !strings.Contains(sp.SkipReason, "failed verification") || strings.Contains(sp.SkipReason, "not installed") {
		t.Fatalf("corrupt sdcpp reason = %+v", sp)
	}
}

func TestHTTPOverrideErrorNotAvailableUnlessNotFound(t *testing.T) {
	d := fakeDeps(t, Platform{"linux", "amd64"}, t.TempDir(), nil, &fakeState{})
	d.ResolveModel = func(ctx context.Context, input string, hints []eval.ModelHint, opts eval.ResolveOptions) (eval.ModelRef, error) {
		return eval.ModelRef{}, &eval.ModelOverrideError{Err: errors.New("hash adapter failed")}
	}
	_, err := BuildPlan(context.Background(), Options{
		Suites: []*eval.Suite{textSuite(t)}, HTTP: true, Pull: false,
	}, d)
	if err == nil {
		t.Fatal("expected error")
	}
	var ue *UnavailableError
	if errors.As(err, &ue) {
		t.Fatalf("generic override error mapped to unavailable: %v", err)
	}
	if !strings.Contains(err.Error(), "hash adapter failed") {
		t.Fatalf("error = %v", err)
	}
}

func TestPerfRejectsInvalidEnginesUpfront(t *testing.T) {
	ctx := context.Background()
	for _, engine := range []string{EngineSDCPP, EngineMLX} {
		st := &fakeState{}
		_, err := BuildPlan(ctx, Options{Engine: engine, Perf: true, Pull: true}, fakeDeps(t, Platform{"linux", "amd64"}, t.TempDir(), nil, st))
		if err == nil {
			t.Fatalf("%s: expected usage error", engine)
		}
		var ue *UsageError
		if !errors.As(err, &ue) {
			t.Fatalf("%s: expected UsageError, got %T %v", engine, err, err)
		}
		if len(st.modelOpts) != 0 {
			t.Fatalf("%s: model resolved before rejecting unsupported perf engine: %+v", engine, st.modelOpts)
		}
	}
	// HTTP + perf is rejected before any local work as well.
	st := &fakeState{}
	_, err := BuildPlan(ctx, Options{Engine: EngineAuto, Perf: true, HTTP: true, Pull: true}, fakeDeps(t, Platform{"linux", "amd64"}, t.TempDir(), nil, st))
	if err == nil {
		t.Fatal("expected usage error for http+perf")
	}
	if len(st.modelOpts) != 0 {
		t.Fatalf("http+perf resolved models: %+v", st.modelOpts)
	}
}
