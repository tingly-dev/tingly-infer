package main

// doctor verifies an installation in one pass without network access: the
// binary, the llama.cpp binding version, model files and pinned digests, the
// service file, the port, free disk and memory against the expected footprint,
// and the GPU situation. Errors exit non-zero; warnings keep exit 0.

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/catalog"
	"github.com/tingly-dev/tingly-infer/hfcache"
	"github.com/tingly-dev/tingly-infer/internal/llamapack"
	"github.com/tingly-dev/tingly-infer/internal/model"
	runtimepkg "github.com/tingly-dev/tingly-infer/internal/runtime"
	"github.com/tingly-dev/tingly-infer/llama"
	"github.com/tingly-dev/tingly-infer/profile"
)

const doctorSchema = 1

type doctorReport struct {
	Command  string        `json:"command"`
	Schema   int           `json:"schema"`
	OK       bool          `json:"ok"`
	Dir      string        `json:"dir"`
	Config   string        `json:"config,omitempty"`
	Checks   []doctorCheck `json:"checks"`
	Errors   int           `json:"errors"`
	Warnings int           `json:"warnings"`
}

type doctorCheck struct {
	Name   string `json:"name"`
	Status string `json:"status"` // ok, info, warn, error
	Detail string `json:"detail"`
	Remedy string `json:"remedy,omitempty"`
}

type libCheck struct {
	ReportedVersion string
	ExpectedVersion string
	LlamaCPPVersion string
	Devices         []deviceCheck
}

type deviceCheck struct {
	Name        string
	Backend     string
	Description string
	FreeBytes   uint64
	TotalBytes  uint64
}

type doctorDeps struct {
	catalog    *catalog.Catalog
	diskFree   func(path string) (free, total uint64, ok bool)
	hostMemory func() (total, available uint64, ok bool)
	checkLib   func(path string) (libCheck, error)
	listen     func(network, addr string) (net.Listener, error)
	goos       string
	goarch     string
	profile    string
	stdout     io.Writer
}

func defaultDoctorDeps(out io.Writer) doctorDeps {
	return doctorDeps{
		diskFree:   diskFree,
		hostMemory: hostMemory,
		checkLib:   checkLibDefault,
		listen:     net.Listen,
		goos:       runtime.GOOS,
		goarch:     runtime.GOARCH,
		profile:    deviceProfile,
		stdout:     out,
	}
}

func checkLibDefault(path string) (libCheck, error) {
	info, err := llama.Check(llama.Options{LibraryPath: path})
	if err != nil {
		return libCheck{}, err
	}
	out := libCheck{
		ReportedVersion: info.ReportedVersion,
		ExpectedVersion: info.LibraryVersion,
		LlamaCPPVersion: info.LlamaCPPVersion,
	}
	for _, d := range info.Devices {
		if d.Type != llama.DeviceTypeGPU && d.Type != llama.DeviceTypeIGPU {
			continue
		}
		out.Devices = append(out.Devices, deviceCheck{
			Name: d.Name, Backend: d.Backend, Description: d.Description,
			FreeBytes: d.FreeBytes, TotalBytes: d.TotalBytes,
		})
	}
	return out, nil
}

type doctorChecks struct {
	checks   []doctorCheck
	errors   int
	warnings int
}

func (d *doctorChecks) add(status, name, detail, remedy string) {
	d.checks = append(d.checks, doctorCheck{Name: name, Status: status, Detail: detail, Remedy: remedy})
	switch status {
	case "error":
		d.errors++
	case "warn":
		d.warnings++
	}
}

func (d *doctorChecks) ok(name, detail string)           { d.add("ok", name, detail, "") }
func (d *doctorChecks) info(name, detail string)         { d.add("info", name, detail, "") }
func (d *doctorChecks) warn(name, detail, remedy string) { d.add("warn", name, detail, remedy) }
func (d *doctorChecks) fail(name, detail, remedy string) { d.add("error", name, detail, remedy) }

func runDoctor(args []string, out io.Writer) error {
	return runDoctorWith(args, defaultDoctorDeps(out))
}

func runDoctorWith(args []string, deps doctorDeps) error {
	if deps.stdout == nil {
		deps.stdout = io.Discard
	}
	if deps.diskFree == nil {
		deps.diskFree = diskFree
	}
	if deps.hostMemory == nil {
		deps.hostMemory = hostMemory
	}
	if deps.checkLib == nil {
		deps.checkLib = checkLibDefault
	}
	if deps.listen == nil {
		deps.listen = net.Listen
	}
	if deps.goos == "" {
		deps.goos = runtime.GOOS
	}
	if deps.goarch == "" {
		deps.goarch = runtime.GOARCH
	}
	if deps.profile == "" {
		deps.profile = deviceProfile
	}
	if deps.catalog == nil {
		deps.catalog, _ = catalog.Load()
	}

	fs := flag.NewFlagSet("doctor", flag.ContinueOnError)
	fs.SetOutput(deps.stdout)
	dirFlag := fs.String("dir", "", "install directory (default: $TINGLY_INFER_DIR or ~/.tingly-infer)")
	configFlag := fs.String("config", "", "InferenceService file (default: DIR/service.yaml when present)")
	asJSON := fs.Bool("json", false, "emit a machine-readable report")
	fs.Usage = func() {
		fmt.Fprintln(deps.stdout, "usage: tingly-infer doctor [--dir DIR] [--config FILE] [--json]")
		fmt.Fprintln(deps.stdout, "Checks the runtime, model digests, config, port, disk, memory and GPU without network access.")
		fs.PrintDefaults()
	}
	if err := parseOperatorFlags(fs, args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	// The service loader needs the full flag set, but doctor's own help should
	// list only the flags above.
	var opts infer.CPUOptions
	loadFS, svc := newOperatorFlags("doctor", io.Discard, &opts)

	checks := &doctorChecks{}
	root, rootErr := resolveSetupDir(*dirFlag, false)
	if rootErr != nil {
		root = strings.TrimSpace(*dirFlag)
	}
	report := doctorReport{Command: "doctor", Schema: doctorSchema, Dir: root}

	checks.ok("binary", fmt.Sprintf("%s/%s profile %s, %s", deps.goos, deps.goarch, deps.profile, runtime.Version()))
	switch {
	case rootErr != nil:
		checks.fail("dir", rootErr.Error(), "pass --dir DIR, or run tingly-infer setup")
	case !dirExists(root):
		checks.warn("dir", fmt.Sprintf("%s does not exist", root), "run tingly-infer setup --dir "+shellQuote(root))
	default:
		checks.ok("dir", root)
	}

	// Service file and model paths.
	var dep *deployment
	cfgPath := strings.TrimSpace(*configFlag)
	if cfgPath == "" {
		candidate := filepath.Join(root, "service.yaml")
		if _, err := os.Stat(candidate); err == nil {
			cfgPath = candidate
		}
	}
	report.Config = cfgPath
	switch {
	case cfgPath == "":
		checks.warn("config", "no service.yaml found", "run tingly-infer setup, or pass --config FILE")
	case !fileExists(cfgPath):
		checks.fail("config", fmt.Sprintf("%s does not exist", cfgPath), "run tingly-infer setup, or fix --config")
	default:
		var err error
		dep, err = loadDeployment(cfgPath, loadFS, svc, &opts)
		if err != nil {
			checks.fail("config", fmt.Sprintf("%s: %v", cfgPath, err), "fix the YAML, then: tingly-infer validate --config "+shellQuote(cfgPath))
		} else {
			checks.ok("config", fmt.Sprintf("%s (%d model(s), port %d)", cfgPath, len(dep.configs), svc.port))
		}
	}

	// llama.cpp runtime and binding version.
	target := deps.goos + "-" + deps.goarch + "-" + deps.profile
	libPath, libSetting := doctorLibrary(dep, svc, root, target, deps.profile)
	var info *libCheck
	switch {
	case libPath == "" && libSetting == "none":
		checks.info("runtime", "native runtime disabled (runtime.library: none); CPU text models use GoInfer")
	case libPath == "":
		// A configured path that does not exist is an error; an absent
		// auto/none setting is a normal CPU-only installation.
		if dep != nil && libSetting != "" && libSetting != "auto" {
			checks.fail("runtime", fmt.Sprintf("configured runtime.library %s is not installed", libSetting), "reinstall with tingly-infer setup, or fix runtime.library")
		} else {
			checks.add("info", "runtime", "no llama.cpp runtime found; CPU text models use GoInfer, while vision/audio need llama.cpp", "run tingly-infer setup")
		}
	default:
		got, err := deps.checkLib(libPath)
		if err != nil {
			checks.fail("runtime", fmt.Sprintf("%s: %v", libPath, err), "reinstall the runtime: tingly-infer setup")
			break
		}
		info = &got
		switch {
		case got.LlamaCPPVersion != llamapack.Version:
			checks.fail("runtime", fmt.Sprintf("%s was built for llama.cpp %s, this binary expects %s", libPath, got.LlamaCPPVersion, llamapack.Version), "reinstall the pinned runtime: tingly-infer setup")
		case got.ReportedVersion != got.ExpectedVersion:
			checks.fail("runtime", fmt.Sprintf("%s reports %s, the binding expects %s", libPath, got.ReportedVersion, got.ExpectedVersion), "reinstall the pinned runtime: tingly-infer setup")
		default:
			checks.ok("runtime", fmt.Sprintf("%s (llama.cpp %s, library %s)", libPath, got.LlamaCPPVersion, got.ReportedVersion))
		}
	}

	// Offload devices (GPU or integrated GPU). Say plainly when there is none.
	if info != nil {
		if len(info.Devices) == 0 {
			checks.info("devices", "no GPU or integrated-GPU device detected; the CPU backend will be used")
		} else {
			parts := make([]string, 0, len(info.Devices))
			for _, g := range info.Devices {
				parts = append(parts, fmt.Sprintf("%s [%s] free/total %d/%d MiB", g.Name, g.Backend, g.FreeBytes>>20, g.TotalBytes>>20))
			}
			checks.ok("devices", strings.Join(parts, "; "))
		}
	} else {
		checks.info("devices", "not detected: device enumeration needs the llama.cpp runtime")
	}
	if hw := catalogHardware(deps.catalog, dep); hw != "" && (info == nil || len(info.Devices) == 0) {
		checks.warn("devices", fmt.Sprintf("this model class (%s) normally uses a GPU", hw), "serve on CPU for a smoke test, or install a GPU build and driver")
	}

	// Model files and pinned digests.
	var budgetBytes uint64
	if dep == nil {
		checks.info("model", "no loaded service file to verify")
	} else {
		for _, item := range buildPlan(dep, "") {
			if item.dest == "" {
				continue
			}
			st, err := os.Stat(item.dest)
			if err != nil {
				checks.fail("model", fmt.Sprintf("%s %s: %v", item.role, item.dest, err), "run tingly-infer setup, or: tingly-infer pull --config "+shellQuote(cfgPath))
				continue
			}
			budgetBytes += uint64(st.Size())
			if item.src == nil || item.src.SHA256 == "" {
				checks.ok("model", fmt.Sprintf("%s %s (%s, no pinned digest)", item.role, item.dest, hfcache.HumanBytes(st.Size())))
				continue
			}
			// source.size is optional in the service schema; when it is absent,
			// hash the whole file instead of demanding a zero-byte file.
			size := item.src.Size
			if size <= 0 {
				size = st.Size()
			}
			if err := catalog.VerifyFile(item.dest, size, item.src.SHA256); err != nil {
				checks.fail("model", fmt.Sprintf("%s %s: %v", item.role, item.dest, err), "move the file aside and re-run tingly-infer setup or pull")
			} else {
				checks.ok("model", fmt.Sprintf("%s %s (%s, sha256 verified)", item.role, item.dest, hfcache.HumanBytes(st.Size())))
			}
		}
	}

	// Port availability. A busy port is a warning: the service may already run.
	port := svc.port
	if ln, err := deps.listen("tcp", fmt.Sprintf("127.0.0.1:%d", port)); err != nil {
		checks.warn("port", fmt.Sprintf("%d is not available (%v)", port, err), "stop the running server, or set server.port in the service file")
	} else {
		ln.Close()
		checks.ok("port", fmt.Sprintf("%d is free", port))
	}

	// Free disk against the model footprint. Probe the directory the models are
	// declared in, not the install root, so `--config` elsewhere checks the
	// right filesystem.
	probe := root
	if cfgPath != "" {
		probe = filepath.Dir(cfgPath)
	}
	if free, total, ok := deps.diskFree(existingAncestor(probe)); !ok {
		checks.info("disk", "free space unknown on this platform")
	} else if budgetBytes > 0 && free < budgetBytes {
		checks.fail("disk", fmt.Sprintf("%s free of %s; the model set needs %s", hfcache.HumanBytes(int64(free)), hfcache.HumanBytes(int64(total)), hfcache.HumanBytes(int64(budgetBytes))), "free disk space or choose a smaller model")
	} else if budgetBytes > 0 && free < budgetBytes*6/5 {
		checks.warn("disk", fmt.Sprintf("%s free of %s; the model set needs %s (little headroom)", hfcache.HumanBytes(int64(free)), hfcache.HumanBytes(int64(total)), hfcache.HumanBytes(int64(budgetBytes))), "free disk space before re-downloading")
	} else {
		checks.ok("disk", fmt.Sprintf("%s free of %s", hfcache.HumanBytes(int64(free)), hfcache.HumanBytes(int64(total))))
	}

	// Host memory against weights + KV + workspace.
	need, counted := estimateMemoryBytes(dep)
	if total, available, ok := deps.hostMemory(); !ok {
		checks.info("memory", "host memory unknown on this platform")
		catalogRAMChecks(deps.catalog, dep, 0, 0, false, checks)
	} else {
		detail := fmt.Sprintf("%s total", hfcache.HumanBytes(int64(total)))
		if available > 0 {
			detail += fmt.Sprintf(", %s available", hfcache.HumanBytes(int64(available)))
		}
		switch {
		case counted == 0:
			checks.ok("memory", detail+"; no loadable model to estimate")
		case total > 0 && need > total:
			checks.fail("memory", fmt.Sprintf("%s; need ~%s (weights + KV + workspace)", detail, hfcache.HumanBytes(int64(need))), "choose a smaller model or reduce runtime.context")
		case available > 0 && need > available:
			checks.warn("memory", fmt.Sprintf("%s; need ~%s (weights + KV + workspace)", detail, hfcache.HumanBytes(int64(need))), "close other processes, or reduce runtime.context")
		default:
			checks.ok("memory", fmt.Sprintf("%s; need ~%s", detail, hfcache.HumanBytes(int64(need))))
		}
		catalogRAMChecks(deps.catalog, dep, total, available, true, checks)
	}

	report.OK = checks.errors == 0
	report.Checks = checks.checks
	report.Errors, report.Warnings = checks.errors, checks.warnings
	if *asJSON {
		enc := json.NewEncoder(deps.stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(report)
	} else {
		printDoctorReport(deps.stdout, report)
	}
	if checks.errors > 0 {
		return exitStatus(1)
	}
	return nil
}

// doctorLibrary resolves the llama.cpp directory the service would load. An
// explicit path is used as given; auto checks the managed pack under root, then
// the process working directory (matching serving), and none disables it.
func doctorLibrary(dep *deployment, svc *serviceSettings, root, target, deviceProfileName string) (path, setting string) {
	if dep == nil {
		if llamapack.Check(root, target) == nil {
			return llamapack.DirIn(root, target), llamapack.DirIn(root, target)
		}
		return "", ""
	}
	setting = svc.lib
	switch setting {
	case "", "auto":
		// Prefer the managed pack under the install root (where setup installs
		// it), then fall back to the working-directory layout serving uses.
		if llamapack.Check(root, target) == nil {
			return llamapack.DirIn(root, target), setting
		}
		if resolved, err := profile.Library(deviceProfileName, "auto", false); err == nil && resolved != "" {
			return resolved, setting
		}
		return "", setting
	case "none":
		return "", setting
	default:
		if pathExists(setting) {
			return setting, setting
		}
		return "", setting
	}
}

func pathExists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}

func printDoctorReport(out io.Writer, report doctorReport) {
	fmt.Fprintf(out, "doctor: %s", report.Dir)
	if report.Config != "" {
		fmt.Fprintf(out, " (config %s)", report.Config)
	}
	fmt.Fprintln(out)
	for _, c := range report.Checks {
		fmt.Fprintf(out, "  %-5s %-8s %s\n", strings.ToUpper(c.Status), c.Name, c.Detail)
		if c.Remedy != "" {
			fmt.Fprintf(out, "        remedy: %s\n", c.Remedy)
		}
	}
	fmt.Fprintf(out, "summary: %d error(s), %d warning(s)\n", report.Errors, report.Warnings)
	switch {
	case report.Errors > 0:
		fmt.Fprintln(out, "doctor: FAILED")
	case report.Warnings > 0:
		fmt.Fprintln(out, "doctor: ok with warnings")
	default:
		fmt.Fprintln(out, "doctor: ok")
	}
}

// existingAncestor returns the nearest existing directory at or above path, so
// a free-space probe works before the install directory is created.
func existingAncestor(path string) string {
	for {
		if info, err := os.Stat(path); err == nil && info.IsDir() {
			return path
		}
		parent := filepath.Dir(path)
		if parent == path {
			return path
		}
		path = parent
	}
}

func dirExists(path string) bool {
	info, err := os.Stat(path)
	return err == nil && info.IsDir()
}

// estimateMemoryBytes sums the resident footprint the configured instances
// would need. Text models reuse the admission formulas; image models reserve
// their largest request. A positive resources.maxLoaded caps the resident set,
// so only the largest maxLoaded instances are summed; that is the worst case
// the loader can hold at once. Files that cannot be described are skipped; the
// model checks already report them.
// speechWorkerOverheadBytes approximates whisper.cpp's per-context state:
// KV self/cross/pad plus conv, encode, cross and decode buffers (~340 MiB
// for the small model). It is added to the ggml file size per instance.
const speechWorkerOverheadBytes = 384 << 20

func estimateMemoryBytes(dep *deployment) (need uint64, counted int) {
	if dep == nil {
		return 0, 0
	}
	var footprints []uint64
	add := func(bytes, instances uint64) {
		for range instances {
			footprints = append(footprints, bytes)
		}
	}
	for i := range dep.configs {
		cfg := &dep.configs[i]
		// Each replica is an independent resident instance, so its footprint
		// counts once per replica (empty means a single instance).
		instances := uint64(max(1, len(cfg.Replicas)))
		if cfg.Image != nil {
			spec, err := runtimepkg.DescribeImageModel(*cfg)
			if err != nil {
				continue
			}
			add(uint64(spec.EstimateMiB(spec.Defaults.MaxWidth, spec.Defaults.MaxHeight))<<20, instances)
			continue
		}
		if cfg.Speech != nil {
			spec, err := runtimepkg.DescribeSpeechModel(*cfg)
			if err != nil {
				continue
			}
			// The weights plus whisper.cpp's per-context state buffers, which
			// the small model measures at roughly 340 MiB.
			add(uint64(spec.Size)+speechWorkerOverheadBytes, instances)
			continue
		}
		desc, err := model.Describe(cfg.Path)
		if err != nil {
			continue
		}
		var projector int64
		if cfg.Options.MMProj != "" {
			if info, err := model.ResolveProjector(cfg.Options.MMProj); err == nil {
				projector = info.Size
			}
		}
		spec := model.Spec{KV: desc.KV, Weights: desc.Weights, Info: model.Info{Projector: model.Component{Size: projector}}}
		c := runtimepkg.EstimateCapacity(uint64(desc.FileBytes), spec, cfg.Options)
		add(c.TotalBytes, instances)
	}
	if len(footprints) == 0 {
		return 0, 0
	}
	if dep.svc != nil && dep.svc.maxLoaded > 0 && len(footprints) > dep.svc.maxLoaded {
		sort.Slice(footprints, func(i, j int) bool { return footprints[i] > footprints[j] })
		footprints = footprints[:dep.svc.maxLoaded]
	}
	for _, f := range footprints {
		need += f
	}
	return need, len(footprints)
}

// catalogRAMChecks compares host memory with the RAM guidance of every
// configured catalog entry. It is informational when the host figure is
// unknown, an error below the minimum and a warning below the recommendation.
func catalogRAMChecks(cat *catalog.Catalog, dep *deployment, total, available uint64, known bool, checks *doctorChecks) {
	if cat == nil || dep == nil {
		return
	}
	seen := map[string]bool{}
	for i := range dep.configs {
		cfg := &dep.configs[i]
		m, ok := catalogModelFor(cat, cfg.ID, configModelPath(cfg))
		if !ok || seen[m.Name] {
			continue
		}
		seen[m.Name] = true
		fit := m.CheckRAM(total, available, known)
		detail := fit.Describe()
		switch fit.Verdict {
		case catalog.RAMUnknown:
			checks.info("ram", detail)
		case catalog.RAMInsufficient:
			checks.fail("ram", detail, "choose a smaller model: tingly-infer setup --model NAME")
		case catalog.RAMTight:
			checks.warn("ram", detail, "close other processes, or choose a smaller model")
		default:
			checks.ok("ram", detail)
		}
	}
}

// catalogHardware maps configured model IDs back to the catalog so doctor can
// say whether the model class expects a GPU.
func catalogHardware(cat *catalog.Catalog, dep *deployment) catalog.Hardware {
	if cat == nil || dep == nil {
		return ""
	}
	for i := range dep.configs {
		if m, ok := cat.Get(dep.configs[i].ID); ok && (m.Hardware == catalog.HardwareGPU || m.Hardware == catalog.HardwareImage) {
			return m.Hardware
		}
	}
	return ""
}
