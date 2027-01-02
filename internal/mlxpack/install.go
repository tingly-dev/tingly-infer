// Install the pinned MLX runtime for macOS arm64 without cgo.
//
// The runtime is a pair of native libraries: libmlx.dylib plus mlx.metallib
// from the pinned mlx-metal wheel, and libmlxc.dylib built from the pinned
// mlx-c commit. See assets.go for the manifest and .design/mlx.md for the
// provisioning rules.
package mlxpack

import (
	"archive/tar"
	"archive/zip"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/installpack"
)

// options carries the build overrides. finalize and verify are seams for
// tests: they touch native tools and the dynamic loader, which tests must not.
type options struct {
	mlxc        string
	venv        string
	buildScript string
	finalize    func(string) error
	verify      func(string, spec) error
	run         commandRunner
	libDir      string
	ctx         context.Context
	offline     bool
	client      *http.Client
	logf        func(format string, args ...any)
	progress    func(installpack.Event)
}

type commandRunner func(name string, args ...string) ([]byte, error)

// lookPath is a seam for tests, which do not have the macOS build tools.
var lookPath = exec.LookPath

func (o options) withDefaults() options {
	if o.finalize == nil {
		o.finalize = finalizeDylib
	}
	if o.verify == nil {
		o.verify = func(dir string, sp spec) error {
			_, err := verifiedVersion(dir, sp)
			return err
		}
	}
	if o.run == nil {
		o.run = execRun
	}
	if o.libDir == "" {
		o.libDir = "lib"
	}
	if o.ctx == nil {
		o.ctx = context.Background()
	}
	if o.logf == nil {
		o.logf = func(string, ...any) {}
	}
	return o
}

func (o options) emit(e installpack.Event) {
	if o.progress != nil {
		o.progress(e)
	}
}

// fetch downloads one pinned file, reusing a verified cached copy and resuming
// a partial download. It emits start/progress/cached|downloaded events.
func (o options) fetch(url, file, name string, size int64, sum string) error {
	o.emit(installpack.Event{Status: "start", Name: name, Path: file, Total: size})
	fromCache, err := installpack.Download(o.ctx, o.client, url, file, name, size, sum, o.offline, func(done, total int64) {
		o.emit(installpack.Event{Status: "progress", Name: name, Path: file, Done: done, Total: total})
	})
	if err != nil {
		return err
	}
	status := "downloaded"
	if fromCache {
		status = "cached"
	}
	o.emit(installpack.Event{Status: status, Name: name, Path: file, Done: size, Total: size})
	return nil
}

func execRun(name string, args ...string) ([]byte, error) {
	cmd := exec.Command(name, args...)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return out, fmt.Errorf("%s %s: %w\n%s", name, strings.Join(args, " "), err, strings.TrimSpace(string(out)))
	}
	return out, nil
}

// verifyPin downloads the pinned wheels into a scratch directory and checks
// every size, wheel digest and member digest. It builds nothing, so it runs on
// any host and is suitable for CI.
func verifyPin(target string, sp spec, opt options) error {
	tmp, err := os.MkdirTemp(".", ".manifest-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)
	for _, w := range sp.wheels {
		if err := opt.fetch(w.url, filepath.Join(tmp, w.name), w.name, w.size, w.sha256); err != nil {
			return err
		}
	}
	for _, m := range sp.files {
		if err := extractZipMember(filepath.Join(tmp, m.wheel), m.path, filepath.Join(tmp, m.file), m.size, m.sha256); err != nil {
			return fmt.Errorf("%s: %w", m.wheel, err)
		}
	}
	opt.logf("manifest %s: MLX %s, mlx-c %s, %d wheels and %d members verified",
		target, sp.mlxVersion, sp.mlxc.commit, len(sp.wheels), len(sp.files))
	return nil
}

// installRuntime does the work; tests call it directly to exercise the
// download, extract, seal and atomic-publish path on any host.
func installRuntime(target string, sp spec, opt options) error {
	if sp.mlxVersion == "" {
		return fmt.Errorf("no pinned MLX runtime for %q", target)
	}
	opt = opt.withDefaults()
	if err := opt.checkHost(sp); err != nil {
		return err
	}
	dir := DirAt(opt.libDir, target)
	if _, err := os.Lstat(dir); err == nil {
		// Reuse the verified installation; a modified one must be removed by
		// the operator, the same rule as llama.cpp.
		if _, err := verifiedVersion(dir, sp); err != nil {
			return err
		}
		opt.emit(installpack.Event{Status: "present", Path: dir})
		return nil
	} else if !os.IsNotExist(err) {
		return err
	}

	// Fail before the ~45 MiB download if the fallback cannot build.
	if opt.mlxc == "" && sp.mlxc.archive == nil {
		if err := requireBuildTools(opt.venv != "", opt.run); err != nil {
			return err
		}
	}
	cache := filepath.Join(filepath.Dir(dir), ".archives")
	if err := os.MkdirAll(cache, 0o755); err != nil {
		return err
	}
	var source string
	_, err := installpack.Install(opt.ctx, installpack.InstallOptions{
		Dir: dir, NoRepair: true, Logf: opt.logf, Progress: opt.progress,
		// MLX keeps the existing rule: a modified installation is reported,
		// not silently repaired.
		Verify: func(dir string) error { _, err := verifiedVersion(dir, sp); return err },
		Seal: func(stage string) error {
			lib := filepath.Join(stage, "libmlxc.dylib")
			sum, err := shaFile(lib)
			if err != nil {
				return err
			}
			return Seal(stage, Meta{
				MLX:        sp.mlxVersion,
				MlxCCommit: sp.mlxc.commit,
				MlxCSource: source,
				MlxCSHA256: sum,
			})
		},
		Check: func(stage string) error { return opt.verify(stage, sp) },
		Stage: func(ctx context.Context, stage string) error {
			opt.ctx = ctx
			for _, w := range sp.wheels {
				if err := ctx.Err(); err != nil {
					return err
				}
				if err := opt.fetch(w.url, filepath.Join(cache, w.name), w.name, w.size, w.sha256); err != nil {
					return err
				}
			}
			for _, m := range sp.files {
				opt.emit(installpack.Event{Status: "extract", Name: m.wheel, Path: stage, Total: m.size})
				if err := extractZipMember(filepath.Join(cache, m.wheel), m.path, filepath.Join(stage, m.file), m.size, m.sha256); err != nil {
					return fmt.Errorf("%s: %w", m.wheel, err)
				}
			}
			lib := filepath.Join(stage, "libmlxc.dylib")
			switch {
			case opt.mlxc != "":
				if err := copyFile(opt.mlxc, lib); err != nil {
					return err
				}
				source = "local:" + opt.mlxc
				if err := opt.finalize(lib); err != nil {
					return fmt.Errorf("prepare %s: %w", opt.mlxc, err)
				}
			case sp.mlxc.archive != nil:
				a := sp.mlxc.archive
				file := filepath.Join(cache, a.name)
				if err := opt.fetch(a.url, file, a.name, a.size, a.sha256); err != nil {
					return err
				}
				if err := extractTarMember(file, a.member, lib, a.memberSize, a.memberSHA256); err != nil {
					return fmt.Errorf("%s: %w", a.name, err)
				}
				source = "archive:" + a.sha256
				if err := requireSiblingLink(lib); err != nil {
					return fmt.Errorf("prebuilt %s: %w", a.name, err)
				}
			default:
				if err := buildFromSource(stage, sp, opt, cache); err != nil {
					return err
				}
				source = "build"
				if err := opt.finalize(lib); err != nil {
					return fmt.Errorf("prepare built libmlxc: %w", err)
				}
			}
			return nil
		},
	})
	if err != nil {
		return err
	}
	opt.logf("installed MLX %s runtime in %s (libmlxc: %s)", sp.mlxVersion, dir, source)
	return nil
}

// InstallOptions controls one MLX runtime install.
type InstallOptions struct {
	// LibDir is the directory holding versioned runtime directories, so target
	// lands in LibDir/mlx/<Version>/<target>. Empty means "lib".
	LibDir string
	// Offline forbids network access: only verified wheels already in the
	// archive cache may be used.
	Offline bool
	// Client is used for wheel downloads. Nil gets a 30 minute timeout.
	Client *http.Client
	// Logf receives human progress lines. Nil is silent.
	Logf func(format string, args ...any)
	// Progress receives install steps. Nil is silent.
	Progress func(installpack.Event)
	// MlxC supplies an existing libmlxc.dylib built from the pinned mlx-c
	// commit instead of building one.
	MlxC string
	// Venv is a Python venv that already has the pinned mlx installed; it is
	// used as the build fallback.
	Venv string
}

// InstallResult reports where a runtime was installed.
type InstallResult struct {
	Dir   string
	State string // installpack.StatePresent or installpack.StateInstalled
}

// Install installs the pinned MLX runtime for target. It verifies an existing
// installation and returns StatePresent; a modified installation is reported
// as an error and must be removed by the operator.
func Install(ctx context.Context, target string, opt InstallOptions) (InstallResult, error) {
	if runtime.GOOS != "darwin" || runtime.GOARCH != "arm64" {
		return InstallResult{}, fmt.Errorf("the %s MLX runtime is built and loaded on macOS arm64; this host is %s/%s", target, runtime.GOOS, runtime.GOARCH)
	}
	sp, ok := packages[target]
	if !ok {
		return InstallResult{}, fmt.Errorf("no pinned MLX runtime for %q; MLX is provisioned for macOS arm64 only", target)
	}
	dir := DirAt(opt.LibDir, target)
	if opt.LibDir == "" {
		dir = Dir(target)
	}
	existed, statErr := pathExists(dir)
	o := options{
		mlxc: opt.MlxC, venv: opt.Venv, libDir: opt.LibDir,
		ctx: ctx, offline: opt.Offline, client: opt.Client,
		logf: opt.Logf, progress: opt.Progress,
	}
	if err := installRuntime(target, sp, o); err != nil {
		return InstallResult{}, err
	}
	state := installpack.StateInstalled
	if existed && statErr == nil {
		state = installpack.StatePresent
	}
	return InstallResult{Dir: dir, State: state}, nil
}

// InstalledVersion verifies an installed MLX runtime without downloading and
// returns the version libmlxc reports on macOS. On other hosts the libraries
// are verified by receipt only and the version is empty.
func InstalledVersion(libDir, target string) (string, error) {
	sp, ok := packages[target]
	if !ok {
		return "", fmt.Errorf("no pinned MLX runtime for %q", target)
	}
	dir := Dir(target)
	if libDir != "" {
		dir = DirAt(libDir, target)
	}
	return verifiedVersion(dir, sp)
}

// CheckInstalled verifies an installed MLX runtime without downloading.
func CheckInstalled(libDir, target string) error {
	_, err := InstalledVersion(libDir, target)
	return err
}

// VerifyManifest downloads the pinned wheels and verifies every size, wheel
// digest and member digest without installing anything.
func VerifyManifest(target string, client *http.Client, logf func(format string, args ...any)) error {
	sp, ok := packages[target]
	if !ok {
		return fmt.Errorf("no pinned MLX runtime for %q", target)
	}
	opt := options{client: client, logf: logf}.withDefaults()
	return verifyPin(target, sp, opt)
}

// PackageOptions controls Package.
type PackageOptions struct {
	MlxC   string
	Venv   string
	Client *http.Client
	Logf   func(format string, args ...any)
}

// Package builds the pinned runtime pair on an Apple Silicon Mac and writes
// the libmlxc release archive to out.
func Package(out string, opt PackageOptions) error {
	o := options{mlxc: opt.MlxC, venv: opt.Venv, client: opt.Client, logf: opt.Logf}.withDefaults()
	return packageRuntimeWithLogf(out, o)
}

func pathExists(path string) (bool, error) {
	_, err := os.Lstat(path)
	if os.IsNotExist(err) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	return true, nil
}

// buildFromSource builds libmlxc with script/mlxrt/build.sh against a venv
// that contains the pinned mlx and mlx-metal wheels.
func buildFromSource(stage string, sp spec, opt options, cache string) error {
	run := opt.run
	if run == nil {
		run = execRun
	}
	script := opt.buildScript
	if script == "" {
		var err error
		if script, err = repoFile("script/mlxrt/build.sh"); err != nil {
			return err
		}
	}
	if err := requireBuildTools(opt.venv != "", run); err != nil {
		return err
	}

	venv := opt.venv
	if venv == "" {
		venv = filepath.Join(filepath.Dir(stage), "venv")
		if _, err := run("uv", "venv", "--python", sp.python, venv); err != nil {
			return fmt.Errorf("create the build venv: %w", err)
		}
		args := []string{"pip", "install", "--python", filepath.Join(venv, "bin", "python"), "--no-index"}
		for _, w := range sp.wheels {
			args = append(args, filepath.Join(cache, w.name))
		}
		if _, err := run("uv", args...); err != nil {
			return fmt.Errorf("install the pinned wheels into the build venv: %w", err)
		}
	} else if _, err := os.Stat(filepath.Join(venv, "bin", "python")); err != nil {
		return fmt.Errorf("venv %s: %w; it must contain mlx==%s", venv, err, sp.mlxVersion)
	}

	out := filepath.Join(filepath.Dir(stage), "mlxc")
	if _, err := run("bash", script, venv, out); err != nil {
		return fmt.Errorf("build libmlxc from mlx-c %s: %w", sp.mlxc.commit, err)
	}
	built := filepath.Join(out, "libmlxc.dylib")
	if err := copyFile(built, filepath.Join(stage, "libmlxc.dylib")); err != nil {
		return fmt.Errorf("the build produced no usable libmlxc.dylib: %w", err)
	}
	return nil
}

// requireBuildTools reports every missing prerequisite at once. Xcode command
// line tools supply clang, install_name_tool and codesign; uv supplies a
// Python 3.12 interpreter and installs the pinned wheels.
func requireBuildTools(hasVenv bool, run commandRunner) error {
	var missing []string
	for _, tool := range []string{"bash", "git", "cmake", "xcrun", "install_name_tool", "codesign"} {
		if _, err := lookPath(tool); err != nil {
			missing = append(missing, tool)
		}
	}
	if !hasVenv {
		if _, err := lookPath("uv"); err != nil {
			missing = append(missing, "uv")
		}
	}
	if len(missing) > 0 {
		return fmt.Errorf("building libmlxc from source needs CMake, Xcode command line tools (clang, install_name_tool, codesign), git, and uv for a Python 3.12 venv; missing: %s\n"+
			"Pass -mlxc <libmlxc.dylib> or -venv <venv with mlx==%s> to skip the venv setup", strings.Join(missing, ", "), Version)
	}
	if _, err := run("xcrun", "--find", "clang"); err != nil {
		return fmt.Errorf("Xcode command line tools are installed but clang is not available: %w", err)
	}
	// Ninja is optional: build.sh falls back to the default CMake generator.
	return nil
}

// checkHost rejects a macOS host older than the pinned wheels support. On
// other hosts it does nothing: callers there only exercise the fake-install
// seams in tests.
func (o options) checkHost(sp spec) error {
	if runtime.GOOS != "darwin" {
		return nil
	}
	out, err := o.run("sw_vers", "-productVersion")
	if err != nil {
		return fmt.Errorf("read the macOS version: %w", err)
	}
	return checkMacOSVersion(strings.TrimSpace(string(out)), sp.mlxVersion)
}

// checkMacOSVersion reports whether a macOS product version meets the pinned
// runtime's minimum (derived from the manifest's macosx_<major>_0 wheel tag).
func checkMacOSVersion(version, mlxVersion string) error {
	major := version
	if i := strings.IndexByte(major, '.'); i >= 0 {
		major = major[:i]
	}
	n, err := strconv.Atoi(major)
	if err != nil {
		return fmt.Errorf("cannot parse macOS version %q", version)
	}
	if n < minMacOSMajor {
		return fmt.Errorf("MLX %s requires macOS %d or newer (this host reports %s)", mlxVersion, minMacOSMajor, version)
	}
	return nil
}

// finalizeDylib makes libmlxc load the sibling libmlx.dylib. mlx-c is linked
// with @rpath/libmlx.dylib; rewriting that to @loader_path lets the pair live
// in one directory without DYLD_LIBRARY_PATH. Editing invalidates the ad-hoc
// signature, so re-sign it.
func finalizeDylib(file string) error {
	if runtime.GOOS != "darwin" {
		return nil
	}
	out, err := execRun("otool", "-L", file)
	if err != nil {
		return err
	}
	linked := string(out)
	if strings.Contains(linked, "@loader_path/libmlx.dylib") {
		return nil
	}
	if !strings.Contains(linked, "@rpath/libmlx.dylib") {
		return fmt.Errorf("%s does not link @rpath/libmlx.dylib (otool -L:\n%s)", file, linked)
	}
	if _, err := execRun("install_name_tool", "-change", "@rpath/libmlx.dylib", "@loader_path/libmlx.dylib", file); err != nil {
		return err
	}
	if _, err := execRun("codesign", "--force", "--sign", "-", file); err != nil {
		return err
	}
	out, err = execRun("otool", "-L", file)
	if err != nil {
		return err
	}
	if !strings.Contains(string(out), "@loader_path/libmlx.dylib") {
		return fmt.Errorf("%s still does not link @loader_path/libmlx.dylib after install_name_tool", file)
	}
	return nil
}

// requireSiblingLink rejects a prebuilt libmlxc that would look for libmlx
// through an rpath we do not install, since patching it would change the
// pinned digest.
func requireSiblingLink(file string) error {
	if runtime.GOOS != "darwin" {
		return nil
	}
	out, err := execRun("otool", "-L", file)
	if err != nil {
		return err
	}
	if !strings.Contains(string(out), "@loader_path/libmlx.dylib") {
		return fmt.Errorf("%s does not reference @loader_path/libmlx.dylib; package it with script/mlxrt/package.sh (otool -L:\n%s)", file, out)
	}
	return nil
}

func verifiedVersion(dir string, sp spec) (string, error) {
	if err := Verify(dir); err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return "", fmt.Errorf("MLX runtime is not installed in %s; run task mlx:fetch", dir)
		}
		return "", err
	}
	meta, err := ReadMeta(dir)
	if err != nil {
		return "", err
	}
	if meta.MLX != Version || meta.MLX != sp.mlxVersion {
		return "", fmt.Errorf("installed MLX %s but this build pins %s; remove %s and run task mlx:fetch", meta.MLX, sp.mlxVersion, dir)
	}
	if meta.MlxCCommit != sp.mlxc.commit {
		return "", fmt.Errorf("installed libmlxc from %s but this build pins %s; remove %s and run task mlx:fetch", meta.MlxCCommit, sp.mlxc.commit, dir)
	}
	if runtime.GOOS != "darwin" {
		return "", nil
	}
	version, err := loadRuntime(dir)
	if err != nil {
		return "", err
	}
	if !sameVersion(version, sp.mlxVersion) {
		return "", fmt.Errorf("MLX version mismatch: libmlxc reports %s while libmlx is %s; both halves must be built against one MLX release. Remove %s and run task mlx:fetch", version, sp.mlxVersion, dir)
	}
	return version, nil
}

// loadRuntime is a seam for tests, which write fake libraries.
var loadRuntime = loadPair

// loadPair loads libmlx first, then lets the mlx package open libmlxc, which resolves
// every mlx-c symbol the binding uses and reads mlx_version. The
// implementation is macOS-only (see load_darwin.go and load_other.go).

// sameVersion compares release versions, ignoring a trailing build suffix.
func sameVersion(a, b string) bool {
	trim := func(s string) string {
		s = strings.TrimSpace(s)
		if i := strings.IndexAny(s, "-+ "); i >= 0 {
			s = s[:i]
		}
		return s
	}
	return trim(a) == trim(b)
}

// packageRuntime builds the pair on an Apple Silicon Mac and writes the
// libmlxc release archive that assets.go can pin as mlxc.archive.
func packageRuntimeWithLogf(out string, opt options) error {
	if runtime.GOOS != "darwin" || runtime.GOARCH != "arm64" {
		return fmt.Errorf("packaging the MLX runtime needs macOS arm64 (this host is %s/%s); run it on an Apple Silicon Mac or in CI", runtime.GOOS, runtime.GOARCH)
	}
	sp := packages["darwin-arm64"]
	opt = opt.withDefaults()
	if err := opt.checkHost(sp); err != nil {
		return err
	}
	if opt.mlxc == "" {
		if err := requireBuildTools(opt.venv != "", opt.run); err != nil {
			return err
		}
	}
	if err := os.MkdirAll(out, 0755); err != nil {
		return err
	}
	cache := filepath.Join(out, ".archives")
	if err := os.MkdirAll(cache, 0755); err != nil {
		return err
	}
	tmp, err := os.MkdirTemp(out, ".package-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)
	stage := filepath.Join(tmp, "runtime")
	if err := os.MkdirAll(stage, 0755); err != nil {
		return err
	}
	for _, w := range sp.wheels {
		if err := opt.fetch(w.url, filepath.Join(cache, w.name), w.name, w.size, w.sha256); err != nil {
			return err
		}
	}
	for _, m := range sp.files {
		if err := extractZipMember(filepath.Join(cache, m.wheel), m.path, filepath.Join(stage, m.file), m.size, m.sha256); err != nil {
			return err
		}
	}
	lib := filepath.Join(stage, "libmlxc.dylib")
	if opt.mlxc != "" {
		if err := copyFile(opt.mlxc, lib); err != nil {
			return err
		}
	} else if err := buildFromSource(stage, sp, opt, cache); err != nil {
		return err
	}
	if err := opt.finalize(lib); err != nil {
		return err
	}
	sum, err := shaFile(lib)
	if err != nil {
		return err
	}
	source := "package"
	if opt.mlxc != "" {
		// The operator vouches that the supplied dylib came from the pinned commit.
		source = "local:" + opt.mlxc
	}
	if err := Seal(stage, Meta{
		MLX:        sp.mlxVersion,
		MlxCCommit: sp.mlxc.commit,
		MlxCSource: source,
		MlxCSHA256: sum,
	}); err != nil {
		return err
	}
	if err := opt.verify(stage, sp); err != nil {
		return err
	}

	name := fmt.Sprintf("libmlxc-%s-darwin-arm64.tar.gz", Version)
	archive := filepath.Join(out, name)
	archiveSize, archiveSum, err := writeTarGz(archive, lib)
	if err != nil {
		return err
	}
	opt.logf("archive: %s\nsize: %d\nsha256: %s", archive, archiveSize, archiveSum)
	opt.logf("member: libmlxc.dylib size=%d sha256=%s", mustSize(lib), sum)
	opt.logf("Set these in script/mlx/assets.go under mlxc.archive once the archive is published.")
	return nil
}

func writeTarGz(dest, file string) (int64, string, error) {
	info, err := os.Stat(file)
	if err != nil {
		return 0, "", err
	}
	f, err := os.CreateTemp(filepath.Dir(dest), ".archive-*")
	if err != nil {
		return 0, "", err
	}
	defer os.Remove(f.Name())
	h := sha256.New()
	gz := gzip.NewWriter(io.MultiWriter(f, h))
	tw := tar.NewWriter(gz)
	if err := tw.WriteHeader(&tar.Header{
		Name:     "libmlxc.dylib",
		Mode:     0755,
		Size:     info.Size(),
		ModTime:  time.Unix(0, 0),
		Typeflag: tar.TypeReg,
	}); err != nil {
		return 0, "", err
	}
	in, err := os.Open(file)
	if err != nil {
		return 0, "", err
	}
	if _, err := io.Copy(tw, in); err != nil {
		in.Close()
		return 0, "", err
	}
	if err := in.Close(); err != nil {
		return 0, "", err
	}
	if err := tw.Close(); err != nil {
		return 0, "", err
	}
	if err := gz.Close(); err != nil {
		return 0, "", err
	}
	if err := f.Close(); err != nil {
		return 0, "", err
	}
	written, err := fileSize(f.Name())
	if err != nil {
		return 0, "", err
	}
	if err := os.Rename(f.Name(), dest); err != nil {
		return 0, "", err
	}
	return written, fmt.Sprintf("%x", h.Sum(nil)), nil
}

func fileSize(path string) (int64, error) {
	info, err := os.Stat(path)
	if err != nil {
		return 0, err
	}
	return info.Size(), nil
}

func mustSize(path string) int64 {
	info, err := os.Stat(path)
	if err != nil {
		return 0
	}
	return info.Size()
}

// download fetches one pinned file without progress reporting. Tests and the
// manifest verifier use it; Install goes through options.fetch so progress and
// cancellation reach the downloader.
func download(url, file, name string, size int64, sum string) error {
	return options{}.withDefaults().fetch(url, file, name, size, sum)
}

func extractZipMember(wheel, name, dest string, size int64, sum string) error {
	z, err := zip.OpenReader(wheel)
	if err != nil {
		return err
	}
	defer z.Close()
	for _, entry := range z.File {
		if entry.Name != name {
			continue
		}
		if !entry.Mode().IsRegular() {
			return fmt.Errorf("%s is not a regular file", name)
		}
		r, err := entry.Open()
		if err != nil {
			return err
		}
		err = writeVerified(dest, r, size, sum)
		r.Close()
		return err
	}
	return fmt.Errorf("no %s in %s", name, wheel)
}

func extractTarMember(archive, name, dest string, size int64, sum string) error {
	f, err := os.Open(archive)
	if err != nil {
		return err
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		return err
	}
	defer gz.Close()
	tr := tar.NewReader(gz)
	want := path.Base(name)
	for {
		h, err := tr.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			return err
		}
		if path.Base(h.Name) != want {
			continue
		}
		if h.Typeflag != tar.TypeReg && h.Typeflag != tar.TypeRegA {
			return fmt.Errorf("%s is not a regular file", h.Name)
		}
		return writeVerified(dest, tr, size, sum)
	}
	return fmt.Errorf("no %s in %s", name, archive)
}

// writeVerified writes r to dest only if it has the expected size and digest.
func writeVerified(dest string, r io.Reader, size int64, sum string) error {
	f, err := os.CreateTemp(filepath.Dir(dest), ".extract-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	h := sha256.New()
	n, err := io.Copy(io.MultiWriter(f, h), io.LimitReader(r, size+1))
	closeErr := f.Close()
	if err != nil {
		return err
	}
	if n != size || fmt.Sprintf("%x", h.Sum(nil)) != sum {
		return fmt.Errorf("size or SHA-256 mismatch (got %d bytes)", n)
	}
	if closeErr != nil {
		return closeErr
	}
	if err := os.Chmod(f.Name(), 0755); err != nil {
		return err
	}
	return os.Rename(f.Name(), dest)
}

func copyFile(src, dest string) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	info, err := in.Stat()
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() {
		return fmt.Errorf("%s is not a regular file", src)
	}
	out, err := os.OpenFile(dest, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0755)
	if err != nil {
		return err
	}
	_, err = io.Copy(out, in)
	closeErr := out.Close()
	if err != nil {
		return err
	}
	return closeErr
}

func shaFile(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return fmt.Sprintf("%x", h.Sum(nil)), nil
}

// repoFile locates a file from the repository root without a broad search: it
// walks up from the working directory and stops at the first go.mod.
func repoFile(rel string) (string, error) {
	dir, err := os.Getwd()
	if err != nil {
		return "", err
	}
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			p := filepath.Join(dir, rel)
			if _, err := os.Stat(p); err == nil {
				return p, nil
			}
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			break
		}
		dir = parent
	}
	return "", fmt.Errorf("%s not found; run from the tingly-infer repository root", rel)
}
