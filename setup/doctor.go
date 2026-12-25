package setup

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"

	"github.com/tingly-dev/tingly-infer/catalog"
	"github.com/tingly-dev/tingly-infer/internal/backend/mlxgo"
	"github.com/tingly-dev/tingly-infer/internal/llamapack"
	"github.com/tingly-dev/tingly-infer/internal/mlxpack"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/sdcpppack"
	"github.com/tingly-dev/tingly-infer/internal/whisperpack"
)

// FileStatus reports one model file checked offline.
type FileStatus struct {
	Role   string
	Path   string
	State  string // present, missing, mismatch
	Size   int64
	Detail string
}

// RuntimeStatus reports one native runtime checked offline.
type RuntimeStatus struct {
	Runtime  Runtime
	Version  string
	Target   string
	Dir      string
	State    string // present, missing, outdated, invalid, unsupported
	Detail   string
	Required bool
}

// Report is the offline result of Doctor. OK is true when Errors is empty.
type Report struct {
	OK       bool
	Model    string
	Dir      string
	LibDir   string
	Files    []FileStatus
	Runtimes []RuntimeStatus
	RAM      catalog.RAMFit
	Warnings []string
	Errors   []string
}

// Doctor verifies every model file's digest and every runtime receipt under
// opts without network access. Missing, mismatched or outdated resources are
// collected in Errors; warnings do not clear OK.
func Doctor(ctx context.Context, plan *ModelPlan, opts Options) (*Report, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if plan == nil {
		return nil, errors.New("setup: nil plan")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	dir, libDir, err := resolvePaths(opts)
	if err != nil {
		return nil, err
	}
	rep := &Report{Model: plan.Model.Name, Dir: dir, LibDir: libDir, RAM: plan.RAM}
	for _, fp := range plan.Files {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		path := filepath.Join(dir, fp.RelPath)
		st := FileStatus{Role: fp.Role, Path: path, Size: fp.Size}
		info, statErr := os.Stat(path)
		switch {
		case statErr != nil && errors.Is(statErr, fs.ErrNotExist):
			st.State = StateMissing
			st.Detail = "file does not exist"
			rep.Errors = append(rep.Errors, fmt.Sprintf("model %s %s is missing", fp.Role, path))
		case statErr != nil:
			st.State = StateInvalid
			st.Detail = statErr.Error()
			rep.Errors = append(rep.Errors, fmt.Sprintf("model %s %s: %v", fp.Role, path, statErr))
		case !info.Mode().IsRegular():
			st.State = StateInvalid
			st.Detail = "not a regular file"
			rep.Errors = append(rep.Errors, fmt.Sprintf("model %s %s is not a regular file", fp.Role, path))
		default:
			if verr := catalog.VerifyFile(path, fp.Size, fp.SHA256); verr != nil {
				st.State = StateMismatch
				st.Detail = verr.Error()
				rep.Errors = append(rep.Errors, fmt.Sprintf("model %s %s: %v", fp.Role, path, verr))
			} else {
				st.State = StatePresent
				st.Detail = "sha256 verified"
			}
		}
		rep.Files = append(rep.Files, st)
	}
	if plan.Model.Hardware == catalog.HardwareMLX && len(plan.Files) > 0 && allPresent(rep.Files) {
		modelDir := filepath.Dir(filepath.Join(dir, plan.Files[0].RelPath))
		if err := checkMLXDir(modelDir, rep.Files, plan.Files); err != nil {
			rep.Errors = append(rep.Errors, fmt.Sprintf("model directory %s: %v", modelDir, err))
		}
	}
	for _, rp := range plan.Runtimes {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		st := checkRuntime(rp, libDir)
		rep.Runtimes = append(rep.Runtimes, st)
		switch st.State {
		case StatePresent:
		case StateUnsupported:
			rep.Warnings = append(rep.Warnings, fmt.Sprintf("runtime %s: %s", rp.Runtime, st.Detail))
		default:
			msg := fmt.Sprintf("runtime %s %s: %s", rp.Runtime, st.State, st.Detail)
			// A broken installation is always an error; an absent or stale
			// runtime is only an error when the model cannot fall back.
			if rp.Required || st.State == StateInvalid {
				rep.Errors = append(rep.Errors, msg)
			} else {
				rep.Warnings = append(rep.Warnings, msg)
			}
		}
	}
	switch plan.RAM.Verdict {
	case catalog.RAMInsufficient:
		rep.Errors = append(rep.Errors, "memory: "+plan.RAM.Describe())
	case catalog.RAMTight:
		rep.Warnings = append(rep.Warnings, "memory: "+plan.RAM.Describe())
	}
	rep.OK = len(rep.Errors) == 0
	return rep, nil
}

// CheckRuntime reports whether a planned runtime is installed under
// opts.LibDir (or opts.Dir/lib, or ./lib when both are empty) without
// downloading. It is the offline check behind each runtime script's -check
// flag.
func CheckRuntime(rt RuntimePlan, opts Options) RuntimeStatus {
	libDir := strings.TrimSpace(opts.LibDir)
	if libDir == "" {
		if dir := strings.TrimSpace(opts.Dir); dir != "" {
			libDir = filepath.Join(dir, "lib")
		} else {
			libDir = "lib"
		}
	}
	return checkRuntime(rt, libDir)
}

func checkRuntime(rp RuntimePlan, libDir string) RuntimeStatus {
	st := RuntimeStatus{Runtime: rp.Runtime, Version: rp.Version, Target: rp.Target, Required: rp.Required}
	if rp.RelDir != "" {
		st.Dir = filepath.Join(libDir, rp.RelDir)
	}
	if !rp.Supported {
		st.State = StateUnsupported
		st.Detail = rp.Reason
		if rp.Note != "" {
			st.Detail += "; " + rp.Note
		}
		return st
	}
	if _, err := os.Lstat(st.Dir); err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			if ver, dir, ok := outdatedRuntime(rp, libDir); ok {
				st.State = StateOutdated
				st.Detail = fmt.Sprintf("found version %s at %s; pinned is %s", ver, dir, rp.Version)
				return st
			}
			st.State = StateMissing
			st.Detail = fmt.Sprintf("not installed at %s", st.Dir)
			return st
		}
		st.State = StateInvalid
		st.Detail = err.Error()
		return st
	}
	var err error
	switch rp.Runtime {
	case RuntimeLlama:
		err = llamapack.CheckAt(libDir, rp.Target)
	case RuntimeWhisper:
		err = whisperpack.CheckAt(libDir, rp.Target)
	case RuntimeSDCPP:
		err = sdcpppack.CheckAt(libDir, rp.Target)
	case RuntimeMLX:
		err = mlxpack.CheckInstalled(libDir, rp.Target)
	default:
		err = fmt.Errorf("unknown runtime %q", rp.Runtime)
	}
	if err != nil {
		st.State = StateInvalid
		st.Detail = err.Error()
		return st
	}
	st.State = StatePresent
	st.Detail = st.Dir
	return st
}

// outdatedRuntime looks for another version directory of the same runtime and
// target, so Doctor can report an installed but stale runtime.
func outdatedRuntime(rp RuntimePlan, libDir string) (version, dir string, ok bool) {
	parts := strings.Split(filepath.ToSlash(rp.RelDir), "/")
	switch len(parts) {
	case 2: // llama: libDir/<version>/<target>
		return findRuntimeVersion(libDir, parts[0], parts[1])
	case 3: // kind/version/target
		return findRuntimeVersion(filepath.Join(libDir, parts[0]), parts[1], parts[2])
	}
	return "", "", false
}

func findRuntimeVersion(parent, pinnedVersion, target string) (string, string, bool) {
	entries, err := os.ReadDir(parent)
	if err != nil {
		return "", "", false
	}
	for _, e := range entries {
		name := e.Name()
		if !e.IsDir() || name == pinnedVersion || strings.HasPrefix(name, ".") {
			continue
		}
		cand := filepath.Join(parent, name, target)
		if info, err := os.Stat(cand); err == nil && info.IsDir() {
			return name, cand, true
		}
	}
	return "", "", false
}

// Remove deletes the model files described by plan under opts and returns the
// paths it removed. Managed runtime directories are shared by every model using
// opts.LibDir, so they are removed only when opts.RemoveRuntimes is set. Remove
// never removes files it does not own, never touches the Hugging Face cache,
// and refuses paths that would escape opts.Dir or opts.LibDir.
func Remove(ctx context.Context, plan *ModelPlan, opts Options) ([]string, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if plan == nil {
		return nil, errors.New("setup: nil plan")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	dir, libDir, err := resolvePaths(opts)
	if err != nil {
		return nil, err
	}
	var removed []string
	for _, fp := range plan.Files {
		if err := ctx.Err(); err != nil {
			return removed, err
		}
		path := filepath.Join(dir, fp.RelPath)
		if !within(dir, path) {
			return removed, fmt.Errorf("setup: refusing to remove %s outside %s", path, dir)
		}
		info, statErr := os.Lstat(path)
		if statErr != nil {
			if errors.Is(statErr, fs.ErrNotExist) {
				continue
			}
			return removed, statErr
		}
		if info.IsDir() {
			continue
		}
		if err := os.Remove(path); err != nil {
			return removed, err
		}
		removed = append(removed, path)
	}
	modelDir := filepath.Join(dir, "models", plan.Model.Name)
	if !within(dir, modelDir) {
		return removed, fmt.Errorf("setup: refusing to remove %s outside %s", modelDir, dir)
	}
	if entries, err := os.ReadDir(modelDir); err == nil && len(entries) == 0 {
		if os.Remove(modelDir) == nil {
			removed = append(removed, modelDir)
		}
	}
	if !opts.RemoveRuntimes {
		return removed, nil
	}
	for _, rp := range plan.Runtimes {
		if err := ctx.Err(); err != nil {
			return removed, err
		}
		if !rp.Supported || rp.RelDir == "" {
			continue
		}
		path := filepath.Join(libDir, rp.RelDir)
		if !within(libDir, path) {
			return removed, fmt.Errorf("setup: refusing to remove %s outside %s", path, libDir)
		}
		if _, err := os.Lstat(path); err != nil {
			if errors.Is(err, fs.ErrNotExist) {
				continue
			}
			return removed, err
		}
		if err := os.RemoveAll(path); err != nil {
			return removed, err
		}
		removed = append(removed, path)
	}
	return removed, nil
}

// within reports whether path is strictly inside root.
func within(root, path string) bool {
	rel, err := filepath.Rel(root, path)
	if err != nil || rel == "." || rel == ".." || filepath.IsAbs(rel) {
		return false
	}
	return !strings.HasPrefix(rel, ".."+string(filepath.Separator))
}

func allPresent(files []FileStatus) bool {
	for _, f := range files {
		if f.State != StatePresent {
			return false
		}
	}
	return true
}

// checkMLXDir confirms that verified MLX files form a directory the MLX
// backend can serve: the plan derives from config.json and the safetensors
// headers, the Go graph implements the family, and the tokenizer and chat
// template resolve. It loads no native library. The files were just verified
// against their pins, so those digests seed the resolver's cache instead of
// hashing the weights a second time.
func checkMLXDir(dir string, files []FileStatus, pins []FilePlan) error {
	cache, err := model.NewDigestCache([]string{dir})
	if err != nil {
		return err
	}
	for i, f := range files {
		if st, err := os.Stat(f.Path); err == nil && i < len(pins) {
			cache.Store(f.Path, st, pins[i].SHA256)
		}
	}
	spec, err := model.ResolveMLX(dir, false, model.ResolveOptions{Cache: cache})
	if err != nil {
		return err
	}
	return mlxgo.CheckPlan(spec.MLX.Plan)
}
