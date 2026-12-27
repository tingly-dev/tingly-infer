package setup

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"github.com/tingly-dev/tingly-infer/catalog"
	"github.com/tingly-dev/tingly-infer/hfcache"
	"github.com/tingly-dev/tingly-infer/internal/installpack"
	"github.com/tingly-dev/tingly-infer/internal/llamapack"
	"github.com/tingly-dev/tingly-infer/internal/mlxpack"
	"github.com/tingly-dev/tingly-infer/internal/modelfetch"
	"github.com/tingly-dev/tingly-infer/internal/sdcpppack"
	"github.com/tingly-dev/tingly-infer/internal/whisperpack"
)

// Errors surfaced by Ensure and EnsureRuntime. They wrap the underlying
// package errors, so errors.Is also matches hfcache / installpack sentinels.
var (
	// ErrOffline means a required file or archive was not cached and downloads
	// are disabled.
	ErrOffline = errors.New("setup: offline")
	// ErrDigestMismatch means downloaded bytes or an existing file did not match
	// the pinned SHA-256.
	ErrDigestMismatch = errors.New("setup: digest mismatch")
	// ErrSizeMismatch means a file was larger or smaller than advertised.
	ErrSizeMismatch = errors.New("setup: size mismatch")
)

// Stage groups progress events.
type Stage string

const (
	StageRuntime Stage = "runtime"
	StageModel   Stage = "model"
)

// Action is the kind of progress event.
type Action string

const (
	ActionStart      Action = "start"
	ActionProgress   Action = "progress"
	ActionCached     Action = "cached"
	ActionDownloaded Action = "downloaded"
	ActionExtract    Action = "extract"
	ActionInstall    Action = "install"
	ActionPresent    Action = "present"
	ActionInstalled  Action = "installed"
	ActionFetched    Action = "fetched"
	ActionSkip       Action = "skip"
)

// Event reports progress through Ensure and EnsureRuntime. Calls are serialized
// on the goroutine calling the callback; the callback must not block.
//
// For model files, Name is the model name, Path is the repository path, Dest
// is the local path and Done/Total are bytes. For runtimes, Name is the runtime
// kind, Path is an archive asset name where applicable and Dest is the archive
// or runtime directory.
type Event struct {
	Stage     Stage
	Action    Action
	Name      string
	Path      string
	Dest      string
	Done      int64
	Total     int64
	FromCache bool
	Message   string
}

// MLXOptions carries optional inputs for installing the MLX runtime.
type MLXOptions struct {
	// MlxC is an existing libmlxc.dylib built from the pinned mlx-c commit.
	// Empty builds it from source on macOS arm64.
	MlxC string
	// Venv is a Python virtualenv that already has the pinned mlx installed,
	// used when building libmlxc from source.
	Venv string
}

// Options controls Ensure, EnsureRuntime, Doctor and Remove.
type Options struct {
	// Dir is the install root holding models/<name>/ and the default lib/.
	// Empty uses TINGLY_INFER_DIR or ~/.tingly-infer.
	Dir string
	// LibDir is the root holding versioned native runtimes. Empty uses Dir/lib.
	LibDir string
	// CacheDir overrides the Hugging Face hub cache. Empty uses the standard
	// HF_HUB_CACHE / HF_HOME / ~/.cache/huggingface/hub search order, so the
	// cache is shared with huggingface-cli.
	CacheDir string
	// Endpoint is a Hugging Face endpoint or mirror for this call.
	Endpoint string
	// Offline forbids network access for both model files and runtime
	// archives; only verified local caches are used.
	Offline bool
	// Concurrency caps simultaneous model file downloads; zero uses hfcache's
	// default.
	Concurrency int
	// NoRepair leaves a damaged runtime in place and reports its verification
	// error instead of rotating it aside and reinstalling.
	NoRepair bool
	// SkipRuntimes installs model files only.
	SkipRuntimes bool
	// RemoveRuntimes lets Remove delete the managed runtime directories as
	// well as model files. Runtimes are shared by every model under the same
	// LibDir, so it is off by default.
	RemoveRuntimes bool
	// Progress receives serialized progress events. May be nil.
	Progress func(Event)
	// HTTPClient downloads runtime archives and wheels. Nil gets the default
	// 30 minute timeout.
	HTTPClient *http.Client
	// MLX holds optional inputs for the MLX runtime.
	MLX MLXOptions
}

// FileResult reports one installed model file.
type FileResult struct {
	Role      string
	Path      string // local absolute path
	Repo      string
	Revision  string
	RepoPath  string
	SHA256    string
	Size      int64
	Bytes     int64 // bytes downloaded by this Ensure call
	State     string
	FromCache bool
}

// RuntimeResult reports one planned native runtime.
type RuntimeResult struct {
	Runtime Runtime
	Version string
	Target  string
	Dir     string // absolute runtime directory; empty when skipped
	State   string
	Reason  string // why the runtime was skipped
}

// Result is the resolved, ready-to-use outcome of Ensure.
type Result struct {
	Model     catalog.Model
	Dir       string
	Path      string
	Projector string
	Files     []FileResult
	Runtimes  []RuntimeResult
}

// DefaultDir returns the default install root: $TINGLY_INFER_DIR, or
// ~/.tingly-infer when unset.
func DefaultDir() (string, error) {
	dir := strings.TrimSpace(os.Getenv("TINGLY_INFER_DIR"))
	if dir == "" {
		home, err := os.UserHomeDir()
		if err != nil {
			return "", fmt.Errorf("cannot locate the home directory (%v); pass Options.Dir", err)
		}
		dir = filepath.Join(home, ".tingly-infer")
	}
	abs, err := filepath.Abs(dir)
	if err != nil {
		return "", fmt.Errorf("install dir %s: %w", dir, err)
	}
	return abs, nil
}

// resolveDir resolves Options.Dir (or the default root) to an absolute path
// without touching the filesystem.
func resolveDir(opts Options) (string, error) {
	dir := strings.TrimSpace(opts.Dir)
	if dir == "" {
		return DefaultDir()
	}
	return filepath.Abs(dir)
}

// resolveLibDir resolves Options.LibDir without consulting the home directory
// when LibDir is explicit, so callers that only install runtimes need no Dir.
func resolveLibDir(opts Options) (string, error) {
	if lib := strings.TrimSpace(opts.LibDir); lib != "" {
		return filepath.Abs(lib)
	}
	dir, err := resolveDir(opts)
	if err != nil {
		return "", err
	}
	return filepath.Join(dir, "lib"), nil
}

// resolvePaths resolves Options.Dir and Options.LibDir to absolute paths
// without touching the filesystem.
func resolvePaths(opts Options) (dir, libDir string, err error) {
	dir, err = resolveDir(opts)
	if err != nil {
		return "", "", err
	}
	libDir, err = resolveLibDir(opts)
	return dir, libDir, err
}

// emitter serializes progress callbacks.
type emitter struct {
	mu sync.Mutex
	fn func(Event)
}

func (e *emitter) emit(ev Event) {
	if e.fn == nil {
		return
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	e.fn(ev)
}

// Ensure makes plan's model files and runtimes available under opts and returns
// the resolved paths. It is idempotent: verified files and runtimes are reused
// without network access, partial downloads resume, and pinned digests are
// verified before anything is published. An existing file with the wrong bytes
// is never overwritten; it is reported as ErrDigestMismatch.
func Ensure(ctx context.Context, plan *ModelPlan, opts Options) (*Result, error) {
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
	em := &emitter{fn: opts.Progress}
	modelDir := filepath.Join(dir, "models", plan.Model.Name)
	if !within(dir, modelDir) {
		return nil, fmt.Errorf("setup: model directory %s escapes %s", modelDir, dir)
	}
	res := &Result{Model: plan.Model, Dir: modelDir}

	for _, rp := range plan.Runtimes {
		if rp.RelDir != "" && !within(libDir, filepath.Join(libDir, rp.RelDir)) {
			return nil, fmt.Errorf("setup: runtime directory %s escapes %s", rp.RelDir, libDir)
		}
		rr, err := ensureRuntime(ctx, rp, libDir, opts, em, false)
		if err != nil {
			return nil, err
		}
		res.Runtimes = append(res.Runtimes, rr)
	}

	files := make([]FileResult, 0, len(plan.Files))
	var missing []modelfetch.Request
	var missingIdx []int
	sizeByFile := make(map[string]int64, len(plan.Files))
	for _, fp := range plan.Files {
		dest := filepath.Join(dir, fp.RelPath)
		if !within(dir, dest) {
			return nil, fmt.Errorf("setup: model file %s escapes %s", fp.RelPath, dir)
		}
		fr := FileResult{
			Role: fp.Role, Path: dest, Repo: fp.Repo, Revision: fp.Revision,
			RepoPath: fp.Path, SHA256: fp.SHA256, Size: fp.Size,
		}
		if _, err := os.Stat(dest); err == nil {
			if verr := catalog.VerifyFile(dest, fp.Size, fp.SHA256); verr != nil {
				return nil, fmt.Errorf("%w: %s does not match the pinned bytes (%v); move it aside and re-run setup", ErrDigestMismatch, dest, verr)
			}
			fr.State = StatePresent
			em.emit(Event{Stage: StageModel, Action: ActionPresent, Name: plan.Model.Name, Path: fp.Path, Dest: dest, Done: fp.Size, Total: fp.Size, FromCache: true})
		} else if os.IsNotExist(err) {
			fr.State = StateMissing
			missing = append(missing, modelfetch.Request{
				Repo: fp.Repo, Revision: fp.Revision, File: fp.Path, Dest: dest,
				SHA256: fp.SHA256, MaxBytes: fp.Size, Offline: opts.Offline, Endpoint: opts.Endpoint,
			})
			missingIdx = append(missingIdx, len(files))
			sizeByFile[fp.Path] = fp.Size
		} else {
			return nil, fmt.Errorf("setup: stat %s: %w", dest, err)
		}
		files = append(files, fr)
	}
	if len(missing) > 0 {
		destByFile := make(map[string]string, len(missing))
		for _, req := range missing {
			destByFile[req.File] = req.Dest
			em.emit(Event{Stage: StageModel, Action: ActionStart, Name: plan.Model.Name, Path: req.File, Dest: req.Dest, Total: req.MaxBytes})
		}
		results, err := modelfetch.FetchManyWith(ctx, missing, modelfetch.BatchOptions{
			CacheDir:    opts.CacheDir,
			Concurrency: opts.Concurrency,
			OnBytes: func(p modelfetch.OnBytes) {
				total := p.Total
				if total == 0 {
					total = sizeByFile[p.File]
				}
				em.emit(Event{Stage: StageModel, Action: ActionProgress, Name: plan.Model.Name, Path: p.File, Dest: destByFile[p.File], Done: p.Have, Total: total})
			},
		})
		if err != nil {
			return nil, classify(err)
		}
		for i, r := range results {
			idx := missingIdx[i]
			files[idx].State = StateFetched
			files[idx].Bytes = r.Bytes
			files[idx].FromCache = r.Source == hfcache.FromCache
			em.emit(Event{
				Stage: StageModel, Action: ActionFetched, Name: plan.Model.Name,
				Path: files[idx].RepoPath, Dest: files[idx].Path,
				Done: files[idx].Size, Total: files[idx].Size, FromCache: files[idx].FromCache,
			})
		}
	}
	res.Files = files
	for _, f := range files {
		if f.Role == catalog.RoleWeights || f.Role == catalog.RoleDiffusion {
			res.Path = f.Path
			break
		}
	}
	for _, f := range files {
		if f.Role == catalog.RoleProjector {
			res.Projector = f.Path
			break
		}
	}
	return res, nil
}

// EnsureRuntime installs or verifies one runtime plan under opts.LibDir. An
// unsupported target is an error; Ensure skips it with a warning instead, so
// the model files are still fetched for another host.
func EnsureRuntime(ctx context.Context, rt RuntimePlan, opts Options) (RuntimeResult, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return RuntimeResult{}, err
	}
	libDir, err := resolveLibDir(opts)
	if err != nil {
		return RuntimeResult{}, err
	}
	if rt.RelDir != "" && !within(libDir, filepath.Join(libDir, rt.RelDir)) {
		return RuntimeResult{}, fmt.Errorf("setup: runtime directory %s escapes %s", rt.RelDir, libDir)
	}
	em := &emitter{fn: opts.Progress}
	return ensureRuntime(ctx, rt, libDir, opts, em, true)
}

func ensureRuntime(ctx context.Context, rp RuntimePlan, libDir string, opts Options, em *emitter, strict bool) (RuntimeResult, error) {
	rr := RuntimeResult{Runtime: rp.Runtime, Version: rp.Version, Target: rp.Target}
	plannedDir := ""
	if rp.RelDir != "" {
		plannedDir = filepath.Join(libDir, rp.RelDir)
	}
	if opts.SkipRuntimes {
		rr.State = StateSkipped
		rr.Reason = "runtime installation skipped"
		em.emit(Event{Stage: StageRuntime, Action: ActionSkip, Name: string(rp.Runtime), Dest: plannedDir, Message: rr.Reason})
		return rr, nil
	}
	if !rp.Supported {
		rr.State = StateSkipped
		rr.Reason = rp.Reason
		em.emit(Event{Stage: StageRuntime, Action: ActionSkip, Name: string(rp.Runtime), Dest: plannedDir, Message: rp.Reason})
		if strict {
			return rr, fmt.Errorf("setup: %s", rp.Reason)
		}
		return rr, nil
	}
	if err := ctx.Err(); err != nil {
		return rr, err
	}
	var progress func(installpack.Event)
	if em.fn != nil {
		progress = func(e installpack.Event) {
			ev := Event{Stage: StageRuntime, Name: string(rp.Runtime), Path: e.Name, Done: e.Done, Total: e.Total}
			switch e.Status {
			case "start":
				ev.Action, ev.Dest = ActionStart, e.Path
			case "progress":
				ev.Action, ev.Dest = ActionProgress, e.Path
			case "cached":
				ev.Action, ev.Dest, ev.FromCache = ActionCached, e.Path, true
			case "downloaded":
				ev.Action, ev.Dest = ActionDownloaded, e.Path
			case "extract":
				ev.Action = ActionExtract
			case "install":
				ev.Action, ev.Path, ev.Dest = ActionInstall, "", e.Path
			case "present":
				ev.Action, ev.Path, ev.Dest = ActionPresent, "", e.Path
			case "installed":
				ev.Action, ev.Path, ev.Dest = ActionInstalled, "", e.Path
			default:
				ev.Action = Action(e.Status)
			}
			em.emit(ev)
		}
	}
	switch rp.Runtime {
	case RuntimeLlama:
		r, err := llamapack.Install(ctx, rp.Target, llamapack.InstallOptions{
			LibDir: libDir, NoRepair: opts.NoRepair, Offline: opts.Offline,
			Client: opts.HTTPClient, Progress: progress,
		})
		if err != nil {
			return rr, fmt.Errorf("setup: install llama.cpp %s: %w", rp.Target, classify(err))
		}
		rr.Dir, rr.State = r.Dir, r.State
	case RuntimeWhisper:
		r, err := whisperpack.Install(ctx, rp.Target, whisperpack.InstallOptions{
			LibDir: libDir, NoRepair: opts.NoRepair, Offline: opts.Offline,
			Client: opts.HTTPClient, Progress: progress,
		})
		if err != nil {
			return rr, fmt.Errorf("setup: install whisper.cpp %s: %w", rp.Target, classify(err))
		}
		rr.Dir, rr.State = r.Dir, r.State
	case RuntimeSDCPP:
		r, err := sdcpppack.Install(ctx, rp.Target, sdcpppack.InstallOptions{
			LibDir: libDir, NoRepair: opts.NoRepair, Offline: opts.Offline,
			Client: opts.HTTPClient, Progress: progress,
		})
		if err != nil {
			return rr, fmt.Errorf("setup: install stable-diffusion.cpp %s: %w", rp.Target, classify(err))
		}
		rr.Dir, rr.State = r.Dir, r.State
	case RuntimeMLX:
		r, err := mlxpack.Install(ctx, rp.Target, mlxpack.InstallOptions{
			LibDir: libDir, Offline: opts.Offline, Client: opts.HTTPClient,
			Progress: progress, MlxC: opts.MLX.MlxC, Venv: opts.MLX.Venv,
		})
		if err != nil {
			return rr, fmt.Errorf("setup: install MLX %s: %w", rp.Target, classify(err))
		}
		rr.Dir, rr.State = r.Dir, r.State
	default:
		return rr, fmt.Errorf("setup: unknown runtime %q", rp.Runtime)
	}
	if rr.State == "" {
		rr.State = StateInstalled
	}
	return rr, nil
}

// classify adds package sentinels to lower-level failures so callers can use
// errors.Is with setup.ErrOffline, ErrDigestMismatch or ErrSizeMismatch.
func classify(err error) error {
	if err == nil {
		return nil
	}
	switch {
	case errors.Is(err, hfcache.ErrOffline) || errors.Is(err, installpack.ErrOffline):
		return fmt.Errorf("%w: %w", ErrOffline, err)
	case errors.Is(err, hfcache.ErrDigestMismatch) || errors.Is(err, modelfetch.ErrDigestMismatch) || errors.Is(err, installpack.ErrDigestMismatch):
		return fmt.Errorf("%w: %w", ErrDigestMismatch, err)
	case errors.Is(err, hfcache.ErrSizeMismatch) || errors.Is(err, modelfetch.ErrTooLarge) || errors.Is(err, installpack.ErrSizeMismatch):
		return fmt.Errorf("%w: %w", ErrSizeMismatch, err)
	}
	return err
}

// Runtime returns the result for kind.
func (r *Result) Runtime(kind Runtime) (RuntimeResult, bool) {
	if r == nil {
		return RuntimeResult{}, false
	}
	for _, rt := range r.Runtimes {
		if rt.Runtime == kind {
			return rt, true
		}
	}
	return RuntimeResult{}, false
}

// RuntimeDir returns the installed directory of kind, or empty when it was
// not installed.
func (r *Result) RuntimeDir(kind Runtime) string {
	rt, ok := r.Runtime(kind)
	if !ok || rt.Dir == "" {
		return ""
	}
	if rt.State != StatePresent && rt.State != StateInstalled {
		return ""
	}
	return rt.Dir
}
