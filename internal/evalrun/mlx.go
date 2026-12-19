package evalrun

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/tingly-dev/tingly-infer/hfcache"
	"github.com/tingly-dev/tingly-infer/internal/mlxpack"
)

// resolveMLXHF resolves an HF repository through hfcache. A non-empty revision
// pins the snapshot; pull=false forbids network access and only reads the
// local hub cache.
func resolveMLXHF(ctx context.Context, spec, revision, endpoint string, pull, offline bool, progress func(hfcache.Progress)) (string, error) {
	r, err := hfcache.New(hfcache.Options{
		Endpoint: endpoint,
		Offline:  offline || !pull,
		Progress: progress,
	})
	if err != nil {
		return "", err
	}
	res, err := r.Resolve(ctx, spec, revision)
	if err != nil {
		return "", err
	}
	return res.Dir, nil
}

// pinnedMLXRevision reads the committed reference for an MLX repo, if any,
// and returns the exact revision it was captured from.
func pinnedMLXRevision(root, spec string) string {
	if root == "" {
		return ""
	}
	path := filepath.Join(root, "script", "mlxexport", "refs", strings.ReplaceAll(spec, "/", "--")+".json")
	data, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	var ref struct {
		Revision string `json:"revision"`
	}
	if json.Unmarshal(data, &ref) != nil {
		return ""
	}
	return strings.TrimSpace(ref.Revision)
}

func (p *planner) mlxLibrary() (string, error) {
	if p.mlxDone {
		return p.mlxPath, p.mlxErr
	}
	p.mlxDone = true
	p.mlxPath, p.mlxErr = p.resolveMLXLibrary()
	return p.mlxPath, p.mlxErr
}

func (p *planner) resolveMLXLibrary() (string, error) {
	explicit := strings.TrimSpace(p.opts.Library)
	if explicit == "none" {
		return "", errors.New("MLX runtime is disabled by LIB=none")
	}
	if explicit != "" && explicit != "auto" {
		path := explicit
		if !filepath.IsAbs(path) {
			path = absPath("", path)
		}
		if usableMLXLibrary(path) {
			return path, nil
		}
		return "", fmt.Errorf("MLX library %q is not usable (expected libmlxc.dylib/.so or a directory holding it); fix MLX_LIB or LIB", explicit)
	}
	if v := p.envGet("MLX_LIB"); v != "" && v != "auto" {
		if v == "none" {
			return "", errors.New("MLX runtime is disabled by MLX_LIB=none")
		}
		path := v
		if !filepath.IsAbs(path) {
			path = absPath("", path)
		}
		if usableMLXLibrary(path) {
			return path, nil
		}
		return "", fmt.Errorf("MLX_LIB=%q is not a usable MLX library (expected libmlxc.dylib/.so or a directory holding it)", v)
	}
	target := p.deps.Platform.GOOS + "-" + p.deps.Platform.GOARCH
	if target != "darwin-arm64" {
		return "", fmt.Errorf("no pinned MLX runtime for %s: MLX is provisioned for macOS arm64 only; set MLX_LIB to a local build or use ENGINE=cpu/llama", target)
	}
	dir := filepath.Join(p.root, mlxpack.Dir(target))
	if _, err := os.Stat(dir); err == nil {
		if verr := p.deps.VerifyMLX(dir); verr != nil {
			return "", fmt.Errorf("MLX runtime in %s failed verification: %v; remove the directory and run task mlx:fetch", dir, verr)
		}
		p.note("using installed MLX runtime %s", dir)
		return absPath(p.root, dir), nil
	}
	if p.opts.Pull && !p.opts.Offline {
		if p.opts.DryRun {
			p.note("dry-run: would install pinned MLX runtime %s into %s", target, dir)
			return absPath(p.root, dir), nil
		}
		p.note("installing pinned MLX runtime %s into %s", target, dir)
		installed, ierr := p.deps.InstallMLX(p.ctx, p.root)
		if ierr != nil {
			return "", fmt.Errorf("install MLX runtime: %w", ierr)
		}
		if installed == "" {
			installed = dir
		}
		if verr := p.deps.VerifyMLX(installed); verr != nil {
			return "", fmt.Errorf("verify MLX runtime %s: %w", installed, verr)
		}
		return absPath(p.root, installed), nil
	}
	return "", fmt.Errorf("MLX runtime is not installed in %s; run task mlx:fetch, set MLX_LIB, or allow auto-fetch (PULL=1, not offline)", dir)
}

func (p *planner) planMLX() (MLXPlan, error) {
	var mp MLXPlan
	spec := strings.TrimSpace(p.opts.MLXOptions.Model)
	if spec == "" {
		spec = strings.TrimSpace(p.opts.Model)
	}
	if spec == "" {
		spec = DefaultMLXModel
	}
	device := strings.ToLower(strings.TrimSpace(p.opts.MLXOptions.Device))
	if device == "" {
		device = strings.ToLower(p.envGet("MLX_DEVICE"))
	}
	if device == "" {
		device = "gpu"
	}
	if device == "metal" {
		device = "gpu"
	}
	if device != "cpu" && device != "gpu" {
		return mp, usagef("MLX device must be cpu or gpu, got %q", device)
	}

	// Resolve the runtime before the model: on a host without a pinned MLX
	// runtime we should fail before downloading any weights.
	lib, err := p.mlxLibrary()
	if err != nil {
		return mp, unavailable("%v", err)
	}

	root := p.root
	modelDir := ""
	modelRevision := ""
	localModel := false
	var notes []string
	if info, err := os.Stat(spec); err == nil && info.IsDir() {
		localModel = true
		modelDir = absPath("", spec)
		notes = append(notes, fmt.Sprintf("MLX model directory %s", modelDir))
	} else if filepath.IsAbs(spec) || strings.HasPrefix(spec, "./") || strings.HasPrefix(spec, "../") {
		return mp, unavailable("MLX model directory %q does not exist", spec)
	} else {
		revision := strings.TrimSpace(p.opts.MLXOptions.Revision)
		if revision == "" {
			revision = strings.TrimSpace(p.envGet("MLX_REVISION"))
		}
		if revision == "" {
			revision = strings.TrimSpace(p.envGet("REVISION"))
		}
		if revision == "" {
			revision = pinnedMLXRevision(root, spec)
		}
		offline := p.opts.Offline || p.hfOfflineEnv()
		pullAllowed := p.opts.Pull && !offline
		if revision == "" && pullAllowed {
			return mp, unavailable("refusing to download unpinned MLX repo %q: pass REVISION=<commit>, point MODEL at a local directory, or disable auto-fetch with PULL=0", spec)
		}
		endpoint := strings.TrimSpace(p.opts.MLXOptions.Endpoint)
		if endpoint == "" {
			endpoint = strings.TrimSpace(p.envGet("MLX_PERF_ENDPOINT"))
		}
		if endpoint == "" {
			endpoint = strings.TrimSpace(p.envGet("ENDPOINT"))
		}
		progress := func(pr hfcache.Progress) {
			note := ""
			if pr.SHA256 {
				note = " (sha256 ok)"
			}
			p.note("MLX model %s: %s %s%s", spec, pr.Path, hfcache.HumanBytes(pr.Bytes), note)
		}
		runResolve := func(pull, offline bool) (string, error) {
			return p.deps.ResolveMLXModel(p.ctx, spec, revision, endpoint, pull, offline, progress)
		}
		if p.opts.DryRun && pullAllowed {
			dir, err := runResolve(false, true)
			if err == nil {
				modelDir = absPath("", dir)
			} else if errors.Is(err, hfcache.ErrOffline) {
				notes = append(notes, fmt.Sprintf("dry-run: would fetch MLX model %s@%s", spec, shortRevisionForNote(revision)))
			} else {
				return mp, unavailable("resolve MLX model %s: %v", spec, err)
			}
		} else if pullAllowed {
			dir, err := runResolve(true, false)
			if err != nil {
				return mp, unavailable("fetch MLX model %s: %v; set HF_ENDPOINT to a mirror, PULL=0 for local cache only, or point MODEL at a local directory", spec, err)
			}
			modelDir = absPath("", dir)
		} else {
			dir, err := runResolve(false, true)
			if err != nil {
				return mp, unavailable("MLX model %s is not available locally (%v); allow auto-fetch (PULL=1, not offline), set HF_ENDPOINT, or point MODEL at a local directory", spec, err)
			}
			modelDir = absPath("", dir)
		}
		modelRevision = resolvedMLXRevision(revision, modelDir)
		if modelDir != "" {
			notes = append(notes, fmt.Sprintf("MLX model %s@%s -> %s", spec, shortRevisionForNote(modelRevision), modelDir))
		}
	}

	out := strings.TrimSpace(p.opts.MLXOptions.Out)
	if out == "" {
		out = strings.TrimSpace(p.envGet("MLX_OUT"))
	}
	if out == "" {
		out = strings.TrimSpace(p.envGet("PERF_OUT"))
	}
	if out != "" {
		out = absPath(root, out)
	}

	prompts := strings.TrimSpace(p.opts.MLXOptions.Prompts)
	if prompts == "" {
		prompts = p.envGet("MLX_PROMPTS")
	}
	steps := p.opts.MLXOptions.Steps
	if steps == 0 {
		if v := p.envGet("MLX_STEPS"); v != "" {
			if n, err := parsePositiveInt(v); err == nil {
				steps = n
			} else {
				return mp, usagef("MLX_STEPS=%q is not a positive integer", v)
			}
		}
	}

	env := map[string]string{
		"MLX_LIB":         lib,
		"MLX_PERF_DEVICE": device,
	}
	if out != "" {
		env["MLX_PERF_OUT"] = out
	}
	if modelDir != "" {
		env["MLX_PERF_MODEL_DIR"] = modelDir
	}
	unset := []string{}
	if localModel {
		// A local directory has no repo id; clear any inherited MLX_PERF_MODEL
		// so the benchmark reports the directory.
		unset = append(unset, "MLX_PERF_MODEL", "MLX_PERF_REVISION")
	} else {
		// Keep the repo id and pinned revision in the shared bench-mlx
		// metadata while the local snapshot directory avoids an unpinned
		// download inside TestPerformance.
		env["MLX_PERF_MODEL"] = spec
		if modelRevision != "" {
			env["MLX_PERF_REVISION"] = modelRevision
		} else {
			unset = append(unset, "MLX_PERF_REVISION")
		}
	}
	if p.opts.Offline || p.hfOfflineEnv() || !p.opts.Pull {
		env["MLX_PERF_OFFLINE"] = "1"
	}
	if endpoint := strings.TrimSpace(p.opts.MLXOptions.Endpoint); endpoint != "" {
		env["MLX_PERF_ENDPOINT"] = endpoint
	} else if v := p.envGet("MLX_PERF_ENDPOINT"); v != "" {
		env["MLX_PERF_ENDPOINT"] = v
	} else if v := p.envGet("ENDPOINT"); v != "" {
		env["MLX_PERF_ENDPOINT"] = v
	}
	if v := p.envGet("HF_HUB_CACHE"); v != "" {
		env["MLX_GO_MODELS"] = v
	}
	if prompts != "" {
		env["MLX_PERF_PROMPTS"] = prompts
	}
	if steps > 0 {
		env["MLX_PERF_STEPS"] = fmt.Sprintf("%d", steps)
	}

	mp = MLXPlan{
		Enabled:  true,
		Dir:      root,
		Command:  []string{"go", "test", "./internal/backend/mlxgo", "-run", "TestPerformance", "-v", "-count=1", "-timeout", "3h", "-args"},
		Env:      env,
		Unset:    unset,
		Out:      out,
		ModelDir: modelDir,
		Device:   device,
		Notes:    notes,
	}
	return mp, nil
}

// resolvedMLXRevision returns the exact revision recorded for the snapshot:
// an explicit/pinned revision when known, otherwise the HF snapshot commit
// encoded in the cache directory name.
func resolvedMLXRevision(requested, dir string) string {
	requested = strings.TrimSpace(requested)
	if requested != "" && requested != "main" {
		return requested
	}
	if dir != "" {
		base := filepath.Base(dir)
		if isHexCommit(base) {
			return base
		}
	}
	return requested
}

func isHexCommit(s string) bool {
	if len(s) != 40 {
		return false
	}
	for _, r := range s {
		if !(r >= '0' && r <= '9' || r >= 'a' && r <= 'f') {
			return false
		}
	}
	return true
}

func (p *planner) hfOfflineEnv() bool {
	switch strings.ToLower(strings.TrimSpace(p.envGet("HF_HUB_OFFLINE"))) {
	case "1", "true", "yes":
		return true
	}
	return false
}

func shortRevisionForNote(rev string) string {
	if rev == "" {
		return "main"
	}
	if len(rev) > 12 {
		return rev[:12]
	}
	return rev
}

func parsePositiveInt(s string) (int, error) {
	n := 0
	for _, r := range strings.TrimSpace(s) {
		if r < '0' || r > '9' {
			return 0, fmt.Errorf("not a number")
		}
		n = n*10 + int(r-'0')
	}
	if n <= 0 {
		return 0, fmt.Errorf("not positive")
	}
	return n, nil
}
