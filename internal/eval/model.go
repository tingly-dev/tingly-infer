package eval

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/tingly-dev/tingly-infer/catalog"
	"github.com/tingly-dev/tingly-infer/hfcache"
)

// ModelRef is a resolved local checkpoint for one eval run.
type ModelRef struct {
	// Name is the display and baseline-file name: the catalog name when the
	// model was selected by catalog name, otherwise the file base name.
	Name string
	// Catalog is the catalog model name, empty for a direct path.
	Catalog string
	// Path is the local GGUF (or diffusion) file.
	Path string
	// ProjectorPath is the local multimodal projector, when the model or a
	// suite hint declares one.
	ProjectorPath string
	// AdapterName, AdapterPath and AdapterSHA256 describe the LoRA adapter a
	// suite hint points at through adapter_env. The digest pins the exact
	// bytes the runtime will load.
	AdapterName   string
	AdapterPath   string
	AdapterSHA256 string
	// Source says how Path was found: path, env, installed or hf-cache.
	Source string
	// Image is true for a catalog model of the image hardware class, and for
	// direct-path or env models detected as diffusion checkpoints by header.
	Image bool
}

// ModelNotFoundError reports that no local model matched the requested name or
// path. The CLI maps it to exit status 3 and script/check maps it to a skip.
type ModelNotFoundError struct {
	Model  string
	Detail string
}

func (e *ModelNotFoundError) Error() string {
	if e.Detail != "" {
		return fmt.Sprintf("model %q unavailable: %s", e.Model, e.Detail)
	}
	return fmt.Sprintf("model %q unavailable", e.Model)
}

// ModelOverrideError marks a model-resolution failure caused by an explicit
// local override (an adapter_env, projector_env or env:VAR model reference)
// rather than an absent catalog model or an unknown model name. The wrapped
// error stays a *ModelNotFoundError where applicable, so IsModelNotFound
// still matches it. Callers that tolerate local resolution failures (for
// example an HTTP run against a worker serving a remote model ID) must not
// swallow these: the operator asked for a specific local artifact.
type ModelOverrideError struct {
	Err error
}

func (e *ModelOverrideError) Error() string { return e.Err.Error() }
func (e *ModelOverrideError) Unwrap() error { return e.Err }

// IsModelOverride reports whether err came from an explicit local override.
func IsModelOverride(err error) bool {
	var oe *ModelOverrideError
	return errors.As(err, &oe)
}

func overrideErr(err error) error {
	if err == nil {
		return nil
	}
	return &ModelOverrideError{Err: err}
}

var sanitizeModelRE = regexp.MustCompile(`[^A-Za-z0-9._-]+`)

// SanitizeName turns a model id into a safe baseline file component.
func SanitizeName(name string) string {
	out := sanitizeModelRE.ReplaceAllString(name, "_")
	out = strings.Trim(out, "._-")
	if out == "" {
		return "model"
	}
	return out
}

// ResolveModel finds the local weights for a catalog name, path or env var.
//
// Resolution order:
//  1. an existing file path;
//  2. env:<VAR> or a bare environment variable name;
//  3. a catalog name from catalog/models.yaml: the suite's env hint when set
//     and pointing at a file, then <TINGLY_INFER_DIR|~/.tingly-infer>/models/
//     <name>/<dest>, then the local Hugging Face hub cache (offline). A
//     catalog projector resolves the same way, with projector_env as override.
func ResolveModel(ctx context.Context, input string, hints []ModelHint) (ModelRef, error) {
	ref, err := resolveModelBase(ctx, input, hints)
	if err != nil {
		// Explicit adapter and projector overrides are operator input
		// independent of the base model: report a broken override even when
		// the base model itself is not locally resolvable, so a caller that
		// tolerates a local model miss (--http) does not silently drop it.
		if herr := checkOverrideHints(hints, input); herr != nil {
			return ModelRef{}, herr
		}
		return ModelRef{}, err
	}
	if err := attachModelHints(ctx, hints, &ref); err != nil {
		return ModelRef{}, err
	}
	return ref, nil
}

// checkOverrideHints validates explicit projector_env and adapter_env values
// without resolving the base model, returning the first unusable override.
func checkOverrideHints(hints []ModelHint, modelName string) error {
	ref := ModelRef{Name: modelName}
	for _, h := range hints {
		if ref.ProjectorPath == "" && h.ProjectorEnv != "" {
			if v := strings.TrimSpace(os.Getenv(h.ProjectorEnv)); v != "" {
				if info, err := os.Stat(v); err != nil || !info.Mode().IsRegular() {
					return overrideErr(&ModelNotFoundError{Model: modelName, Detail: fmt.Sprintf("projector %s=%q is not a readable file", h.ProjectorEnv, v)})
				}
				ref.ProjectorPath = v
			}
		}
		if ref.AdapterPath == "" && h.AdapterEnv != "" {
			if err := attachAdapter(h, &ref); err != nil {
				return err
			}
		}
	}
	return nil
}

// attachModelHints applies suite hints that are independent of catalog
// resolution: projector_env (with the catalog projector as fallback when the
// model came from a direct path) and adapter_env. This makes vision/audio and
// LoRA suites work with `--model <path>` or `--model env:VAR` as well as with
// catalog names.
func attachModelHints(ctx context.Context, hints []ModelHint, ref *ModelRef) error {
	for _, h := range hints {
		if h.Catalog != "" && ref.Catalog != "" && h.Catalog != ref.Catalog {
			continue
		}
		if ref.ProjectorPath == "" {
			if err := attachProjector(ctx, h, ref); err != nil {
				return err
			}
		}
		if ref.AdapterPath == "" && h.AdapterEnv != "" {
			if err := attachAdapter(h, ref); err != nil {
				return err
			}
		}
	}
	return nil
}

// catalogIdentity is swapped in tests to exercise the projector fallback
// without requiring a full pinned model file on disk.
var catalogIdentity = CatalogIdentity

// attachProjector resolves a projector for a model whose catalog branch did
// not already resolve one. An explicit projector_env always wins (and avoids
// hashing the model); when it is unset, a direct-path or env model that
// matches the hinted catalog model can use the catalog projector locations
// (installed copy or HF cache). Other models keep no projector.
func attachProjector(ctx context.Context, h ModelHint, ref *ModelRef) error {
	if h.ProjectorEnv != "" {
		v := strings.TrimSpace(os.Getenv(h.ProjectorEnv))
		if v != "" {
			if info, err := os.Stat(v); err != nil || !info.Mode().IsRegular() {
				return overrideErr(&ModelNotFoundError{Model: ref.Name, Detail: fmt.Sprintf("projector %s=%q is not a readable file", h.ProjectorEnv, v)})
			}
			ref.ProjectorPath = v
			return nil
		}
	}
	if h.Catalog == "" || ref.Catalog != "" {
		return nil
	}
	cat, err := catalog.Load()
	if err != nil {
		return nil
	}
	m, ok := cat.Get(h.Catalog)
	if !ok {
		return nil
	}
	proj, ok := m.Projector()
	if !ok {
		return nil
	}
	if catalogIdentity(ctx, ref.Path, nil) != h.Catalog {
		return nil
	}
	root, err := installRoot()
	if err != nil {
		return err
	}
	pp, _, err := resolveCatalogFile(ctx, root, m.Name, proj, h.ProjectorEnv, m.Name, "projector")
	if err != nil {
		return err
	}
	ref.ProjectorPath = pp
	return nil
}

// attachAdapter resolves a suite hint's adapter_env to a pinned adapter
// descriptor. An unset environment variable is left for Suite.SkipReason to
// report; a variable pointing at a missing file is an explicit error.
func attachAdapter(h ModelHint, ref *ModelRef) error {
	v := strings.TrimSpace(os.Getenv(h.AdapterEnv))
	if v == "" {
		return nil
	}
	info, err := os.Stat(v)
	if err != nil || !info.Mode().IsRegular() {
		return overrideErr(&ModelNotFoundError{Model: ref.Name, Detail: fmt.Sprintf("adapter %s=%q is not a readable file", h.AdapterEnv, v)})
	}
	sha, err := FileSHA256(v)
	if err != nil {
		return overrideErr(fmt.Errorf("hash adapter %s: %w", v, err))
	}
	name := h.Adapter
	if name == "" {
		name = "adapter"
	}
	ref.AdapterName = name
	ref.AdapterPath = v
	ref.AdapterSHA256 = sha
	return nil
}

func resolveModelBase(ctx context.Context, input string, hints []ModelHint) (ModelRef, error) {
	input = strings.TrimSpace(input)
	if input == "" {
		return ModelRef{}, &ModelNotFoundError{Model: input, Detail: "--model is required"}
	}
	if info, err := os.Stat(input); err == nil && info.Mode().IsRegular() {
		return ModelRef{Name: baseModelName(input), Path: input, Source: "path", Image: isImageModelPath(input)}, nil
	}
	if envName, ok := strings.CutPrefix(input, "env:"); ok {
		return resolveEnvModel(envName)
	}
	if envNameRE.MatchString(input) {
		if v := strings.TrimSpace(os.Getenv(input)); v != "" {
			if info, err := os.Stat(v); err == nil && info.Mode().IsRegular() {
				return ModelRef{Name: baseModelName(v), Path: v, Source: "env", Image: isImageModelPath(v)}, nil
			}
			return ModelRef{}, overrideErr(&ModelNotFoundError{Model: input, Detail: fmt.Sprintf("%s=%q is not a readable file", input, v)})
		}
	}
	cat, err := catalog.Load()
	if err != nil {
		return ModelRef{}, err
	}
	model, ok := cat.Get(input)
	if !ok {
		detail := fmt.Sprintf("not a file, catalog model or set environment variable (catalog models: %s)", strings.Join(cat.Names(), ", "))
		if looksLikeModelPath(input) {
			return ModelRef{}, overrideErr(&ModelNotFoundError{Model: input, Detail: fmt.Sprintf("file %q does not exist or is not a regular file", input)})
		}
		if bareEnvLike(input) {
			return ModelRef{}, overrideErr(&ModelNotFoundError{Model: input, Detail: fmt.Sprintf("%s is not set; %s", input, detail)})
		}
		return ModelRef{}, &ModelNotFoundError{Model: input, Detail: detail}
	}
	root, err := installRoot()
	if err != nil {
		return ModelRef{}, err
	}
	ref := ModelRef{Name: model.Name, Catalog: model.Name, Image: model.Hardware == catalog.HardwareImage}
	primary, ok := model.Primary()
	if !ok {
		return ModelRef{}, &ModelNotFoundError{Model: input, Detail: "catalog entry has no primary file"}
	}
	primaryEnv, projectorEnv := hintEnvs(model.Name, hints)
	path, source, err := resolveCatalogFile(ctx, root, model.Name, primary, primaryEnv, input, "weights")
	if err != nil {
		return ModelRef{}, err
	}
	ref.Path, ref.Source = path, source
	if proj, ok := model.Projector(); ok {
		pp, _, err := resolveCatalogFile(ctx, root, model.Name, proj, projectorEnv, input, "projector")
		if err != nil {
			return ModelRef{}, err
		}
		ref.ProjectorPath = pp
	} else if projectorEnv != "" {
		// A non-catalog or custom model may still name its projector by env.
		if v := strings.TrimSpace(os.Getenv(projectorEnv)); v != "" {
			if info, err := os.Stat(v); err != nil || !info.Mode().IsRegular() {
				return ModelRef{}, overrideErr(&ModelNotFoundError{Model: input, Detail: fmt.Sprintf("%s=%q is not a readable file", projectorEnv, v)})
			}
			ref.ProjectorPath = v
		}
	}
	return ref, nil
}

// hintEnvs returns the model and projector environment variables a suite hint
// names for the given catalog model.
func hintEnvs(catalogName string, hints []ModelHint) (primaryEnv, projectorEnv string) {
	for _, h := range hints {
		if h.Catalog != "" && h.Catalog != catalogName {
			continue
		}
		if primaryEnv == "" {
			primaryEnv = h.Env
		}
		if projectorEnv == "" {
			projectorEnv = h.ProjectorEnv
		}
	}
	return primaryEnv, projectorEnv
}

// resolveCatalogFile finds one pinned catalog file: env override, installed
// copy, then offline local Hugging Face cache.
func resolveCatalogFile(ctx context.Context, root, modelName string, file catalog.File, envName, modelInput, role string) (path, source string, err error) {
	if envName != "" {
		if v := strings.TrimSpace(os.Getenv(envName)); v != "" {
			if info, statErr := os.Stat(v); statErr == nil && info.Mode().IsRegular() {
				return v, "env", nil
			}
			return "", "", overrideErr(&ModelNotFoundError{Model: modelInput, Detail: fmt.Sprintf("%s=%q is not a readable file", envName, v)})
		}
		// An unset env var falls through to the catalog locations; a configured
		// override that points nowhere is an explicit error above.
	}
	installed := filepath.Join(root, "models", modelName, file.Dest)
	if info, statErr := os.Stat(installed); statErr == nil && info.Mode().IsRegular() {
		return installed, "installed", nil
	}
	resolver, rerr := hfcache.New(hfcache.Options{Offline: true})
	if rerr == nil {
		if res, derr := resolver.Download(ctx, file.Repo, file.Revision, []string{file.Path}); derr == nil {
			cached := filepath.Join(res.Dir, filepath.FromSlash(file.Path))
			if info, statErr := os.Stat(cached); statErr == nil && info.Mode().IsRegular() {
				return cached, "hf-cache", nil
			}
		}
	}
	hint := ""
	if envName != "" {
		hint = fmt.Sprintf("set %s to a local file, ", envName)
	}
	return "", "", &ModelNotFoundError{
		Model: modelInput,
		Detail: fmt.Sprintf("%s not installed under %s and not in the local Hugging Face cache; %sinstall with `tingly-infer setup --model %s --dir %s`, or pass the path explicitly",
			role, filepath.Join(root, "models"), hint, modelInput, root),
	}
}

// looksLikeModelPath reports whether input names a local model file by path
// shape (a model extension or an explicit/relative path) rather than a model
// ID. A missing path-like input is an explicit file reference, not a remote
// model the HTTP worker may serve.
func looksLikeModelPath(input string) bool {
	switch strings.ToLower(filepath.Ext(input)) {
	case ".gguf", ".bin", ".safetensors":
		return true
	}
	return filepath.IsAbs(input) || strings.HasPrefix(input, "./") || strings.HasPrefix(input, "../")
}

// bareEnvLike reports whether an unresolved input follows environment-variable
// naming (upper-case with an underscore) strongly enough to treat an unset
// value as an explicit env reference instead of a remote model ID.
func bareEnvLike(input string) bool {
	if !envNameRE.MatchString(input) || !strings.Contains(input, "_") {
		return false
	}
	for _, r := range input {
		if !(r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' || r == '_') {
			return false
		}
	}
	return true
}

func resolveEnvModel(envName string) (ModelRef, error) {
	if !envNameRE.MatchString(envName) {
		return ModelRef{}, overrideErr(&ModelNotFoundError{Model: "env:" + envName, Detail: "invalid environment variable name"})
	}
	v := strings.TrimSpace(os.Getenv(envName))
	if v == "" {
		return ModelRef{}, overrideErr(&ModelNotFoundError{Model: "env:" + envName, Detail: envName + " is not set"})
	}
	if info, err := os.Stat(v); err != nil || !info.Mode().IsRegular() {
		return ModelRef{}, overrideErr(&ModelNotFoundError{Model: "env:" + envName, Detail: fmt.Sprintf("%s=%q is not a readable file", envName, v)})
	}
	return ModelRef{Name: baseModelName(v), Path: v, Source: "env", Image: isImageModelPath(v)}, nil
}

// CatalogIdentity resolves the catalog model matching a --model argument: a
// catalog name matches directly, while a path or env value matches when its
// size and SHA-256 equal a catalog primary-file pin. Unknown inputs return "".
func CatalogIdentity(ctx context.Context, input string, hints []ModelHint) string {
	input = strings.TrimSpace(input)
	cat, err := catalog.Load()
	if err != nil {
		return ""
	}
	if _, ok := cat.Get(input); ok {
		return input
	}
	path := ""
	if info, err := os.Stat(input); err == nil && info.Mode().IsRegular() {
		path = input
	} else if envName, ok := strings.CutPrefix(input, "env:"); ok {
		path = strings.TrimSpace(os.Getenv(envName))
	} else if envNameRE.MatchString(input) {
		path = strings.TrimSpace(os.Getenv(input))
	} else if ref, err := resolveModelBase(ctx, input, hints); err == nil {
		path = ref.Path
	}
	if path == "" {
		return ""
	}
	info, err := os.Stat(path)
	if err != nil || !info.Mode().IsRegular() {
		return ""
	}
	// Only hash when the size matches a pinned primary file.
	var candidates []*catalog.Model
	for i := range cat.Models {
		m := &cat.Models[i]
		if f, ok := m.Primary(); ok && f.Size == info.Size() {
			candidates = append(candidates, m)
		}
	}
	if len(candidates) == 0 {
		return ""
	}
	sha, err := FileSHA256(path)
	if err != nil {
		return ""
	}
	for _, m := range candidates {
		if f, ok := m.Primary(); ok && strings.EqualFold(f.SHA256, sha) {
			return m.Name
		}
	}
	return ""
}

func installRoot() (string, error) {
	if dir := strings.TrimSpace(os.Getenv("TINGLY_INFER_DIR")); dir != "" {
		return dir, nil
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return "", fmt.Errorf("eval: cannot locate home directory: %w", err)
	}
	return filepath.Join(home, ".tingly-infer"), nil
}

func baseModelName(path string) string {
	base := filepath.Base(path)
	ext := filepath.Ext(base)
	if strings.EqualFold(ext, ".gguf") || strings.EqualFold(ext, ".bin") {
		base = strings.TrimSuffix(base, ext)
	}
	return base
}

// ModelDisplayName chooses the baseline/report model name for a model argument.
func ModelDisplayName(arg string, ref *ModelRef) string {
	if ref != nil && ref.Name != "" {
		return ref.Name
	}
	arg = strings.TrimSpace(arg)
	if arg == "" {
		return "model"
	}
	if rest, ok := strings.CutPrefix(arg, "env:"); ok {
		if v := os.Getenv(rest); v != "" {
			return baseModelName(v)
		}
		return rest
	}
	return SanitizeName(baseModelName(arg))
}

// FileSHA256 hashes a local file without loading it.
func FileSHA256(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// IsModelNotFound reports whether err is a model resolution failure.
func IsModelNotFound(err error) bool {
	var nf *ModelNotFoundError
	return errors.As(err, &nf)
}
