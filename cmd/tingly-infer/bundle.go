package main

// Offline provisioning: `bundle export` captures a deployment and
// `bundle import` installs it on a host without network access. The archive
// format and verification live in internal/bundle; this file maps an
// InferenceService file onto that plan and prints the operator-facing report.

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/hfcache"
	"github.com/tingly-dev/tingly-infer/internal/bundle"
	"github.com/tingly-dev/tingly-infer/internal/llamapack"
	"github.com/tingly-dev/tingly-infer/internal/mlxpack"
	"github.com/tingly-dev/tingly-infer/internal/sdcpppack"
	"github.com/tingly-dev/tingly-infer/internal/whisperpack"
	yaml "go.yaml.in/yaml/v3"
)

const bundleUsage = `usage:
  tingly-infer bundle export --config FILE [--out ARCHIVE] [--model ID[,ID...]]
      [--root DIR] [-lib DIR] [--mlx-lib DIR] [--target TRIPLE]
      [--exclude-libs] [--exclude-models] [--dry-run]
  tingly-infer bundle import ARCHIVE [--dest DIR] [--force] [--dry-run]`

func runBundle(args []string, out io.Writer) error {
	if len(args) == 0 {
		fmt.Fprintln(out, bundleUsage)
		return errors.New("bundle requires export or import")
	}
	switch args[0] {
	case "export":
		return runBundleExport(args[1:], out)
	case "import":
		return runBundleImport(args[1:], out)
	case "-h", "--help", "help":
		fmt.Fprintln(out, bundleUsage)
		return nil
	}
	fmt.Fprintln(out, bundleUsage)
	return fmt.Errorf("unknown bundle command %q", args[0])
}

// stringList accepts a repeatable flag and splits each value on commas.
type stringList []string

func (s *stringList) String() string { return strings.Join(*s, ",") }

func (s *stringList) Set(v string) error {
	for _, part := range strings.Split(v, ",") {
		part = strings.TrimSpace(part)
		if part != "" {
			*s = append(*s, part)
		}
	}
	return nil
}

func runBundleExport(args []string, out io.Writer) error {
	var opts infer.CPUOptions
	fs, svc := newOperatorFlags("bundle export", out, &opts)
	configPath := fs.String("config", "", "InferenceService YAML or JSON file")
	outPath := fs.String("out", "tingly-infer-bundle.tar.gz", "archive to write")
	root := fs.String("root", "", "bundle root (default: the config directory)")
	target := fs.String("target", "", "runtime triple for the bundled library (default: library directory name or host)")
	mlxLib := fs.String("mlx-lib", "", "MLX runtime directory to include (macOS arm64)")
	excludeLibs := fs.Bool("exclude-libs", false, "omit llama.cpp, stable-diffusion.cpp and MLX runtimes")
	excludeModels := fs.Bool("exclude-models", false, "omit model weights, projectors, adapters and image components")
	dryRun := fs.Bool("dry-run", false, "print the contents and total size without writing the archive")
	var models stringList
	fs.Var(&models, "model", "export only these model IDs (repeatable or comma-separated)")
	fs.Usage = func() {
		fmt.Fprintln(out, bundleUsage)
		fs.PrintDefaults()
	}
	if err := parseOperatorFlags(fs, args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if *configPath == "" {
		fs.Usage()
		return errors.New("bundle export requires --config FILE")
	}

	dep, err := loadDeployment(*configPath, fs, svc, &opts)
	if err != nil {
		fmt.Fprintf(out, "bundle export: %s\n", err)
		return exitStatus(1)
	}
	rootDir := absPath(filepath.Dir(*configPath))
	if *root != "" {
		rootDir = absPath(*root)
	}
	configAbs := absPath(*configPath)
	if !within(rootDir, configAbs) {
		fmt.Fprintf(out, "bundle export: config %s is outside --root %s\n", configAbs, rootDir)
		return exitStatus(1)
	}
	if info, err := os.Stat(rootDir); err != nil || !info.IsDir() {
		fmt.Fprintf(out, "bundle export: --root %s is not a directory\n", rootDir)
		return exitStatus(1)
	}

	selected, err := selection(dep, models)
	if err != nil {
		fmt.Fprintf(out, "bundle export: %s\n", err)
		return exitStatus(1)
	}

	// Model files. Their paths are resolved exactly like serving; the config
	// parser resolves relative paths against the config directory.
	plan := bundle.Plan{}
	var modelFiles []bundle.File
	configMap := make(map[string]string)
	seenDest := make(map[string]bool)
	items := buildPlan(dep, "")
	for _, item := range items {
		if item.dest == "" {
			continue
		}
		label := item.model
		if !selected[label] {
			continue
		}
		src := absPath(item.dest)
		if !within(rootDir, src) {
			fmt.Fprintf(out, "bundle export: model %s %s is outside --root %s\n", label, item.dest, rootDir)
			fmt.Fprintf(out, "  move it under the bundle root or choose a wider --root (for example the repository root)\n")
			return exitStatus(1)
		}
		rel, err := filepath.Rel(rootDir, src)
		if err != nil {
			return err
		}
		configMap[src] = relFrom(filepath.Dir(configAbs), src)
		if *excludeModels {
			continue
		}
		// Models may share a projector, adapter or weights file; the config
		// still references one file, so install it once.
		dest := filepath.ToSlash(rel)
		if seenDest[dest] {
			continue
		}
		seenDest[dest] = true
		info, err := os.Stat(src)
		if err != nil {
			fmt.Fprintf(out, "bundle export: model %s %s: %v\n", label, item.dest, err)
			return exitStatus(1)
		}
		if !info.Mode().IsRegular() {
			fmt.Fprintf(out, "bundle export: model %s %s is not a regular file\n", label, item.dest)
			return exitStatus(1)
		}
		modelFiles = append(modelFiles, bundle.File{
			Local: src, Dest: dest,
			Role: item.role, Component: "model:" + label,
		})
	}
	plan.Files = append(plan.Files, modelFiles...)

	// llama.cpp runtime. The source may live outside the bundle root: the
	// installed destination is always the managed lib/<version>/<target>.
	// Export hashes the files itself, so it deliberately does not run the
	// managed receipt check here; import seals a fresh receipt.
	hostTarget := runtime.GOOS + "-" + runtime.GOARCH + "-" + deviceProfile
	platform := hostTarget
	llamaTarget := hostTarget
	if *target != "" {
		if err := validTriple(*target); err != nil {
			fmt.Fprintf(out, "bundle export: --target: %v\n", err)
			return exitStatus(1)
		}
		llamaTarget = *target
		platform = llamaTarget
	}
	libSource := ""
	if svc.lib != "none" {
		switch svc.lib {
		case "", "auto":
			dir := llamapack.Dir(llamaTarget)
			// Serving resolves auto against its working directory, which is the
			// bundle root. Export must find the tree's own lib/ before a lib/
			// in the operator's current directory.
			for _, candidate := range []string{filepath.Join(rootDir, filepath.FromSlash(dir)), filepath.ToSlash(dir)} {
				if _, err := os.Lstat(candidate); err == nil {
					libSource = candidate
					platform = llamaTarget
					break
				} else if !os.IsNotExist(err) {
					fmt.Fprintf(out, "bundle export: %s: %v\n", candidate, err)
					return exitStatus(1)
				}
			}
		default:
			libSource = absPath(svc.lib)
			if *target == "" {
				if t := tripleName(filepath.Base(libSource)); t != "" {
					llamaTarget = t
				}
			}
			platform = llamaTarget
			if !*excludeLibs {
				info, err := os.Stat(libSource)
				if err != nil || !info.IsDir() {
					fmt.Fprintf(out, "bundle export: library %s is not a directory\n", svc.lib)
					return exitStatus(1)
				}
			}
		}
	}
	if libSource == "" && !*excludeLibs && svc.lib != "none" {
		fmt.Fprintf(out, "warning: no llama.cpp runtime found (use -lib DIR, or --exclude-libs to silence)\n")
	}
	if libSource != "" {
		dest := filepath.ToSlash(llamapack.Dir(llamaTarget))
		installed := relFrom(filepath.Dir(configAbs), filepath.Join(rootDir, filepath.FromSlash(dest)))
		// The config is normalized even with --exclude-libs, so a libs bundle
		// and a models bundle carry byte-identical configs. Map both the
		// runtime that was bundled and the path the config actually declares,
		// which differ when -lib overrides runtime.library.
		configMap[absPath(libSource)] = installed
		if dep.file.Spec.Runtime.Library != nil {
			declared := strings.TrimSpace(*dep.file.Spec.Runtime.Library)
			if declared != "" && declared != "auto" && declared != "none" {
				if !filepath.IsAbs(declared) {
					declared = filepath.Join(filepath.Dir(configAbs), declared)
				}
				configMap[filepath.Clean(declared)] = installed
			}
		}
		if !*excludeLibs {
			files, err := flatRuntime(libSource, "llama")
			if err != nil {
				fmt.Fprintf(out, "bundle export: %s\n", err)
				return exitStatus(1)
			}
			component := "llama:" + llamapack.Version + ":" + llamaTarget
			for _, name := range files {
				plan.Files = append(plan.Files, bundle.File{
					Local: filepath.Join(libSource, name), Dest: dest + "/" + name,
					Role: "runtime", Component: component,
				})
			}
			plan.Packs = append(plan.Packs, bundle.Pack{
				Kind: "llama", Version: llamapack.Version, Target: llamaTarget, Dir: dest,
			})
		}
	}

	// stable-diffusion.cpp runtimes referenced by image models.
	seen := map[string]bool{}
	for i := range dep.configs {
		cfg := &dep.configs[i]
		if cfg.Image == nil || cfg.Image.Library == "" {
			continue
		}
		if !selected[modelLabel(cfg.ID, i)] {
			continue
		}
		lib := absPath(cfg.Image.Library)
		if seen[lib] {
			continue
		}
		seen[lib] = true
		if !within(rootDir, lib) {
			fmt.Fprintf(out, "bundle export: image library %s is outside --root %s\n", cfg.Image.Library, rootDir)
			return exitStatus(1)
		}
		t := tripleName(filepath.Base(lib))
		if t == "" {
			fmt.Fprintf(out, "bundle export: image library %s has no runtime triple in its name\n", cfg.Image.Library)
			return exitStatus(1)
		}
		rel, err := filepath.Rel(rootDir, lib)
		if err != nil {
			return err
		}
		dest := filepath.ToSlash(rel)
		configMap[lib] = relFrom(filepath.Dir(configAbs), lib)
		if *excludeLibs {
			continue
		}
		files, links, err := sdcppRuntime(lib)
		if err != nil {
			fmt.Fprintf(out, "bundle export: %s\n", err)
			return exitStatus(1)
		}
		component := "sdcpp:" + sdcpppack.Version + ":" + t
		for _, name := range files {
			plan.Files = append(plan.Files, bundle.File{
				Local: filepath.Join(lib, name), Dest: dest + "/" + name,
				Role: "runtime", Component: component,
			})
		}
		for name, target := range links {
			plan.Links = append(plan.Links, bundle.Link{
				Dest: dest + "/" + name, Target: target,
				Role: "runtime", Component: component,
			})
		}
		plan.Packs = append(plan.Packs, bundle.Pack{
			Kind: "sdcpp", Version: sdcpppack.Version, Target: t, Dir: dest,
		})
	}

	// whisper.cpp runtimes referenced by speech models.
	seenWhisper := map[string]bool{}
	for i := range dep.configs {
		cfg := &dep.configs[i]
		if cfg.Speech == nil || cfg.Speech.Library == "" {
			continue
		}
		if !selected[modelLabel(cfg.ID, i)] {
			continue
		}
		lib := absPath(cfg.Speech.Library)
		if seenWhisper[lib] {
			continue
		}
		seenWhisper[lib] = true
		if !within(rootDir, lib) {
			fmt.Fprintf(out, "bundle export: whisper library %s is outside --root %s\n", cfg.Speech.Library, rootDir)
			return exitStatus(1)
		}
		t := tripleName(filepath.Base(lib))
		if t == "" {
			fmt.Fprintf(out, "bundle export: whisper library %s has no runtime triple in its name\n", cfg.Speech.Library)
			return exitStatus(1)
		}
		rel, err := filepath.Rel(rootDir, lib)
		if err != nil {
			return err
		}
		dest := filepath.ToSlash(rel)
		configMap[lib] = relFrom(filepath.Dir(configAbs), lib)
		if *excludeLibs {
			continue
		}
		files, links, err := whisperRuntime(lib)
		if err != nil {
			fmt.Fprintf(out, "bundle export: %s\n", err)
			return exitStatus(1)
		}
		component := "whisper:" + whisperpack.Version + ":" + t
		for _, name := range files {
			plan.Files = append(plan.Files, bundle.File{
				Local: filepath.Join(lib, name), Dest: dest + "/" + name,
				Role: "runtime", Component: component,
			})
		}
		for name, target := range links {
			plan.Links = append(plan.Links, bundle.Link{
				Dest: dest + "/" + name, Target: target,
				Role: "runtime", Component: component,
			})
		}
		plan.Packs = append(plan.Packs, bundle.Pack{
			Kind: "whisper", Version: whisperpack.Version, Target: t, Dir: dest,
		})
	}

	// MLX is not referenced by InferenceService; include it explicitly.
	if *mlxLib != "" && !*excludeLibs {
		lib := absPath(*mlxLib)
		t := targetName(filepath.Base(lib))
		if t == "" {
			fmt.Fprintf(out, "bundle export: --mlx-lib %s has no runtime target in its name\n", *mlxLib)
			return exitStatus(1)
		}
		meta, err := mlxpack.ReadMeta(lib)
		if err != nil {
			fmt.Fprintf(out, "bundle export: --mlx-lib: %v\n", err)
			return exitStatus(1)
		}
		if meta.MLX != mlxpack.Version {
			fmt.Fprintf(out, "bundle export: --mlx-lib %s: installed runtime is MLX %s but this build pins %s; remove it and run task mlx:fetch\n", *mlxLib, meta.MLX, mlxpack.Version)
			return exitStatus(1)
		}
		if meta.MlxCCommit != mlxpack.MlxCCommit {
			fmt.Fprintf(out, "bundle export: --mlx-lib %s: installed libmlxc is from %s but this build pins %s; remove it and run task mlx:fetch\n", *mlxLib, meta.MlxCCommit, mlxpack.MlxCCommit)
			return exitStatus(1)
		}
		files, err := flatRuntime(lib, "mlx")
		if err != nil {
			fmt.Fprintf(out, "bundle export: %s\n", err)
			return exitStatus(1)
		}
		dest := filepath.ToSlash(mlxpack.Dir(t))
		component := "mlx:" + mlxpack.Version + ":" + t
		for _, name := range files {
			plan.Files = append(plan.Files, bundle.File{
				Local: filepath.Join(lib, name), Dest: dest + "/" + name,
				Role: "runtime", Component: component,
			})
		}
		plan.Packs = append(plan.Packs, bundle.Pack{
			Kind: "mlx", Version: mlxpack.Version, Target: t, Dir: dest,
			MLX: &bundle.MLXMeta{
				MLX: meta.MLX, MlxCCommit: meta.MlxCCommit,
				MlxCSource: meta.MlxCSource, MlxCSHA256: meta.MlxCSHA256,
			},
		})
	}

	// The config is always included. When selection or absolute paths change
	// it, export writes a normalized copy; otherwise the original bytes are
	// preserved.
	data, err := os.ReadFile(configAbs)
	if err != nil {
		fmt.Fprintf(out, "bundle export: %s\n", err)
		return exitStatus(1)
	}
	prepared, changed, err := prepareConfig(data, filepath.Dir(configAbs), selected, configMap)
	if err != nil {
		fmt.Fprintf(out, "bundle export: config: %v\n", err)
		return exitStatus(1)
	}
	rel, err := filepath.Rel(rootDir, configAbs)
	if err != nil {
		return err
	}
	configFile := bundle.File{
		Dest: filepath.ToSlash(rel), Role: "config", Component: "config",
		Local: configAbs,
	}
	if changed {
		configFile.Data = prepared
		configFile.Local = ""
	}
	plan.Config = configFile

	plan.Platform = platform
	if *dryRun {
		m, err := bundle.List(plan)
		if err != nil {
			fmt.Fprintf(out, "bundle export: %s\n", err)
			return exitStatus(1)
		}
		fmt.Fprintf(out, "InferenceService %q (%s), dry run: no archive written\n", dep.file.Metadata.Name, absPath(dep.path))
		printManifest(out, m, true)
		return nil
	}

	dir := filepath.Dir(absPath(*outPath))
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, ".bundle-*")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	defer func() {
		if tmpName != "" {
			os.Remove(tmpName)
		}
	}()
	h := sha256.New()
	m, err := bundle.Export(io.MultiWriter(tmp, h), plan)
	if err != nil {
		tmp.Close()
		fmt.Fprintf(out, "bundle export: %s\n", err)
		return exitStatus(1)
	}
	// CreateTemp uses 0600; a bundle is normally handed to another operator
	// or copied to removable media.
	if err := tmp.Chmod(0o644); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	outAbs := absPath(*outPath)
	if err := os.Rename(tmpName, outAbs); err != nil {
		return err
	}
	tmpName = ""
	archive, err := os.Stat(outAbs)
	if err != nil {
		return err
	}
	fmt.Fprintf(out, "InferenceService %q (%s)\n", dep.file.Metadata.Name, absPath(dep.path))
	printManifest(out, m, false)
	fmt.Fprintf(out, "wrote %s (%s, sha256 %s)\n", outAbs, hfcache.HumanBytes(archive.Size()), hex.EncodeToString(h.Sum(nil)))
	fmt.Fprintf(out, "next: copy %s to the offline host and run: tingly-infer bundle import %s --dest DIR\n",
		filepath.Base(outAbs), filepath.Base(outAbs))
	return nil
}

func runBundleImport(args []string, out io.Writer) error {
	fs := flag.NewFlagSet("bundle import", flag.ContinueOnError)
	fs.SetOutput(out)
	dest := fs.String("dest", ".", "directory to install into (the bundle root)")
	force := fs.Bool("force", false, "replace existing files whose content differs")
	dryRun := fs.Bool("dry-run", false, "verify the archive and print the plan without writing")
	fs.Usage = func() {
		fmt.Fprintln(out, bundleUsage)
		fs.PrintDefaults()
	}
	archive, err := parseImportArgs(fs, args)
	if err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		fs.Usage()
		return err
	}
	report, err := bundle.Import(archive, bundle.Options{Dest: *dest, Force: *force, DryRun: *dryRun})
	if err != nil {
		fmt.Fprintf(out, "bundle import: %s\n", err)
		fmt.Fprintln(out, "import: FAILED")
		return exitStatus(1)
	}
	if *dryRun {
		fmt.Fprintf(out, "bundle %s, dry run: verified, nothing written\n", filepath.Base(archive))
	} else {
		fmt.Fprintf(out, "bundle %s\n", filepath.Base(archive))
	}
	printManifest(out, &report.Manifest, false)
	for _, a := range report.Actions {
		state := a.Action
		if *dryRun {
			switch a.Action {
			case bundle.Installed:
				state = "would install"
			case bundle.Skipped:
				state = "would skip"
			case bundle.Replaced:
				state = "would replace"
			}
		}
		size := ""
		if a.Entry.Type == bundle.TypeFile && a.Entry.Size > 0 && a.Action != bundle.Skipped {
			size = ", " + hfcache.HumanBytes(a.Entry.Size)
		}
		fmt.Fprintf(out, "  %-42s -> %s (%s%s)\n", a.Entry.Component+" "+a.Entry.Role, a.Entry.Dest, state, size)
	}
	if *dryRun {
		fmt.Fprintf(out, "import: %d to install, %d already present, %d to replace, %s\n",
			report.Installed, report.Skipped, report.Replaced, hfcache.HumanBytes(report.TotalBytes))
		fmt.Fprintf(out, "next (after import): %s\n", report.Next)
		return nil
	}
	fmt.Fprintf(out, "import: %d installed, %d skipped, %d replaced, %s\n",
		report.Installed, report.Skipped, report.Replaced, hfcache.HumanBytes(report.TotalBytes))
	fmt.Fprintf(out, "next: %s\n", report.Next)
	return nil
}

// parseImportArgs accepts flags before or after the archive. Go's flag
// package stops at the first positional argument, and an archive-first
// invocation reads better in a runbook.
func parseImportArgs(fs *flag.FlagSet, args []string) (string, error) {
	var flags, pos []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		switch {
		case a == "--":
			pos = append(pos, args[i+1:]...)
			i = len(args)
		case a != "-" && strings.HasPrefix(a, "-"):
			flags = append(flags, a)
			name := strings.TrimLeft(a, "-")
			if strings.Contains(name, "=") {
				continue
			}
			if name == "dest" {
				if i+1 >= len(args) {
					return "", fmt.Errorf("%s needs a value", a)
				}
				i++
				flags = append(flags, args[i])
			}
		default:
			pos = append(pos, a)
		}
	}
	if err := fs.Parse(flags); err != nil {
		return "", err
	}
	if len(pos) != 1 {
		return "", errors.New("bundle import requires exactly one archive")
	}
	return pos[0], nil
}

func printManifest(out io.Writer, m *bundle.Manifest, entries bool) {
	platform := m.Platform
	if platform == "" {
		platform = "none"
	}
	fmt.Fprintf(out, "  tool %s %s, schema %d, platform %s\n", m.Tool, m.ToolVersion, m.Schema, platform)
	for _, c := range m.Components {
		fmt.Fprintf(out, "  component %-30s %3d file(s) %s\n", c.Name, c.Files, hfcache.HumanBytes(c.Bytes))
	}
	if entries {
		for _, e := range m.Entries {
			kind := e.Type
			if e.Type == bundle.TypeLink {
				kind += " -> " + e.Link
			}
			fmt.Fprintf(out, "    %-10s %-56s %10s\n", kind, e.Dest, hfcache.HumanBytes(e.Size))
		}
	}
	fmt.Fprintf(out, "  total %d entr(ies), %s\n", len(m.Entries), hfcache.HumanBytes(m.TotalBytes))
}

// selection validates --model names and returns the set to export. An empty
// list selects every model.
func selection(dep *deployment, ids []string) (map[string]bool, error) {
	labels := make(map[string]bool, len(dep.configs))
	for i := range dep.configs {
		labels[modelLabel(dep.configs[i].ID, i)] = true
	}
	if len(ids) == 0 {
		return labels, nil
	}
	chosen := make(map[string]bool, len(ids))
	for _, id := range ids {
		if !labels[id] {
			return nil, fmt.Errorf("unknown model %q (declared: %s)", id, strings.Join(declaredIDs(dep), ", "))
		}
		chosen[id] = true
	}
	return chosen, nil
}

// prepareConfig filters spec.models and rewrites bundled absolute paths to
// paths relative to the config, so the installed tree is relocatable. It
// returns the original bytes when nothing changes.
func prepareConfig(data []byte, cfgDir string, selected map[string]bool, paths map[string]string) ([]byte, bool, error) {
	var doc yaml.Node
	if err := yaml.Unmarshal(data, &doc); err != nil {
		return nil, false, err
	}
	if len(doc.Content) == 0 || doc.Content[0].Kind != yaml.MappingNode {
		return nil, false, errors.New("expected a YAML mapping")
	}
	root := doc.Content[0]
	spec := mapGet(root, "spec")
	if spec == nil || spec.Kind != yaml.MappingNode {
		return nil, false, errors.New("config has no spec")
	}
	models := mapGet(spec, "models")
	if models == nil || models.Kind != yaml.SequenceNode {
		return nil, false, errors.New("config has no spec.models sequence")
	}
	changed := false
	if len(selected) != len(models.Content) {
		kept := make([]*yaml.Node, 0, len(models.Content))
		for i, item := range models.Content {
			label := ""
			if id := mapGet(item, "id"); id != nil {
				label = id.Value
			}
			if label == "" {
				label = fmt.Sprintf("models[%d]", i)
			}
			if selected[label] {
				kept = append(kept, item)
			} else {
				changed = true
			}
		}
		models.Content = kept
	}

	rewrite := func(node *yaml.Node) {
		if node == nil || node.Kind != yaml.ScalarNode {
			return
		}
		v := node.Value
		if v == "" || v == "auto" || v == "none" {
			return
		}
		abs := v
		if !filepath.IsAbs(abs) {
			abs = filepath.Join(cfgDir, abs)
		}
		rel, ok := paths[filepath.Clean(abs)]
		if !ok {
			return
		}
		rel = filepath.ToSlash(rel)
		if node.Value != rel {
			node.Value = rel
			changed = true
		}
	}
	if rt := mapGet(spec, "runtime"); rt != nil {
		rewrite(mapGet(rt, "library"))
	}
	for _, item := range models.Content {
		rewrite(mapGet(item, "path"))
		rewrite(mapGet(item, "mmproj"))
		if adapters := mapGet(item, "adapters"); adapters != nil && adapters.Kind == yaml.SequenceNode {
			for _, a := range adapters.Content {
				rewrite(mapGet(a, "path"))
			}
		}
		if image := mapGet(item, "image"); image != nil {
			for _, key := range []string{"diffusion", "textEncoder", "vision", "vae", "library"} {
				rewrite(mapGet(image, key))
			}
		}
		if speech := mapGet(item, "speech"); speech != nil {
			for _, key := range []string{"path", "library"} {
				rewrite(mapGet(speech, key))
			}
		}
	}
	if !changed {
		return data, false, nil
	}
	var b bytes.Buffer
	enc := yaml.NewEncoder(&b)
	enc.SetIndent(2)
	if err := enc.Encode(root); err != nil {
		return nil, false, err
	}
	if err := enc.Close(); err != nil {
		return nil, false, err
	}
	return b.Bytes(), true, nil
}

func mapGet(node *yaml.Node, key string) *yaml.Node {
	if node == nil || node.Kind != yaml.MappingNode {
		return nil
	}
	for i := 0; i+1 < len(node.Content); i += 2 {
		if node.Content[i].Value == key {
			return node.Content[i+1]
		}
	}
	return nil
}

// flatRuntime lists a managed flat runtime directory. Receipts are recreated
// on import, so they are not payload.
func flatRuntime(dir, kind string) ([]string, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, fmt.Errorf("%s runtime %s: %w", kind, dir, err)
	}
	var files []string
	for _, e := range entries {
		name := e.Name()
		if name == ".sha256.json" || name == "install.json" {
			continue
		}
		if e.Type()&os.ModeSymlink != 0 {
			return nil, fmt.Errorf("%s runtime %s: %s is a symlink; managed runtimes are flat regular files", kind, dir, name)
		}
		if !e.Type().IsRegular() {
			return nil, fmt.Errorf("%s runtime %s: %s is not a regular file", kind, dir, name)
		}
		files = append(files, name)
	}
	if len(files) == 0 {
		return nil, fmt.Errorf("%s runtime %s is empty", kind, dir)
	}
	sort.Strings(files)
	return files, nil
}

// sdcppRuntime lists a stable-diffusion.cpp pack. Its release archives use
// symlink chains such as libggml.so -> libggml.so.1 -> libggml.so.1.0.0, so
// symlinks become manifest links (import creates hard links) rather than tar
// symlink entries, which the installer refuses.
func sdcppRuntime(dir string) ([]string, map[string]string, error) {
	return symlinkRuntime(dir, "stable-diffusion.cpp", sdcpppack.LibraryName(filepath.Base(dir)))
}

func whisperRuntime(dir string) ([]string, map[string]string, error) {
	return symlinkRuntime(dir, "whisper", whisperpack.LibraryName(filepath.Base(dir)))
}

// symlinkRuntime lists a managed pack whose archives use symlink chains such
// as libggml.so -> libggml.so.1 -> libggml.so.1.0.0. Symlinks become manifest
// links (import creates hard links) rather than tar symlink entries, which the
// installer refuses.
func symlinkRuntime(dir, kind, library string) (files []string, links map[string]string, err error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, nil, fmt.Errorf("%s runtime %s: %w", kind, dir, err)
	}
	regular := map[string]bool{}
	raw := map[string]string{}
	for _, e := range entries {
		name := e.Name()
		if name == ".sha256.json" || name == "install.json" {
			continue
		}
		switch {
		case e.Type().IsRegular():
			regular[name] = true
			files = append(files, name)
		case e.Type()&os.ModeSymlink != 0:
			target, err := os.Readlink(filepath.Join(dir, name))
			if err != nil {
				return nil, nil, err
			}
			if target == "" || target == "." || target == ".." || strings.ContainsAny(target, "/\\:\x00") {
				return nil, nil, fmt.Errorf("%s runtime %s: unsafe symlink %s -> %s", kind, dir, name, target)
			}
			raw[name] = target
		default:
			return nil, nil, fmt.Errorf("%s runtime %s: unexpected entry %s", kind, dir, name)
		}
	}
	if !regular[library] {
		if _, ok := raw[library]; !ok {
			return nil, nil, fmt.Errorf("%s runtime %s: missing %s", kind, dir, library)
		}
	}
	links = make(map[string]string, len(raw))
	for name, target := range raw {
		cur := target
		for hops := 0; ; hops++ {
			if hops > len(raw) {
				return nil, nil, fmt.Errorf("%s runtime %s: symlink cycle at %s", kind, dir, name)
			}
			if next, ok := raw[cur]; ok {
				cur = next
				continue
			}
			break
		}
		if !regular[cur] {
			return nil, nil, fmt.Errorf("%s runtime %s: symlink %s -> %s does not end at a regular file", kind, dir, name, target)
		}
		links[name] = cur
	}
	sort.Strings(files)
	return files, links, nil
}

// tripleName returns a llama-style target when s looks like one.
func tripleName(s string) string {
	parts := strings.Split(s, "-")
	if len(parts) != 3 {
		return ""
	}
	for _, p := range parts {
		if p == "" {
			return ""
		}
	}
	return s
}

// targetName accepts a runtime target such as darwin-arm64 or
// linux-amd64-cpu without requiring the llama.cpp triple shape.
func targetName(s string) string {
	if s == "" || !strings.Contains(s, "-") || validTarget(s) != nil {
		return ""
	}
	return s
}

func validTarget(s string) error {
	if s == "" {
		return fmt.Errorf("empty target")
	}
	return validTripleLabel(s)
}

func validTripleLabel(s string) error {
	if s == "." || s == ".." {
		return fmt.Errorf("%q is not a target", s)
	}
	for _, r := range s {
		if !(r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' || r == '.' || r == '_' || r == '-') {
			return fmt.Errorf("%q is not a target", s)
		}
	}
	return nil
}

func validTriple(s string) error {
	if tripleName(s) == "" || strings.ContainsAny(s, "/\\:\x00") {
		return fmt.Errorf("%q is not an os-arch-profile triple", s)
	}
	return nil
}

func relFrom(base, target string) string {
	rel, err := filepath.Rel(base, target)
	if err != nil {
		return filepath.ToSlash(target)
	}
	return filepath.ToSlash(rel)
}

func within(root, p string) bool {
	rel, err := filepath.Rel(root, p)
	if err != nil {
		return false
	}
	return rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)) && !filepath.IsAbs(rel)
}
