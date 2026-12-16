// Command release builds the downloadable tingly-infer archives.
//
// From the repository root:
//
//	task release
//	go run ./script/release -version v0.1.0 -out dist
//	go run ./script/release -print-docker-tag -version v0.1.0
//	go run ./script/release -check-release -version v0.1.0 -out dist
//
// It cross-builds linux/amd64, linux/arm64, darwin/arm64 and windows/amd64
// with CGO disabled, stamps version, commit and build date through the main
// package's -X variables, and writes, into -out:
//
//	tingly-infer_<version>_<os>_<arch>.tar.gz|.zip
//	SHA256SUMS
//	manifest.json
//
// Every archive is extracted again and its files re-hashed. When the archive
// matches the host platform, its binary must also answer --version with the
// stamped version.
//
// The release workflow also uses this command as the single source of truth
// for Docker image tags: -print-docker-tag prints the sanitised tag for the
// same version, so local runs and CI cannot disagree. -check-release closes the
// publish loop: it compares the GitHub release for that version against the
// asset list this command would build, so a publish that uploaded only part of
// dist, or a build that skipped a target, fails the job instead of shipping a
// release that looks complete.
package main

import (
	"archive/tar"
	"archive/zip"
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/licenses"
)

const (
	module      = "github.com/tingly-dev/tingly-infer"
	binaryName  = "tingly-infer"
	defaultDist = ".local/release"
	// defaultTargets is the shipped matrix. -check-release uses the same list,
	// so an archive that silently dropped out of a build fails verification.
	defaultTargets = "linux/amd64,linux/arm64,darwin/arm64,windows/amd64"
	// files shipped beside the binary. The project licenses may be skipped so a
	// trimmed source tree still builds a usable archive; both third-party files
	// are required because the binaries contain those components.
	licenseFiles = "LICENSE.txt,LICENSE-COMMERCIAL.txt,THIRD_PARTY_NOTICES.md," + licenses.FileName
)

// requiredFiles names the hint to print when a required licence file is
// missing. The archive must never ship a binary without them.
var requiredFiles = map[string]string{
	"THIRD_PARTY_NOTICES.md": "go run ./script/notices -write",
	licenses.FileName:        "go run ./script/licenses -write",
}

type target struct{ OS, Arch string }

func (t target) String() string { return t.OS + "/" + t.Arch }

// archiveName follows tingly-infer_<version>_<os>_<arch> with the platform's
// archive extension. The version keeps its v prefix, matching the release tag.
func (t target) archiveName(version string) string {
	ext := ".tar.gz"
	if t.OS == "windows" {
		ext = ".zip"
	}
	return fmt.Sprintf("%s_%s_%s_%s%s", binaryName, version, t.OS, t.Arch, ext)
}

func (t target) binaryName() string {
	if t.OS == "windows" {
		return binaryName + ".exe"
	}
	return binaryName
}

// profile is the link-time device profile. It matches `task build` defaults:
// macOS arm64 ships Metal; every other release target is the portable CPU
// build. A single archive cannot serve both profiles at runtime.
func (t target) profile() string {
	if t.OS == "darwin" && t.Arch == "arm64" {
		return "metal"
	}
	return "cpu"
}

// archiveFile carries an explicit mode so a build on Windows still produces
// executable unix archives instead of inheriting the host's file modes.
type archiveFile struct {
	Path string
	Mode int64
}

type fileEntry struct {
	Name   string `json:"name"`
	Size   int64  `json:"size"`
	SHA256 string `json:"sha256"`
}

type artifact struct {
	Name   string      `json:"name"`
	OS     string      `json:"os"`
	Arch   string      `json:"arch"`
	Size   int64       `json:"size"`
	SHA256 string      `json:"sha256"`
	Files  []fileEntry `json:"files"`
}

type manifest struct {
	Version     string     `json:"version"`
	Commit      string     `json:"commit"`
	Date        string     `json:"date"`
	GeneratedAt string     `json:"generatedAt"`
	Artifacts   []artifact `json:"artifacts"`
}

func main() {
	version := flag.String("version", "", "release version stamped into the binary (default: VERSION or git describe)")
	out := flag.String("out", defaultDist, "output directory for archives, SHA256SUMS and manifest.json")
	targets := flag.String("targets", defaultTargets, "comma-separated os/arch build matrix")
	verify := flag.Bool("verify", true, "extract each archive, re-hash its files and run --version for the host platform")
	printDockerTag := flag.Bool("print-docker-tag", false, "print the Docker image tag for the version and exit")
	checkRelease := flag.Bool("check-release", false, "check that the GitHub release for the version lists every expected asset (one archive per default target, SHA256SUMS and manifest.json) with the size of the built file")
	repo := flag.String("repo", "", "GitHub repository (owner/name) for -check-release; empty lets gh resolve it from the checkout or GH_REPO")
	flag.Parse()
	if *checkRelease {
		if err := checkPublished(*version, *out, *repo, *targets); err != nil {
			fmt.Fprintln(os.Stderr, "release:", err)
			os.Exit(1)
		}
		return
	}
	if *printDockerTag {
		if err := printTag(*version); err != nil {
			fmt.Fprintln(os.Stderr, "release:", err)
			os.Exit(1)
		}
		return
	}
	if err := run(*version, *out, *targets, *verify); err != nil {
		fmt.Fprintln(os.Stderr, "release:", err)
		os.Exit(1)
	}
}

// printTag writes nothing but the Docker tag to stdout so the release workflow
// can capture it with a command substitution.
func printTag(versionFlag string) error {
	version := versionFromFlagOrEnv(versionFlag)
	if version == "" {
		// Only the git describe fallback needs a repository, so an explicit
		// -version works from a built binary outside the checkout.
		root, err := repoRoot()
		if err != nil {
			return err
		}
		version = gitDescribe(root)
	}
	if err := validateVersion(version); err != nil {
		return err
	}
	tag, err := dockerTag(version)
	if err != nil {
		return err
	}
	fmt.Println(tag)
	return nil
}

// versionFromFlagOrEnv prefers -version over VERSION. Empty means the caller
// should fall back to git describe.
func versionFromFlagOrEnv(versionFlag string) string {
	version := strings.TrimSpace(versionFlag)
	if version == "" {
		version = strings.TrimSpace(os.Getenv("VERSION"))
	}
	return version
}

func resolveVersion(root, versionFlag string) string {
	if version := versionFromFlagOrEnv(versionFlag); version != "" {
		return version
	}
	return gitDescribe(root)
}

// releaseAsset is one file in a release: either what `gh release view` reports
// for an uploaded asset or what the build produced locally.
type releaseAsset struct {
	Name string `json:"name"`
	Size int64  `json:"size"`
}

// expectedAssets lists everything a complete release for version contains: one
// archive per target, SHA256SUMS and manifest.json. Sizes come from the built
// files in distDir, which actions/download-artifact just fetched from the
// archives job; a file missing there fails with the build, not silently. The
// target list is the one the build would use, so a run that built a different
// matrix verifies against that matrix too.
func expectedAssets(version, distDir, targetsFlag string) ([]releaseAsset, error) {
	ts, err := parseTargets(targetsFlag)
	if err != nil {
		return nil, err
	}
	if len(ts) == 0 {
		return nil, errors.New("no build targets")
	}
	out := make([]releaseAsset, 0, len(ts)+2)
	for _, t := range ts {
		out = append(out, releaseAsset{Name: t.archiveName(version)})
	}
	out = append(out, releaseAsset{Name: "SHA256SUMS"}, releaseAsset{Name: "manifest.json"})
	for i := range out {
		path := filepath.Join(distDir, out[i].Name)
		info, err := os.Stat(path)
		if err != nil {
			return nil, fmt.Errorf("expected asset %s is not in the build output: %w", out[i].Name, err)
		}
		out[i].Size = info.Size()
	}
	return out, nil
}

// compareAssets reports, for every expected asset, whether the release has it
// and whether the published size matches the built file. Size is the only
// property GitHub exposes cheaply per asset; a truncated upload therefore shows
// up here even when the name is present.
func compareAssets(expected, published []releaseAsset) []string {
	have := make(map[string]int64, len(published))
	for _, a := range published {
		have[a.Name] = a.Size
	}
	var problems []string
	for _, want := range expected {
		size, ok := have[want.Name]
		switch {
		case !ok:
			problems = append(problems, "missing: "+want.Name)
		case size != want.Size:
			problems = append(problems, fmt.Sprintf("size mismatch: %s: release has %d bytes, built file has %d", want.Name, size, want.Size))
		}
	}
	return problems
}

// checkPublished is the publish job's proof: it asks GitHub which assets the
// release for version actually has and compares that against what this command
// would have built. A cancelled or failed `gh release upload` leaves a release
// with only some of dist; without this check the workflow would stay green
// while install.sh downloads an incomplete release.
func checkPublished(versionFlag, distDir, repo, targetsFlag string) error {
	version := versionFromFlagOrEnv(versionFlag)
	if version == "" {
		return errors.New("-check-release needs -version or VERSION")
	}
	if err := validateVersion(version); err != nil {
		return err
	}
	expected, err := expectedAssets(version, distDir, targetsFlag)
	if err != nil {
		return err
	}
	args := []string{"release", "view", version, "--json", "assets"}
	if repo != "" {
		args = append(args, "--repo", repo)
	}
	cmd := exec.Command("gh", args...)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	data, err := cmd.Output()
	if err != nil {
		return fmt.Errorf("gh release view %s: %w: %s", version, err, strings.TrimSpace(stderr.String()))
	}
	var view struct {
		Assets []releaseAsset `json:"assets"`
	}
	if err := json.Unmarshal(data, &view); err != nil {
		return fmt.Errorf("gh release view %s: parse response: %w", version, err)
	}
	fmt.Printf("release %s lists %d asset(s):\n", version, len(view.Assets))
	for _, a := range view.Assets {
		fmt.Printf("  %12d  %s\n", a.Size, a.Name)
	}
	problems := compareAssets(expected, view.Assets)
	if len(problems) > 0 {
		return fmt.Errorf("release %s is incomplete:\n  %s\nre-run the publish workflow for this tag: uploads use --clobber, so a re-run replaces the partial assets", version, strings.Join(problems, "\n  "))
	}
	fmt.Printf("all %d expected assets are present with matching sizes\n", len(expected))
	return nil
}

func run(versionFlag, outDir, targetsFlag string, verify bool) error {
	root, err := repoRoot()
	if err != nil {
		return err
	}
	// Both go build and this process must agree on the output location, so
	// resolve a relative -out before any child process runs with Dir=root.
	outDir, err = filepath.Abs(outDir)
	if err != nil {
		return err
	}
	version := resolveVersion(root, versionFlag)
	if err := validateVersion(version); err != nil {
		return err
	}
	// Resolve the Docker tag before building anything: a version that cannot
	// be a valid tag must fail here instead of after archives are produced.
	tag, err := dockerTag(version)
	if err != nil {
		return err
	}
	ts, err := parseTargets(targetsFlag)
	if err != nil {
		return err
	}
	// Regenerate the licence links before the first build: every archive ships
	// this file, so a release must not carry a list that predates go.mod. The
	// full supported matrix is used even for a partial -targets build, so a
	// local one-target run does not rewrite the committed file with a narrower
	// module set. A linked module without an upstream licence link fails here.
	modules, err := licenses.Write(root, licenses.DefaultTargets)
	if err != nil {
		return fmt.Errorf("generate %s: %w", licenses.FileName, err)
	}
	commit := gitValue(root, "rev-parse", "--short=12", "HEAD")
	if commit == "" {
		commit = "unknown"
	}
	built := time.Now().UTC()
	if epoch := strings.TrimSpace(os.Getenv("SOURCE_DATE_EPOCH")); epoch != "" {
		n, err := strconv.ParseInt(epoch, 10, 64)
		if err != nil {
			return fmt.Errorf("SOURCE_DATE_EPOCH: %w", err)
		}
		built = time.Unix(n, 0).UTC()
	}
	stamp := built.Format(time.RFC3339)
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return err
	}
	fmt.Printf("release %s (commit %s)\n", version, commit)
	fmt.Printf("docker tag %s\n", tag)
	fmt.Printf("third-party licence links: %d modules (%s)\n", modules, licenses.FileName)

	m := manifest{Version: version, Commit: commit, Date: stamp, GeneratedAt: stamp}
	for _, t := range ts {
		a, err := buildArtifact(root, outDir, t, version, commit, stamp, verify)
		if err != nil {
			return fmt.Errorf("%s: %w", t, err)
		}
		m.Artifacts = append(m.Artifacts, a)
		fmt.Printf("  %-14s %8s  %s  %s\n", t, humanBytes(a.Size), a.SHA256[:12], a.Name)
	}
	if err := writeSums(outDir, m.Artifacts); err != nil {
		return err
	}
	data, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	if err := os.WriteFile(filepath.Join(outDir, "manifest.json"), data, 0o644); err != nil {
		return err
	}
	fmt.Printf("wrote %s and %s\n", filepath.Join(outDir, "SHA256SUMS"), filepath.Join(outDir, "manifest.json"))
	return nil
}

// buildArtifact builds one target, writes its archive and optionally verifies
// the bytes that a user will download.
func buildArtifact(root, outDir string, t target, version, commit, built string, verify bool) (artifact, error) {
	stage, err := os.MkdirTemp(outDir, ".stage-")
	if err != nil {
		return artifact{}, err
	}
	defer os.RemoveAll(stage)
	bin := filepath.Join(stage, t.binaryName())
	cmd := exec.Command("go", "build",
		"-trimpath", "-buildvcs=false",
		"-ldflags", fmt.Sprintf("-s -w -X main.version=%s -X main.commit=%s -X main.date=%s -X main.deviceProfile=%s", version, commit, built, t.profile()),
		"-o", bin, "./cmd/tingly-infer")
	cmd.Dir = root
	cmd.Env = append(os.Environ(), "CGO_ENABLED=0", "GOOS="+t.OS, "GOARCH="+t.Arch, "GOWORK=off")
	if out, err := cmd.CombinedOutput(); err != nil {
		return artifact{}, fmt.Errorf("go build: %w\n%s", err, out)
	}

	files := []archiveFile{{Path: bin, Mode: 0o755}}
	legal, err := legalArchiveFiles(root)
	if err != nil {
		return artifact{}, err
	}
	files = append(files, legal...)
	archivePath := filepath.Join(outDir, t.archiveName(version))
	if err := writeArchive(archivePath, files, built); err != nil {
		return artifact{}, err
	}
	a := artifact{Name: filepath.Base(archivePath), OS: t.OS, Arch: t.Arch}
	a.Size, a.SHA256, err = digestFile(archivePath)
	if err != nil {
		return artifact{}, err
	}
	for _, f := range files {
		size, sum, err := digestFile(f.Path)
		if err != nil {
			return artifact{}, err
		}
		a.Files = append(a.Files, fileEntry{Name: filepath.Base(f.Path), Size: size, SHA256: sum})
	}
	if verify {
		if err := verifyArchive(archivePath, t, a.Files, version); err != nil {
			return artifact{}, fmt.Errorf("verify %s: %w", a.Name, err)
		}
	}
	return a, nil
}

// legalArchiveFiles lists the licence and notice files that ship beside the
// binary at the archive root. The two third-party files are required: the
// binaries contain those components, so an archive without them must not be
// published. The project's own licence files are optional so a trimmed source
// tree still builds a usable archive.
func legalArchiveFiles(root string) ([]archiveFile, error) {
	var files []archiveFile
	for _, name := range strings.Split(licenseFiles, ",") {
		src := filepath.Join(root, name)
		if !fileExists(src) {
			if hint, ok := requiredFiles[name]; ok {
				return nil, fmt.Errorf("missing %s; run `%s`", name, hint)
			}
			continue
		}
		files = append(files, archiveFile{Path: src, Mode: 0o644})
	}
	return files, nil
}

// writeArchive packs files at the archive root with a caller-supplied build
// time. With SOURCE_DATE_EPOCH set, two builds of the same tree produce
// identical archive bytes.
func writeArchive(path string, files []archiveFile, built string) error {
	mod, err := time.Parse(time.RFC3339, built)
	if err != nil {
		return err
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	if strings.HasSuffix(path, ".zip") {
		zw := zip.NewWriter(f)
		for _, file := range files {
			info, err := os.Stat(file.Path)
			if err != nil {
				zw.Close()
				f.Close()
				return err
			}
			hdr, err := zip.FileInfoHeader(info)
			if err != nil {
				zw.Close()
				f.Close()
				return err
			}
			hdr.Name = filepath.Base(file.Path)
			hdr.Method = zip.Deflate
			hdr.Modified = mod
			hdr.SetMode(os.FileMode(file.Mode))
			w, err := zw.CreateHeader(hdr)
			if err != nil {
				zw.Close()
				f.Close()
				return err
			}
			if err := copyFile(w, file.Path); err != nil {
				zw.Close()
				f.Close()
				return err
			}
		}
		if err := zw.Close(); err != nil {
			f.Close()
			return err
		}
		return f.Close()
	}

	gw, err := gzip.NewWriterLevel(f, gzip.BestCompression)
	if err != nil {
		f.Close()
		return err
	}
	gw.Header.ModTime = mod
	tw := tar.NewWriter(gw)
	for _, file := range files {
		info, err := os.Stat(file.Path)
		if err != nil {
			tw.Close()
			gw.Close()
			f.Close()
			return err
		}
		hdr, err := tar.FileInfoHeader(info, "")
		if err != nil {
			tw.Close()
			gw.Close()
			f.Close()
			return err
		}
		// Use only the base name: the archive is flat, and local absolute paths
		// must never leak into a published tarball. Mode is explicit so a
		// Windows build host cannot drop the executable bit.
		hdr.Name = filepath.Base(file.Path)
		hdr.Mode = file.Mode
		hdr.ModTime = mod
		hdr.AccessTime = time.Time{}
		hdr.ChangeTime = time.Time{}
		hdr.Uname, hdr.Gname = "root", "root"
		hdr.Uid, hdr.Gid = 0, 0
		if err := tw.WriteHeader(hdr); err != nil {
			tw.Close()
			gw.Close()
			f.Close()
			return err
		}
		if err := copyFile(tw, file.Path); err != nil {
			tw.Close()
			gw.Close()
			f.Close()
			return err
		}
	}
	if err := tw.Close(); err != nil {
		gw.Close()
		f.Close()
		return err
	}
	if err := gw.Close(); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

// verifyArchive extracts the archive into a fresh directory, checks every file
// digest against the manifest, and runs --version when this host can execute
// the target binary.
func verifyArchive(path string, t target, want []fileEntry, version string) error {
	dir, err := os.MkdirTemp("", "tingly-infer-verify-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	if err := extractArchive(path, dir); err != nil {
		return err
	}
	for _, f := range want {
		size, sum, err := digestFile(filepath.Join(dir, f.Name))
		if err != nil {
			return err
		}
		if size != f.Size || sum != f.SHA256 {
			return fmt.Errorf("%s: extracted bytes do not match the manifest", f.Name)
		}
	}
	if t.OS != runtime.GOOS || t.Arch != runtime.GOARCH {
		return nil
	}
	bin := filepath.Join(dir, t.binaryName())
	out, err := exec.Command(bin, "--version").CombinedOutput()
	if err != nil {
		return fmt.Errorf("--version: %w\n%s", err, out)
	}
	if got := strings.TrimSpace(string(out)); !strings.Contains(got, version) {
		return fmt.Errorf("--version = %q, want %q", got, version)
	}
	return nil
}

func extractArchive(path, dir string) error {
	if strings.HasSuffix(path, ".zip") {
		zr, err := zip.OpenReader(path)
		if err != nil {
			return err
		}
		defer zr.Close()
		for _, f := range zr.File {
			if err := extractEntry(f.Name, f.FileInfo().Mode(), f.Open, dir); err != nil {
				return err
			}
		}
		return nil
	}
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	gr, err := gzip.NewReader(f)
	if err != nil {
		return err
	}
	defer gr.Close()
	tr := tar.NewReader(gr)
	for {
		hdr, err := tr.Next()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
		open := func() (io.ReadCloser, error) { return io.NopCloser(tr), nil }
		if err := extractEntry(hdr.Name, hdr.FileInfo().Mode(), open, dir); err != nil {
			return err
		}
	}
}

func extractEntry(name string, mode os.FileMode, open func() (io.ReadCloser, error), dir string) error {
	name = filepath.ToSlash(name)
	if !filepath.IsLocal(filepath.FromSlash(name)) {
		return fmt.Errorf("archive entry %q escapes the destination", name)
	}
	dst := filepath.Join(dir, filepath.FromSlash(name))
	if mode.IsDir() {
		return os.MkdirAll(dst, 0o755)
	}
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	r, err := open()
	if err != nil {
		return err
	}
	defer r.Close()
	perm := os.FileMode(0o644)
	if mode&0o111 != 0 {
		perm = 0o755
	}
	w, err := os.OpenFile(dst, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, perm)
	if err != nil {
		return err
	}
	if _, err := io.Copy(w, r); err != nil {
		w.Close()
		return err
	}
	return w.Close()
}

func writeSums(dir string, artifacts []artifact) error {
	sorted := append([]artifact(nil), artifacts...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].Name < sorted[j].Name })
	var b strings.Builder
	for _, a := range sorted {
		fmt.Fprintf(&b, "%s  %s\n", a.SHA256, a.Name)
	}
	return os.WriteFile(filepath.Join(dir, "SHA256SUMS"), []byte(b.String()), 0o644)
}

func digestFile(path string) (int64, string, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, "", err
	}
	defer f.Close()
	h := sha256.New()
	n, err := io.Copy(h, f)
	if err != nil {
		return 0, "", err
	}
	return n, hex.EncodeToString(h.Sum(nil)), nil
}

func copyFile(w io.Writer, path string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	_, err = io.Copy(w, f)
	return err
}

func parseTargets(value string) ([]target, error) {
	parsed, err := licenses.ParseTargets(strings.Split(value, ","))
	if err != nil {
		return nil, err
	}
	out := make([]target, len(parsed))
	for i, t := range parsed {
		out[i] = target{OS: t.OS, Arch: t.Arch}
	}
	return out, nil
}

func validateVersion(v string) error {
	if v == "" {
		return errors.New("empty version")
	}
	for _, r := range v {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9':
		case r == '.', r == '_', r == '+', r == '-':
		default:
			return fmt.Errorf("version %q contains an unsupported character %q", v, r)
		}
	}
	return nil
}

// dockerTag maps a release version to a Docker image tag. It is the single
// mapping shared by the release workflow and local runs, so an image tag
// cannot differ between the two.
//
// Docker tag grammar is [A-Za-z0-9_][A-Za-z0-9_.-]{0,127}. In particular '+'
// is not allowed, so SemVer build metadata such as v1.2.3+build.5 cannot be
// used verbatim. The mapping lowercases, turns '+' into '_' and drops any
// remaining character outside the grammar. It returns an error when the
// result still cannot be a tag, so the caller fails before publishing.
// Archives and the binary keep the original version; only the image tag is
// sanitised.
func dockerTag(version string) (string, error) {
	var b strings.Builder
	for _, r := range strings.ToLower(version) {
		switch {
		case r == '+':
			b.WriteByte('_')
		case r >= 'a' && r <= 'z', r >= '0' && r <= '9', r == '.', r == '_', r == '-':
			b.WriteRune(r)
		}
	}
	tag := b.String()
	switch {
	case tag == "":
		return "", fmt.Errorf("version %q has no characters usable in a Docker tag", version)
	case tag[0] == '.' || tag[0] == '-':
		return "", fmt.Errorf("version %q maps to Docker tag %q, which must start with a letter, digit or underscore", version, tag)
	case len(tag) > 128:
		return "", fmt.Errorf("version %q maps to a Docker tag longer than the 128-character limit", version)
	}
	return tag, nil
}

func repoRoot() (string, error) {
	dir, err := os.Getwd()
	if err != nil {
		return "", err
	}
	for {
		if fileExists(filepath.Join(dir, "go.mod")) && fileExists(filepath.Join(dir, "Taskfile.yml")) {
			return dir, nil
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return "", fmt.Errorf("run from inside the %s repository", module)
		}
		dir = parent
	}
}

func gitDescribe(root string) string {
	for _, args := range [][]string{{"describe", "--tags", "--always", "--dirty"}, {"rev-parse", "--short=12", "HEAD"}} {
		if v := gitValue(root, args...); v != "" {
			return v
		}
	}
	return "0.0.0-dev"
}

func gitValue(root string, args ...string) string {
	cmd := exec.Command("git", args...)
	cmd.Dir = root
	out, err := cmd.Output()
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(out))
}

func fileExists(path string) bool {
	info, err := os.Stat(path)
	return err == nil && info.Mode().IsRegular()
}

func humanBytes(n int64) string {
	const mib = 1 << 20
	if n >= mib {
		return fmt.Sprintf("%.1f MiB", float64(n)/mib)
	}
	return fmt.Sprintf("%d B", n)
}
