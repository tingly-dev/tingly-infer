// Install the pinned whisper.cpp runtime without executing target binaries.
package main

import (
	"crypto/sha256"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/installpack"
	"github.com/tingly-dev/tingly-infer/internal/whisperpack"
)

// releaseURL is the location the installer downloads a pinned asset from. It
// is a variable so tests can prove the archive cache needs no network.
var releaseURL = func(name string) string {
	return "https://github.com/ggml-org/whisper.cpp/releases/download/" + whisperpack.Version + "/" + name
}

// sourceCommit is the commit the b5907 tag points at.
const sourceCommit = "5eaee0cc9024eb9e9a99469199920c8b7f5cb9ec"

// darwinRecipe is printed when a macOS target is requested: upstream publishes
// no shared library for macOS, only an XCFramework of static libraries.
const darwinRecipe = `whisper.cpp publishes no macOS shared library for ` + whisperpack.Version + `.
Build the pinned source and point task whisper:transcribe at the result:

  git clone https://github.com/ggml-org/whisper.cpp
  cd whisper.cpp && git checkout ` + sourceCommit + `
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DWHISPER_BUILD_SHARED=ON \
        -DWHISPER_BUILD_EXAMPLES=OFF -DGGML_METAL=ON
  cmake --build build -j
  mkdir -p ../lib/whisper/` + whisperpack.Version + `/%[1]s
  cp build/src/libwhisper*.dylib build/ggml/src/libggml*.dylib ../lib/whisper/` + whisperpack.Version + `/%[1]s/
  for f in ../lib/whisper/` + whisperpack.Version + `/%[1]s/*.dylib; do
      install_name_tool -add_rpath @loader_path "$f"
  done

Then run: WHISPER_LIB=lib/whisper/` + whisperpack.Version + `/%[1]s task whisper:transcribe MODEL=... AUDIO=...`

func darwinMessage(target string) string { return fmt.Sprintf(darwinRecipe, target) }

func main() {
	check := flag.Bool("check", false, "verify the installed runtime without downloading")
	noRepair := flag.Bool("no-repair", false, "leave a damaged installed runtime in place instead of moving it aside and reinstalling")
	flag.Parse()
	if flag.NArg() != 1 {
		log.Fatal("use task whisper:fetch")
	}
	target := flag.Arg(0)
	if *check {
		if !whisperpack.SupportsTarget(target) || whisperpack.Verify(whisperpack.Dir(target), target) != nil {
			os.Exit(1)
		}
		return
	}
	repair, err := installpack.RepairEnabled(*noRepair, "WHISPER_NO_REPAIR")
	if err != nil {
		log.Fatal(err)
	}
	if err := install(target, repair); err != nil {
		log.Fatal(err)
	}
	fmt.Println("whisper.cpp ready:", whisperpack.Dir(target))
}

func install(target string, repair bool) error {
	assets, ok := packages[target]
	if !ok {
		if strings.HasPrefix(target, "darwin-") {
			return fmt.Errorf("no prebuilt runtime for %s\n\n%s", target, darwinMessage(target))
		}
		return fmt.Errorf("no pinned library for %q", target)
	}
	dir := whisperpack.Dir(target)
	replace := false
	if _, err := os.Lstat(dir); err == nil {
		verifyErr := whisperpack.Verify(dir, target)
		if verifyErr == nil {
			return nil
		}
		if !repair {
			return verifyErr
		}
		fmt.Printf("Verification failed (%v); reinstalling\n", verifyErr)
		replace = true
	} else if !os.IsNotExist(err) {
		return err
	}
	parent := filepath.Dir(dir)
	cache := filepath.Join(filepath.Dir(parent), ".archives")
	if err := os.MkdirAll(cache, 0755); err != nil {
		return err
	}
	if err := os.MkdirAll(parent, 0755); err != nil {
		return err
	}
	tmp, err := os.MkdirTemp(parent, ".install-")
	if err != nil {
		return err
	}
	removeTmp := true
	defer func() {
		if removeTmp {
			os.RemoveAll(tmp)
		}
	}()
	stage := filepath.Join(tmp, "runtime")
	if err := os.Mkdir(stage, 0755); err != nil {
		return err
	}
	for _, a := range assets {
		archive := filepath.Join(cache, a.name)
		if err := download(releaseURL(a.name), archive, a); err != nil {
			return err
		}
		if err := extract(archive, stage, target); err != nil {
			return fmt.Errorf("%s: %w", a.name, err)
		}
	}
	if err := ensureLicense(stage); err != nil {
		return err
	}
	if err := whisperpack.Seal(stage, target); err != nil {
		return err
	}
	// Only move the old directory once a verified replacement is staged, so a
	// failed download leaves the existing installation in place.
	var backup string
	if replace {
		var removed []string
		backup, removed, err = installpack.MoveAside(dir, time.Now())
		if backup != "" {
			fmt.Println("Moved invalid installation to:", backup)
		}
		for _, path := range removed {
			fmt.Println("Removed old invalid installation:", path)
		}
		if err != nil {
			if backup == "" {
				return err
			}
			// The damaged directory is preserved; a cleanup failure must not
			// block the reinstall.
			fmt.Fprintf(os.Stderr, "warning: %v\n", err)
		}
	}
	if err := os.Rename(stage, dir); err != nil {
		if backup == "" {
			return err
		}
		if rollbackErr := os.Rename(backup, dir); rollbackErr != nil {
			// Keep the verified stage: the next run should not start from zero.
			removeTmp = false
			return fmt.Errorf("move verified runtime into %s: %w; restore failed (%v), damaged copy at %s, verified copy at %s", dir, err, rollbackErr, backup, stage)
		}
		return fmt.Errorf("move verified runtime into %s: %w; old installation restored", dir, err)
	}
	return nil
}

func cached(path string, a asset) (bool, error) {
	info, err := os.Lstat(path)
	if os.IsNotExist(err) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	if !info.Mode().IsRegular() {
		return false, fmt.Errorf("expected regular archive: %s", path)
	}
	if info.Size() != a.size {
		return false, nil
	}
	f, err := os.Open(path)
	if err != nil {
		return false, err
	}
	defer f.Close()
	h := sha256.New()
	n, err := io.Copy(h, io.LimitReader(f, a.size+1))
	return n == a.size && fmt.Sprintf("%x", h.Sum(nil)) == a.sha256, err
}

func download(url, path string, a asset) error {
	if hit, err := cached(path, a); err != nil {
		return err
	} else if hit {
		fmt.Println("Using verified archive:", path)
		return nil
	}
	fmt.Printf("Downloading %s (%d MiB)\n", a.name, a.size>>20)
	client := http.Client{Timeout: 30 * time.Minute}
	resp, err := client.Get(url)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("%s: %s", a.name, resp.Status)
	}
	f, err := os.CreateTemp(filepath.Dir(path), ".download-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	h := sha256.New()
	n, err := io.Copy(io.MultiWriter(f, h), io.LimitReader(resp.Body, a.size+1))
	closeErr := f.Close()
	if err != nil {
		return err
	}
	if n != a.size || fmt.Sprintf("%x", h.Sum(nil)) != a.sha256 {
		return fmt.Errorf("%s: size or SHA-256 mismatch", a.name)
	}
	if closeErr != nil {
		return closeErr
	}
	return os.Rename(f.Name(), path)
}
