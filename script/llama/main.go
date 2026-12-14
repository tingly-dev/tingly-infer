// Install the pinned llama.cpp release without executing target binaries.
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
	"time"

	"github.com/tingly-dev/tingly-infer/internal/llamapack"
)

func main() {
	check := flag.Bool("check", false, "verify the installed runtime without downloading")
	flag.Parse()
	if flag.NArg() != 1 {
		log.Fatal("use task llama:fetch")
	}
	target := flag.Arg(0)
	if *check {
		if _, ok := packages[target]; !ok || llamapack.Verify(llamapack.Dir(target), target) != nil {
			os.Exit(1)
		}
		return
	}
	if err := install(target); err != nil {
		log.Fatal(err)
	}
	fmt.Println("llama.cpp ready:", llamapack.Dir(target))
}

func install(target string) error {
	assets, ok := packages[target]
	if !ok {
		return fmt.Errorf("no pinned library for %q", target)
	}
	dir := llamapack.Dir(target)
	if _, err := os.Lstat(dir); err == nil {
		return llamapack.Verify(dir, target)
	} else if !os.IsNotExist(err) {
		return err
	}
	parent := filepath.Dir(dir)
	cache := filepath.Join(parent, ".archives")
	if err := os.MkdirAll(cache, 0755); err != nil {
		return err
	}
	tmp, err := os.MkdirTemp(parent, ".install-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)
	stage := filepath.Join(tmp, "runtime")
	if err := os.Mkdir(stage, 0755); err != nil {
		return err
	}
	for _, a := range assets {
		archive := filepath.Join(cache, a.name)
		url := "https://github.com/ggml-org/llama.cpp/releases/download/" + llamapack.Version + "/" + a.name
		if err := download(url, archive, a); err != nil {
			return err
		}
		if err := extract(archive, stage); err != nil {
			return fmt.Errorf("%s: %w", a.name, err)
		}
	}
	if err := llamapack.Seal(stage, target); err != nil {
		return err
	}
	return os.Rename(stage, dir)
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
