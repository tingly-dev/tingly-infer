package setup_test

import (
	"context"
	"crypto/sha256"
	"fmt"
	"net/http/httptest"
	"os"
	"time"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/catalog"
	"github.com/tingly-dev/tingly-infer/internal/modelfetch/hubtest"
	"github.com/tingly-dev/tingly-infer/setup"
)

// Example installs a small pinned model through a fake Hub and builds its
// runtime configuration. It mirrors what an embedding app does for a catalog
// model, without touching the network.
func Example() {
	body := []byte("tiny-gguf")
	cat := &catalog.Catalog{
		Version: 1, Default: "tiny",
		Models: []catalog.Model{{
			Name: "tiny", Title: "Tiny", License: "MIT", Hardware: catalog.HardwareCPU,
			MinRAMGiB: 1, RecommendedRAMGiB: 2,
			Files: []catalog.File{{
				Role: catalog.RoleWeights, Repo: "org/tiny",
				Revision: "0123456789abcdef0123456789abcdef01234567",
				Path:     "tiny.gguf", Size: int64(len(body)),
				SHA256: fmt.Sprintf("%x", sha256.Sum256(body)), Dest: "model.gguf",
			}},
		}},
	}
	hub := hubtest.New("org/tiny", map[string]string{"tiny.gguf": string(body)})
	server := httptest.NewServer(hub)
	defer server.Close()
	dir, err := os.MkdirTemp("", "setup-example-")
	if err != nil {
		panic(err)
	}
	defer os.RemoveAll(dir)

	plan, err := setup.PlanFromCatalog(context.Background(), cat, "tiny",
		setup.Host{GOOS: "linux", GOARCH: "amd64", Profile: "cpu"})
	if err != nil {
		panic(err)
	}
	events := 0
	res, err := setup.Ensure(context.Background(), plan, setup.Options{
		Dir: dir, Endpoint: server.URL, SkipRuntimes: true,
		Progress: func(setup.Event) { events++ },
	})
	if err != nil {
		panic(err)
	}
	cfg, err := res.ModelConfig("local-chat")
	if err != nil {
		panic(err)
	}
	fmt.Println(cfg.ID, res.Files[0].State, events > 0, cfg.Options.Library == "")
	// Output:
	// local-chat fetched true true
}

// Example_tinglyBox shows the Tingly Box flow: a config with only a catalog
// model name becomes a ready infer.ModelConfig and Manager. It is compiled as
// part of the test suite but not run (no Output), because installing the real
// qwen2.5-0.5b weights and llama.cpp runtime needs network access.
func Example_tinglyBox() {
	ctx := context.Background()

	// TB stores only the catalog name; Infer derives the files and runtime.
	plan, err := setup.Plan(ctx, "qwen2.5-0.5b", setup.Host{})
	if err != nil {
		return
	}
	res, err := setup.Ensure(ctx, plan, setup.Options{
		Dir:      "/var/lib/tingly-box/models",
		Progress: func(e setup.Event) { _ = e },
	})
	if err != nil {
		return
	}
	cfg, err := res.ModelConfig("local-chat")
	if err != nil {
		return
	}
	cfg.Preload = true
	cfg.KeepAlive = 5 * time.Minute

	manager, err := infer.NewManager([]infer.ModelConfig{cfg}, 1)
	if err != nil {
		return
	}
	defer manager.Close()
	_ = manager
}
