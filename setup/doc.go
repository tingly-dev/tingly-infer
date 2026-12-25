// Package setup plans, installs and checks the local resources a model needs:
// catalog weights downloaded into the shared Hugging Face cache, and the pinned
// native runtime (llama.cpp, whisper.cpp, stable-diffusion.cpp or MLX) for the
// target host.
//
// It is the library behind `tingly-infer setup`, `doctor` and the native
// library scripts, so an embedding app such as Tingly Box can drive the same
// pinned resources without shelling out. Nothing here adds an HTTP API: the
// host owns its routes and calls Plan, Ensure, Doctor and Remove directly.
//
// Typical use:
//
//	plan, err := setup.Plan(ctx, "qwen2.5-0.5b", setup.Host{})
//	if err != nil {
//		return err
//	}
//	res, err := setup.Ensure(ctx, plan, setup.Options{
//		Dir:      dataDir,
//		Progress: func(e setup.Event) { report(e) },
//	})
//	if err != nil {
//		return err
//	}
//	cfg, err := res.ModelConfig("local-chat")
//	if err != nil {
//		return err
//	}
//	m, err := infer.NewManager([]infer.ModelConfig{cfg}, 1)
//
// MLX catalog entries (hardware "mlx", for example "mlx-qwen2.5-0.5b") install
// a Hugging Face safetensors directory and the pinned MLX runtime; on macOS
// arm64 ModelConfig returns a config with Path set to that directory and
// Options.Backend set to infer.BackendMLX. Other platforms get a Plan warning
// and a ModelConfig error.
//
// All operations honor context cancellation. Ensure is idempotent: verified
// files and runtimes are reused, partial downloads resume through Range
// requests, and a pinned digest is checked before anything is published.
package setup
