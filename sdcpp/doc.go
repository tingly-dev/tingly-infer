// Package sdcpp binds the stable-diffusion.cpp C API (leejet/stable-diffusion.cpp,
// include/stable-diffusion.h) without cgo. The shared library is opened with
// purego at run time, so programs keep building with CGO_ENABLED=0 and the
// package compiles on a host with no stable-diffusion.cpp installed: Load is
// the entry point that needs one.
//
// The binding targets the opaque-option API introduced upstream in late 2026
// (sd_ctx_opt_create, sd_opt_set_*, sd_ctx_create, sd_generate_image,
// sd_result_*). It never mirrors a C struct layout except the read-only
// progress event, so new upstream keys do not break it. Older releases with
// new_sd_ctx/generate_image are rejected at load time by the missing symbols.
//
// # Basic use
//
//	lib, err := sdcpp.Load("/opt/stable-diffusion")
//	if err != nil {
//		return err
//	}
//	ctx, err := lib.NewContext(sdcpp.ContextOptions{
//		ModelPath: "/models/sd-turbo.gguf",
//		Threads:   4,
//	})
//	if err != nil {
//		return err
//	}
//	defer ctx.Close()
//
//	res, err := ctx.Generate(context.Background(), sdcpp.Request{
//		Prompt: "a red fox in the snow",
//		Steps:  4,
//	}, func(p sdcpp.Progress) { fmt.Println(p.Stage, p.Completed, p.Total) })
//	if err != nil {
//		return err
//	}
//	for _, im := range res.Images {
//		_ = im.PNG(os.Stdout)
//	}
//
// # Loading
//
// Load opens exactly the file or directory the caller names and never
// searches the system. The directory must be trusted: the library and the
// ggml backends next to it run with the privileges of the process.
// Lifecycle, admission, budgets and isolation belong to the caller.
package sdcpp
