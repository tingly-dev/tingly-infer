package runtime

import (
	"os"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/model"
)

// BenchmarkDirectoryScan measures resolving a directory of real GGUFs.
// TINGLY_SCAN_DIR selects the directory; endpoint loading is stubbed so the
// benchmark isolates resolution, the stage the pool parallelises. Compare it
// with -digest-cache-style warm runs by pointing the same directory at both
// cache modes.
//
//	TINGLY_SCAN_DIR=/path/to/models CGO_ENABLED=0 go test ./internal/runtime \
//	    -run '^$' -bench BenchmarkDirectoryScan -benchtime 3x
func BenchmarkDirectoryScan(b *testing.B) {
	dir := os.Getenv("TINGLY_SCAN_DIR")
	if dir == "" {
		b.Skip("set TINGLY_SCAN_DIR to a directory of GGUF checkpoints")
	}
	cache, err := model.NewDigestCache([]string{dir})
	if err != nil {
		b.Fatal(err)
	}
	noop := func(path string, spec model.Spec) (*endpoint, error) {
		return &endpoint{spec: spec, close: func() error { return nil }}, nil
	}
	scan := func(opts CPUOptions) error {
		_, _, err := scanModelsWith(dir, nil, opts, false,
			func(file string, live map[string]*model.Spec, o model.ResolveOptions) (model.Spec, error) {
				return model.ResolveConfigured(file, false, live, o)
			}, noop)
		return err
	}
	for _, tc := range []struct {
		name string
		opts CPUOptions
	}{
		{"strict", CPUOptions{}},
		{"cached", func() CPUOptions { o := CPUOptions{}; o.SetDigestCache(cache); return o }()},
	} {
		b.Run(tc.name, func(b *testing.B) {
			// Warm the page cache and, for the cached mode, the digest cache,
			// so every measured iteration describes a real reload.
			if err := scan(tc.opts); err != nil {
				b.Fatal(err)
			}
			b.ResetTimer()
			for range b.N {
				if err := scan(tc.opts); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
