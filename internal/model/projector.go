package model

import (
	"crypto/sha256"
	"fmt"
	"io"
	"os"

	"github.com/townsendmerino/aikit/v2/gguf"
)

// ProjectorInfo identifies a trusted multimodal projector (mmproj) file.
// It is separate from the text model: the descriptor records its digest so
// two deployments sharing a model cannot silently share KV built with
// different projectors.
type ProjectorInfo struct {
	SHA256       string
	Architecture string
	Projector    string
	Size         int64
}

// ResolveProjector validates and fingerprints an mmproj GGUF without loading
// the native library. mtmd still checks that the projector matches the model.
func ResolveProjector(path string) (ProjectorInfo, error) {
	f, err := os.Open(path)
	if err != nil {
		return ProjectorInfo{}, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return ProjectorInfo{}, err
	}
	if !st.Mode().IsRegular() || st.Size() == 0 {
		return ProjectorInfo{}, fmt.Errorf("expected a nonempty projector file: %s", path)
	}
	header := make([]byte, min(st.Size(), maxHeader))
	if _, err := io.ReadFull(f, header); err != nil {
		return ProjectorInfo{}, err
	}
	g, err := gguf.OpenGGUFBytes(header)
	if err != nil {
		return ProjectorInfo{}, fmt.Errorf("invalid projector GGUF or header exceeds 32 MiB: %w", err)
	}
	defer g.Close()
	arch, _ := g.Str("general.architecture")
	kind, _ := g.Str("general.type")
	projector, _ := g.Str("clip.projector_type")
	if arch == "" || (kind != "" && kind != "clip-vision" && kind != "clip-audio" && kind != "mmproj") {
		return ProjectorInfo{}, fmt.Errorf("not a multimodal projector: architecture %q, type %q", arch, kind)
	}
	// Audio-only projectors exist; this engine exposes images only. Accept
	// the explicit vision type, or any clip projector that declares a
	// projector type or a vision projection.
	dim, hasProjection := g.Uint("clip.vision.projection_dim")
	vision := kind == "clip-vision" || (kind != "clip-audio" && arch == "clip" && (projector != "" || hasProjection && dim > 0))
	if !vision {
		return ProjectorInfo{}, fmt.Errorf("projector %q has no vision encoder", kind)
	}
	if _, err := f.Seek(0, io.SeekStart); err != nil {
		return ProjectorInfo{}, err
	}
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return ProjectorInfo{}, err
	}
	return ProjectorInfo{SHA256: fmt.Sprintf("%x", h.Sum(nil)), Architecture: arch, Projector: projector, Size: st.Size()}, nil
}
