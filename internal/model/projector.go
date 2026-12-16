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
// different projectors. Vision and Audio say which encoders it carries.
type ProjectorInfo struct {
	SHA256       string
	Architecture string
	Projector    string
	Size         int64
	Vision       bool
	Audio        bool
}

// projectorRole names the descriptor component for a resolved projector. An
// audio-only projector is its own role; one that also carries a vision
// encoder keeps the established projector role so existing identities hold.
func projectorRole(info ProjectorInfo) string {
	if info.Audio && !info.Vision {
		return RoleAudioProjector
	}
	return RoleProjector
}

// identityOf hashes the role and digest of every declared component. The
// projector keeps its own digest, so two checkpoints that share one projector
// do not duplicate its identity. A text-only descriptor keeps the historical
// projector line, so its identity is unchanged; a declared role is never
// dropped even if its digest is still empty.
func identityOf(weights string, projector Component) string {
	role, sum := RoleProjector, projector.SHA256
	if projector.Role != "" {
		role = projector.Role
	}
	h := sha256.New()
	fmt.Fprintf(h, "%s:%s\n%s:%s\n", RoleWeights, weights, role, sum)
	return fmt.Sprintf("%x", h.Sum(nil))
}

// WithoutProjector drops a projector inherited from a reused live descriptor,
// so a scan that no longer configures one does not keep its identity.
func WithoutProjector(m Spec) Spec {
	m.Projector = Component{}
	m.ProjectorArchitecture = ""
	m.Vision = false
	m.Audio = false
	m.Identity = identityOf(m.SHA256, Component{})
	return m
}

// WithProjector resolves path and declares it as the projector component of m.
// Under pinnedOnly the catalog entry for these weights must name exactly this
// projector digest. Every error names the projector file.
func WithProjector(m Spec, path string, pinnedOnly bool) (Spec, error) {
	info, err := ResolveProjector(path)
	if err != nil {
		return Spec{}, fmt.Errorf("projector %s: %w", path, err)
	}
	return DeclareProjector(m, info, path, pinnedOnly)
}

// DeclareProjector attaches an already resolved projector to m and recomputes
// the model identity. Resolve once and call this for each checkpoint when
// several models share one projector.
func DeclareProjector(m Spec, info ProjectorInfo, path string, pinnedOnly bool) (Spec, error) {
	if pinnedOnly {
		entry, ok := lookup(m.SHA256)
		switch {
		case !ok:
			return Spec{}, fmt.Errorf("projector %s: checkpoint %s is not in the pinned catalog", path, m.SHA256)
		case entry.Projector == "":
			return Spec{}, fmt.Errorf("projector %s: no pinned projector is declared for checkpoint %s", path, m.SHA256)
		case entry.Projector != info.SHA256:
			return Spec{}, fmt.Errorf("projector %s: unrecognized SHA-256 %s for checkpoint %s", path, info.SHA256, m.SHA256)
		}
	}
	m.Projector = Component{Role: projectorRole(info), SHA256: info.SHA256, Size: info.Size}
	m.ProjectorArchitecture = info.Architecture
	m.Vision = info.Vision
	m.Audio = info.Audio
	m.Identity = identityOf(m.SHA256, m.Projector)
	return m, nil
}

// ResolveProjector validates and fingerprints an mmproj GGUF without loading
// the native library. mtmd still checks that the projector matches the model.
func ResolveProjector(path string) (ProjectorInfo, error) {
	return ResolveProjectorCached(path, nil)
}

// ResolveProjectorCached is ResolveProjector with an optional digest cache, so
// a cold start that also resolves weights can reuse both digests of a trusted
// directory. A nil cache hashes the whole projector every time.
func ResolveProjectorCached(path string, cache *DigestCache) (ProjectorInfo, error) {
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
	// b13171 declares the encoders explicitly. The legacy fallback applies
	// only when neither key is present: an explicit false must stay false.
	vision, presentVision := g.Metadata["clip.has_vision_encoder"].(bool)
	audio, presentAudio := g.Metadata["clip.has_audio_encoder"].(bool)
	if !presentVision && !presentAudio {
		dim, hasProjection := g.Uint("clip.vision.projection_dim")
		vision = kind == "clip-vision" || (kind != "clip-audio" && arch == "clip" && (projector != "" || hasProjection && dim > 0))
		audio = kind == "clip-audio"
	}
	if !vision && !audio {
		return ProjectorInfo{}, fmt.Errorf("projector %q has no multimodal encoder", kind)
	}
	sum, ok := cache.Lookup(path, st)
	if !ok {
		sum, err = hashStream(f, header, nil)
		if err != nil {
			return ProjectorInfo{}, err
		}
		cache.Store(path, st, sum)
	}
	return ProjectorInfo{SHA256: sum, Architecture: arch, Projector: projector, Size: st.Size(),
		Vision: vision, Audio: audio}, nil
}
