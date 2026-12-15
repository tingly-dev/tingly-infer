package main

import (
	"fmt"
	"strings"
)

// Roles name the components stable-diffusion.cpp loads. A single-file SD/SDXL
// checkpoint uses only roleDiffusion (sd.cpp's model_path).
const (
	roleDiffusion   = "diffusion"    // diffusion_model_path; model_path for single-file checkpoints
	roleTextEncoder = "text_encoder" // llm_path
	roleVAE         = "vae"          // vae_path
)

// pin is one component file. Revision is the commit the file was pinned from,
// not a branch, so the same size and SHA-256 keep resolving even after the
// repository moves.
type pin struct {
	Role     string `json:"role"`
	Repo     string `json:"repo"`     // Hugging Face org/name
	Revision string `json:"revision"` // pinned commit
	File     string `json:"file"`     // path inside the repository
	Name     string `json:"name"`     // file name in the local layout
	Size     int64  `json:"size"`
	SHA256   string `json:"sha256"`
}

type model struct {
	Name    string
	Title   string
	GPU     bool
	Default bool
	Note    string
	Files   []pin
}

// record is the provenance written next to the fetched files.
type record struct {
	Version int    `json:"version"`
	Model   string `json:"model"`
	Files   []pin  `json:"files"`
}

const recordVersion = 1

// models is the small manifest. The default entry is CPU-friendly so tests
// stay fast; the Qwen-Image entries are opt-in and need a GPU.
//
// To refresh a pin: read the file's size and LFS oid from the repository tree
// (https://huggingface.co/api/models/<repo>/tree/<revision>?recursive=true),
// record the repository's current commit sha as Revision, and re-run
// image:check. Never point Revision at "main".
var models = []model{
	{
		Name:    "sd-turbo",
		Title:   "SD-Turbo Q8_0 single-file checkpoint (CPU-friendly)",
		Default: true,
		Note:    "text encoder and VAE are embedded in the checkpoint",
		Files: []pin{{
			Role:     roleDiffusion,
			Repo:     "Green-Sky/SD-Turbo-GGUF",
			Revision: "19a31586d02d64a73b4419bc193b3ecfaf38e1f0",
			File:     "sd_turbo-f16-q8_0.gguf",
			Name:     "model.gguf",
			Size:     2023745376,
			SHA256:   "d50be7655f0a554cf8041c145d88b210bd5f3c545423119dee62ae08cae51580",
		}},
	},
	{
		Name:  "qwen-image-q2-k",
		Title: "Qwen-Image Q2_K with Qwen2.5-VL-7B Q4_K_M and VAE",
		GPU:   true,
		Note:  "largest quality loss; intended for a 16 GB GPU with offload-to-cpu",
		Files: []pin{
			{
				Role:     roleDiffusion,
				Repo:     "QuantStack/Qwen-Image-GGUF",
				Revision: "257f261fa92593bed760aa6fa3f7921a49fea00f",
				File:     "Qwen_Image-Q2_K.gguf",
				Name:     "dit.gguf",
				Size:     7062518304,
				SHA256:   "a857b69b74337995224476244b8f652a32d28d1d330e405eaf8bd7ea3fe3fa6c",
			},
			{
				Role:     roleTextEncoder,
				Repo:     "mradermacher/Qwen2.5-VL-7B-Instruct-GGUF",
				Revision: "cfa2baa09946b211c107e6e104948987a64dd2c1",
				File:     "Qwen2.5-VL-7B-Instruct.Q4_K_M.gguf",
				Name:     "text-encoder.gguf",
				Size:     4683072512,
				SHA256:   "0f00a930ba3108b6861ddadf74d8ebbd82e257c63eba728e62c3e8970f5eed94",
			},
			{
				Role:     roleVAE,
				Repo:     "QuantStack/Qwen-Image-GGUF",
				Revision: "257f261fa92593bed760aa6fa3f7921a49fea00f",
				File:     "VAE/Qwen_Image-VAE.safetensors",
				Name:     "vae.safetensors",
				Size:     253806246,
				SHA256:   "a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f",
			},
		},
	},
	{
		Name:  "qwen-image-q4-k-m",
		Title: "Qwen-Image Q4_K_M with Qwen2.5-VL-7B Q4_K_M and VAE",
		GPU:   true,
		Note:  "about 18 GB of weights; fits a 24 GB GPU with offload-to-cpu",
		Files: []pin{
			{
				Role:     roleDiffusion,
				Repo:     "QuantStack/Qwen-Image-GGUF",
				Revision: "257f261fa92593bed760aa6fa3f7921a49fea00f",
				File:     "Qwen_Image-Q4_K_M.gguf",
				Name:     "dit.gguf",
				Size:     13065746976,
				SHA256:   "645473886d7dbb0103f84c563c798f7b0867293d919752d4d6be6a432b0bc988",
			},
			{
				Role:     roleTextEncoder,
				Repo:     "mradermacher/Qwen2.5-VL-7B-Instruct-GGUF",
				Revision: "cfa2baa09946b211c107e6e104948987a64dd2c1",
				File:     "Qwen2.5-VL-7B-Instruct.Q4_K_M.gguf",
				Name:     "text-encoder.gguf",
				Size:     4683072512,
				SHA256:   "0f00a930ba3108b6861ddadf74d8ebbd82e257c63eba728e62c3e8970f5eed94",
			},
			{
				Role:     roleVAE,
				Repo:     "QuantStack/Qwen-Image-GGUF",
				Revision: "257f261fa92593bed760aa6fa3f7921a49fea00f",
				File:     "VAE/Qwen_Image-VAE.safetensors",
				Name:     "vae.safetensors",
				Size:     253806246,
				SHA256:   "a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f",
			},
		},
	},
	{
		Name:  "qwen-image-edit-q4-k-m",
		Title: "Qwen-Image-Edit Q4_K_M with Qwen2.5-VL-7B Q4_K_M and VAE",
		GPU:   true,
		Note:  "about 18 GB of weights; needs a reference image and a 24 GB GPU",
		Files: []pin{
			{
				Role:     roleDiffusion,
				Repo:     "QuantStack/Qwen-Image-Edit-GGUF",
				Revision: "acab6f9f09973bc8a128a1e04e809acb65784e1c",
				File:     "Qwen_Image_Edit-Q4_K_M.gguf",
				Name:     "dit.gguf",
				Size:     13065746976,
				SHA256:   "52fde8590c26b361158bf40c573cc18805c65279cdd86fb38710863771c8eaf0",
			},
			{
				Role:     roleTextEncoder,
				Repo:     "mradermacher/Qwen2.5-VL-7B-Instruct-GGUF",
				Revision: "cfa2baa09946b211c107e6e104948987a64dd2c1",
				File:     "Qwen2.5-VL-7B-Instruct.Q4_K_M.gguf",
				Name:     "text-encoder.gguf",
				Size:     4683072512,
				SHA256:   "0f00a930ba3108b6861ddadf74d8ebbd82e257c63eba728e62c3e8970f5eed94",
			},
			{
				Role:     roleVAE,
				Repo:     "QuantStack/Qwen-Image-GGUF",
				Revision: "257f261fa92593bed760aa6fa3f7921a49fea00f",
				File:     "VAE/Qwen_Image-VAE.safetensors",
				Name:     "vae.safetensors",
				Size:     253806246,
				SHA256:   "a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f",
			},
		},
	},
}

func findModel(name string) (model, bool) {
	for _, m := range models {
		if m.Name == name {
			return m, true
		}
	}
	return model{}, false
}

func totalBytes(m model) int64 {
	var n int64
	for _, p := range m.Files {
		n += p.Size
	}
	return n
}

// validateModels rejects a malformed manifest at startup, so a typo in a pin
// cannot silently weaken verification.
func validateModels(list []model) error {
	seen := map[string]bool{}
	defaults := 0
	for _, m := range list {
		if m.Name == "" || m.Name == "." || m.Name == ".." || strings.ContainsAny(m.Name, `/\:`) {
			return fmt.Errorf("model %q: invalid name", m.Name)
		}
		if seen[m.Name] {
			return fmt.Errorf("duplicate model %q", m.Name)
		}
		seen[m.Name] = true
		if m.Default {
			defaults++
			if m.GPU {
				return fmt.Errorf("model %s: the default model must run on CPU", m.Name)
			}
		}
		if len(m.Files) == 0 {
			return fmt.Errorf("model %s: no files", m.Name)
		}
		roles := map[string]bool{}
		names := map[string]bool{}
		for _, p := range m.Files {
			if !validRole(p.Role) {
				return fmt.Errorf("model %s: invalid role %q", m.Name, p.Role)
			}
			if roles[p.Role] {
				return fmt.Errorf("model %s: duplicate role %q", m.Name, p.Role)
			}
			roles[p.Role] = true
			if p.Name == "" || strings.ContainsAny(p.Name, `/\:`) || p.Name == "." || p.Name == ".." {
				return fmt.Errorf("model %s: invalid local file name %q", m.Name, p.Name)
			}
			if p.Name == recordName {
				return fmt.Errorf("model %s: local file name %q is reserved", m.Name, p.Name)
			}
			if names[p.Name] {
				return fmt.Errorf("model %s: duplicate local file name %q", m.Name, p.Name)
			}
			names[p.Name] = true
			if p.Size <= 0 {
				return fmt.Errorf("model %s: %s has no pinned size", m.Name, p.Name)
			}
			if !isHex(p.SHA256, 64) {
				return fmt.Errorf("model %s: %s has invalid sha256 %q", m.Name, p.Name, p.SHA256)
			}
			if !isHex(p.Revision, 40) {
				return fmt.Errorf("model %s: %s revision %q is not a commit", m.Name, p.Name, p.Revision)
			}
			parts := strings.Split(p.Repo, "/")
			if len(parts) != 2 || parts[0] == "" || parts[1] == "" {
				return fmt.Errorf("model %s: invalid repo %q", m.Name, p.Repo)
			}
			if !safeRelFile(p.File) {
				return fmt.Errorf("model %s: invalid repo file %q", m.Name, p.File)
			}
		}
	}
	if defaults != 1 {
		return fmt.Errorf("want exactly one default model, have %d", defaults)
	}
	return nil
}

func validRole(role string) bool {
	switch role {
	case roleDiffusion, roleTextEncoder, roleVAE:
		return true
	}
	return false
}

func isHex(s string, n int) bool {
	if len(s) != n {
		return false
	}
	// Pins and digests are lowercase everywhere else; accepting uppercase here
	// would validate a pin that can never match.
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !(c >= '0' && c <= '9' || c >= 'a' && c <= 'f') {
			return false
		}
	}
	return true
}

// safeRelFile accepts a repository-relative path without empty, "." or ".."
// segments, mirroring hfcache's snapshot rules so a bad pin fails at startup.
func safeRelFile(name string) bool {
	if name == "" || strings.HasPrefix(name, "/") || strings.ContainsAny(name, "\\:\x00") {
		return false
	}
	for _, part := range strings.Split(name, "/") {
		if part == "" || part == "." || part == ".." {
			return false
		}
	}
	return true
}
