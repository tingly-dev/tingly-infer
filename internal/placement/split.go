package placement

import (
	"fmt"
	"slices"
	"strings"
	"time"
)

// Split modes of a multi-device partition. They map one to one to
// llama.cpp's llama_split_mode; SplitAuto lets the planner choose.
const (
	// SplitLayer assigns whole layers (and their KV) to devices in order.
	// Each token crosses one device boundary per segment; it is the default.
	SplitLayer = "layer"
	// SplitRow is llama.cpp's legacy row split: matrix rows of each layer
	// SplitRow is llama.cpp's legacy row split: matrix rows of each layer
	// are spread over the devices through a backend split buffer, which
	// upstream only implements on SYCL (and Hexagon, not a llama backend
	// here). On CUDA and other backends llama.cpp's make_gpu_buft_list
	// throws "does not support split buffers", so Infer falls back to layer.
	SplitRow = "row"
	// SplitTensor is llama.cpp's tensor parallelism (b13865 meta device):
	// every layer runs on all devices with a reduction per block, so the
	// devices should be similar and linked by a fast interconnect.
	SplitTensor = "tensor"
	// SplitAuto chooses tensor for similar cards on a fast link and layer
	// otherwise. It is a policy value, never a resolved partition kind.
	SplitAuto = "auto"
)

// ValidSplitMode reports whether mode is a known request: empty (layer),
// layer, row, tensor or auto.
func ValidSplitMode(mode string) bool {
	return mode == "" || mode == SplitLayer || mode == SplitRow || mode == SplitTensor || mode == SplitAuto
}

// Link kinds between two devices of one node.
const (
	LinkNVLink = "nvlink"
	LinkXGMI   = "xgmi" // AMD Infinity Fabric
	LinkPCIe   = "pcie"
)

// Link is a known interconnect between two devices, named as in Room.Name.
// Bandwidth is bytes/s, zero when unknown.
type Link struct {
	A, B      string
	Kind      string
	Bandwidth float64
	// Latency and Source are reported by topology providers (Topology);
	// the split rules do not use them.
	Latency time.Duration `json:",omitempty"`
	Source  string        `json:",omitempty"` // probed, measured, assumed, simulated
}

// fastLinkBandwidth is the bandwidth from which an unnamed link counts as a
// tensor-parallel interconnect: twice an effective PCIe 4.0 x16 link.
const fastLinkBandwidth = 50e9

func (l Link) fast() bool {
	return l.Kind == LinkNVLink || l.Kind == LinkXGMI || l.Bandwidth >= fastLinkBandwidth
}

// similarCapacity is the largest capacity ratio still called similar cards.
const similarCapacity = 1.15

// rowBackends are the backends whose llama.cpp implementation provides
// ggml_backend_split_buffer_type. Upstream ships it only for SYCL (and
// Hexagon, which is not a llama inference backend here); CUDA, Vulkan and
// Metal do not, and llama.cpp's make_gpu_buft_list rejects a row split on
// them with "does not support split buffers".
var rowBackends = []string{"SYCL"}

// RowSupported reports whether llama.cpp implements the row split on
// backend. The backend name is matched case-insensitively.
func RowSupported(backend string) bool {
	return slices.ContainsFunc(rowBackends, func(b string) bool { return strings.EqualFold(b, backend) })
}

// SplitFallbackReason explains a requested split mode that the selected
// devices cannot run.
func SplitFallbackReason(requested, applied string) string {
	return fmt.Sprintf("%s split is not available on these devices; llama.cpp splits %s", requested, applied)
}

// tensorUnsupported are GGUF architectures for which b13865's
// llm_arch_supports_sm_tensor returns false (51 architectures): loading them
// with the tensor split fails. Keep in sync with llama.cpp when the pin moves.
var tensorUnsupported = []string{
	"quark", "apertus", "clover_moe", "zaya1", "grok", "mpt", "bloom", "jais", "refact", "plamo2",
	"minicpm3", "gemma3n", "mamba", "mamba2", "jamba", "falcon-h1", "inkling2", "inkling2_loop", "olmo2",
	"olmoe", "deepseek2", "deepseek32", "hy_v4", "hy_v4_next_dfly", "hy_v4_flash", "dots3note", "xing4_0",
	"glm-dsa", "glm-loop", "bitnet", "t5", "cohere_asr_v2", "nemotron_h", "nemotron_h_moe",
	"granitehybrid", "minimax-01", "minimax-m2", "minimax-m3", "mistral4", "mistral-large4",
	"nemochonk", "mellum", "flint", "laguna", "kimi-linear", "bailingmoe3", "kimi-k3", "kimi-k31",
	"raon1", "qwen3tts", "limite",
}

// TensorSupport returns why llama.cpp b13865 cannot load a model with the
// tensor split, or "" when it can. hadamard is the GGUF's
// prism.hadamard.version (zero when absent): folded weights are rejected.
func TensorSupport(arch string, hadamard uint64) string {
	if slices.Contains(tensorUnsupported, arch) {
		return fmt.Sprintf("llama.cpp has no tensor split for architecture %q", arch)
	}
	if hadamard != 0 {
		return "llama.cpp has no tensor split for Hadamard-folded weights"
	}
	return ""
}

// ChooseSplit resolves the split mode of an ordered multi-device group.
// mode is the request (empty means layer); noTensor is TensorSupport's
// reason for the model. The reason explains a choice that differs from an
// explicit request or the auto rule's alternative. One device never
// splits: the result is "none".
//
// Rules: layer is always valid. Row needs every device on a backend with a
// split buffer (SYCL only); elsewhere the request falls back to layer with
// a reason. Tensor needs one backend and a model llama.cpp
// can split by tensor. Auto picks tensor only when it is valid, the cards
// are similar (same description when known, capacities within 15 percent)
// and every pair has a fast link (NVLink, XGMI or at least 50 GB/s); on PCIe
// the per-block reductions usually cost more than the parallel reads gain,
// so auto keeps layer.
func ChooseSplit(group []Room, mode string, links []Link, noTensor string) (kind, reason string) {
	if len(group) < 2 {
		return "none", ""
	}
	backend := group[0].Backend
	oneBackend := !slices.ContainsFunc(group, func(r Room) bool { return r.Backend != backend })
	switch mode {
	case "", SplitLayer:
		return SplitLayer, ""
	case SplitRow:
		if !oneBackend {
			return SplitLayer, "row split needs devices of one backend"
		}
		if !RowSupported(backend) {
			return SplitLayer, fmt.Sprintf("row split needs a SYCL group, %s splits layers", backend)
		}
		return SplitRow, ""
	case SplitTensor:
		if !oneBackend {
			return SplitLayer, "tensor split needs devices of one backend"
		}
		if noTensor != "" {
			return SplitLayer, noTensor
		}
		return SplitTensor, ""
	case SplitAuto:
		switch {
		case !oneBackend:
			return SplitLayer, "auto: devices of several backends"
		case noTensor != "":
			return SplitLayer, "auto: " + noTensor
		case !similar(group):
			return SplitLayer, "auto: dissimilar devices"
		case !fastLinked(group, links):
			return SplitLayer, "auto: no fast link between every device pair"
		}
		return SplitTensor, "auto: similar devices on a fast link"
	}
	return SplitLayer, fmt.Sprintf("unknown split mode %q", mode)
}

func similar(group []Room) bool {
	lo, hi := ^uint64(0), uint64(0)
	for _, r := range group {
		if r.Description != "" && group[0].Description != "" && r.Description != group[0].Description {
			return false
		}
		c := max(r.CapMiB, r.FreeMiB)
		lo, hi = min(lo, c), max(hi, c)
	}
	return lo > 0 && float64(hi) <= float64(lo)*similarCapacity
}

func fastLinked(group []Room, links []Link) bool {
	for i := range group {
		for j := i + 1; j < len(group); j++ {
			a, b := group[i].Name, group[j].Name
			if !slices.ContainsFunc(links, func(l Link) bool {
				return l.fast() && (l.A == a && l.B == b || l.A == b && l.B == a)
			}) {
				return false
			}
		}
	}
	return true
}
