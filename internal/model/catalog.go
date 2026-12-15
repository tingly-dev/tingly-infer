// Package model identifies local GGUF checkpoints and selects model behavior.
package model

const (
	// QwenSHA256 identifies the Qwen2.5 Q8_0 checkpoint used by the example.
	QwenSHA256    = "ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e"
	SmolID        = "smollm2-135m-instruct-q8-0"
	Qwen4BitID    = "qwen2.5-0.5b-instruct-q4-k-m"
	InklingID     = "inkling-2-mini-iq2-xxs"
	QwenID        = "qwen2.5-0.5b-instruct"
	Qwen3ID       = "qwen3-0.6b"
	Qwen35ID      = "qwen3.5-0.8b"
	SmolVLMSHA256 = "2a31195d3769c0b0fd0a4906201666108834848db768af11de1d2cef7cd35e65"
	// SmolVLMProjectorSHA256 is the matching mmproj, verified with mtmd.
	SmolVLMProjectorSHA256 = "7e943f7c53f0382a6fc41b6ee0c2def63ba4fded9ab8ed039cc9e2ab905e0edd"
	// LFM2AudioSHA256 identifies the LFM2-Audio-1.5B Q8_0 chat weights.
	LFM2AudioSHA256 = "adbe49974b252414b4748669e741cc8bd64517e10fdb9ffffd6a3b00a4c1e214"
	// LFM2AudioProjectorSHA256 is the matching audio mmproj
	// (clip.has_audio_encoder, clip.projector_type=lfm2a), verified with mtmd.
	LFM2AudioProjectorSHA256 = "e6f0d0c7f303a38e6be3deaa5562b362d8d73f8aaf38a01b526774b2710af65f"
	DefaultContext           = 2048
)

// Checkpoint is one pinned entry of the built-in catalog. Projector, when set,
// is the only mmproj digest strict admission accepts with these weights.
// Several checkpoints may name the same projector: the projector is identified
// by its own file digest, so sharing one does not duplicate its identity.
// An empty ID pins the components without renaming the route: the weights keep
// their content-derived ID, so adding a projector does not break clients.
type Checkpoint struct {
	ID        string
	Projector string // optional pinned mmproj SHA-256
	LlamaOnly bool
}

// The file name never determines which template or API identifier to use.
// Known digests preserve published IDs and previously verified backend limits.
var checkpoints = map[string]Checkpoint{
	"2f953a44281cf861b19ccfdb2ce65f7648e1e92bda4af3729893604fd907c544": {ID: InklingID},
	"0ad885ffd4bb022fc4f0d33a3308fa108ef8613159d3b3a67e23abca056b7a6c": {ID: Qwen35ID},
	QwenSHA256: {ID: QwenID},
	"9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031": {ID: Qwen3ID},
	// SmolVLM pins the mmproj but keeps the content-derived weights ID.
	SmolVLMSHA256: {Projector: SmolVLMProjectorSHA256, LlamaOnly: true},
	// LFM2-Audio likewise pins its audio mmproj without renaming the route.
	// The projector, not the catalog, decides whether the component role is
	// audio-projector.
	LFM2AudioSHA256: {Projector: LFM2AudioProjectorSHA256, LlamaOnly: true},
	// GoInfer v0.27 dequantizes its Q4_K/Q6_K tensors, so it runs on either backend.
	"74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db": {ID: Qwen4BitID},
	// SmolLM2 needs libllama for its smollm pre-tokenizer, which GoInfer declines.
	"5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83": {ID: SmolID, LlamaOnly: true},
}

// lookup returns the pinned catalog entry for a weights digest.
func lookup(sum string) (Checkpoint, bool) {
	entry, ok := checkpoints[sum]
	return entry, ok
}
