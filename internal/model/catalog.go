// Package model identifies local GGUF checkpoints and selects model behavior.
package model

const (
	// QwenSHA256 identifies the Qwen2.5 Q8_0 checkpoint used by the example.
	QwenSHA256     = "ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e"
	SmolID         = "smollm2-135m-instruct-q8-0"
	Qwen4BitID     = "qwen2.5-0.5b-instruct-q4-k-m"
	InklingID      = "inkling-2-mini-iq2-xxs"
	QwenID         = "qwen2.5-0.5b-instruct"
	Qwen3ID        = "qwen3-0.6b"
	Qwen35ID       = "qwen3.5-0.8b"
	DefaultContext = 2048
)

// The file name never determines which template or API identifier to use.
// Known digests preserve published IDs and previously verified backend limits.
var checkpoints = map[string]string{
	"2f953a44281cf861b19ccfdb2ce65f7648e1e92bda4af3729893604fd907c544": InklingID,
	"0ad885ffd4bb022fc4f0d33a3308fa108ef8613159d3b3a67e23abca056b7a6c": Qwen35ID,
	QwenSHA256: QwenID,
	"9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031": Qwen3ID,
	// GoInfer v0.27 dequantizes its Q4_K/Q6_K tensors, so it runs on either backend.
	"74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db": Qwen4BitID,
}

// These pinned exports retain their original llama.cpp restriction. SmolLM2
// also needs libllama for its smollm pre-tokenizer, which GoInfer declines.
var llamaOnly = map[string]string{
	"5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83": SmolID,
}
