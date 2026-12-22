package tokenizer

import (
	"fmt"
	"os"
	"path/filepath"
)

// modelFilePath resolves a model-file path to the tokenizer.model file and the
// directory that holds its sibling tokenizer_config.json.
func modelFilePath(path string) (modelPath, siblingDir string) {
	if st, err := os.Stat(path); err == nil && st.IsDir() {
		return filepath.Join(path, "tokenizer.model"), path
	}
	return path, filepath.Dir(path)
}

// LoadModel loads a tokenizer.model file, detecting either a SentencePiece
// ModelProto (ChatGLM, InternLM) or a tiktoken rank file (GLM-4), and reads the
// sibling tokenizer_config.json for added tokens, special ids and the chat
// template.
func LoadModel(path string) (*Tokenizer, error) {
	modelPath, siblingDir := modelFilePath(path)
	raw, err := readFileBounded(modelPath, 256<<20)
	if err != nil {
		return nil, fmt.Errorf("tokenizer.LoadModel: %w", err)
	}
	// A SentencePiece ModelProto starts with field 1 (a piece message,
	// wire type 2), i.e. byte 0x0A. A tiktoken rank file starts with base64
	// text, so the first byte distinguishes them without guessing.
	if len(raw) > 0 && raw[0] == 0x0A {
		spec, err := parseSPM(raw)
		if err != nil {
			return nil, fmt.Errorf("tokenizer.LoadModel %s: %w", modelPath, err)
		}
		tok, err := fromSPM(spec, siblingDir)
		if err != nil {
			return nil, fmt.Errorf("tokenizer.LoadModel %s: %w", modelPath, err)
		}
		return tok, nil
	}
	tok, err := parseTiktoken(raw, siblingDir)
	if err != nil {
		return nil, fmt.Errorf("tokenizer.LoadModel %s: %w", modelPath, err)
	}
	return tok, nil
}
