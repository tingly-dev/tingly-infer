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
	loadSPM := func() (*Tokenizer, error) {
		spec, err := parseSPM(raw)
		if err != nil {
			return nil, err
		}
		return fromSPM(spec, siblingDir)
	}
	loadTiktoken := func() (*Tokenizer, error) {
		return parseTiktoken(raw, siblingDir)
	}
	// A SentencePiece ModelProto starts with field 1 (a piece message,
	// wire type 2), i.e. byte 0x0A. A tiktoken rank file starts with base64
	// text. The first byte picks the likely format; if that parser fails the
	// other is tried, since a leading blank line or an unusual first field
	// would otherwise misroute an otherwise valid file. Both parsers are
	// strict, so a misdetection cannot silently mis-tokenize.
	spmFirst := len(raw) > 0 && raw[0] == 0x0A
	if spmFirst {
		tok, spmErr := loadSPM()
		if spmErr == nil {
			return tok, nil
		}
		if tok, tikErr := loadTiktoken(); tikErr == nil {
			return tok, nil
		}
		return nil, fmt.Errorf("tokenizer.LoadModel %s: %w", modelPath, spmErr)
	}
	tok, tikErr := loadTiktoken()
	if tikErr == nil {
		return tok, nil
	}
	if tok, spmErr := loadSPM(); spmErr == nil {
		return tok, nil
	}
	return nil, fmt.Errorf("tokenizer.LoadModel %s: %w", modelPath, tikErr)
}
