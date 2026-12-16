package llamacpp

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"

	"github.com/hybridgroup/yzma/pkg/llama"
	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/generation"
	"github.com/tingly-dev/tingly-infer/internal/parallel"
	"github.com/townsendmerino/aikit/v2/gguf"
)

// LoRA adapters are small, so the bounded header covers every metadata and
// tensor-info entry. The rest of the file is only read for its digest.
const maxLoRAHeader = 32 << 20

// loadedLoRA keeps one adapter handle together with its reported state.
// A failed adapter stays in the map with a zero handle so requests that name
// it get a clear error while the base model keeps serving.
type loadedLoRA struct {
	handle llama.AdapterLora
	info   backend.AdapterInfo
}

// inspectLoRA verifies the pinned digest and the base-model metadata before
// llama.cpp sees the file. llama.cpp validates tensor names and shapes on
// init; the architecture and block count checks turn the common mismatches
// into a specific error instead of a generic native failure.
func inspectLoRA(a backend.LoRA, arch string, blocks uint64) (int64, error) {
	f, err := os.Open(a.Path)
	if err != nil {
		// The recorded failure is returned to API callers and published in
		// /healthz, so it must not disclose the operator's filesystem layout.
		return 0, pathless(err)
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return 0, pathless(err)
	}
	if !st.Mode().IsRegular() {
		return 0, fmt.Errorf("expected a regular GGUF file")
	}
	size := st.Size()
	header := make([]byte, min(size, maxLoRAHeader))
	if _, err = io.ReadFull(f, header); err != nil {
		return size, err
	}
	h := sha256.New()
	h.Write(header)
	if _, err = io.Copy(h, f); err != nil {
		return size, err
	}
	if got := hex.EncodeToString(h.Sum(nil)); got != a.SHA256 {
		return size, fmt.Errorf("digest %s does not match pinned %s", got, a.SHA256)
	}
	g, err := gguf.OpenGGUFBytes(header)
	if err != nil {
		return size, fmt.Errorf("invalid GGUF: %w", err)
	}
	defer g.Close()
	if kind, _ := g.Str("general.type"); kind != "adapter" {
		return size, fmt.Errorf("expected general.type adapter, got %q", kind)
	}
	if kind, _ := g.Str("adapter.type"); kind != "lora" {
		return size, fmt.Errorf("expected adapter.type lora, got %q", kind)
	}
	if base, ok := g.Str("general.architecture"); !ok || base != arch {
		return size, fmt.Errorf("base architecture %q does not match model %q", base, arch)
	}
	if blocks > 0 {
		for _, name := range g.Names() {
			if n, ok := blockIndex(name); ok && uint64(n)+1 > blocks {
				return size, fmt.Errorf("targets block %d beyond the model's %d blocks", n, blocks)
			}
		}
	}
	return size, nil
}

// loraHandle resolves a request's adapter selection. The runtime rejects
// unknown and failed adapters before admission; this keeps the native path
// safe if it is called directly.
func (m *llamaModel) loraHandle(a generation.Adapter) (llama.AdapterLora, error) {
	if a.Name == "" {
		return 0, nil
	}
	entry := m.adapters[a.Name]
	if entry == nil || entry.handle == 0 {
		return 0, fmt.Errorf("%w: LoRA adapter %q is not loaded", contracts.ErrBackend, a.Name)
	}
	return entry.handle, nil
}

// pathless keeps the operation and cause of a file error but drops the path.
func pathless(err error) error {
	var pe *os.PathError
	if errors.As(err, &pe) {
		return fmt.Errorf("%s: %w", pe.Op, pe.Err)
	}
	return err
}

// blockIndex returns N for "blk.N.<...>" tensor names.
func blockIndex(name string) (int, bool) {
	rest, ok := strings.CutPrefix(name, "blk.")
	if !ok {
		return 0, false
	}
	digits, _, ok := strings.Cut(rest, ".")
	if !ok {
		return 0, false
	}
	n, err := strconv.Atoi(digits)
	return n, err == nil && n >= 0
}

// loadAdapters loads every configured adapter once per model instance. No
// failure escapes: a broken adapter is recorded and only requests that name it
// are rejected.
func (m *llamaModel) loadAdapters(model llama.Model, adapters []backend.LoRA, arch string, blocks uint64) []backend.AdapterInfo {
	m.adapters = make(map[string]*loadedLoRA, len(adapters))
	infos := make([]backend.AdapterInfo, 0, len(adapters))
	// Verification only reads and hashes independent files, so adapters are
	// inspected side by side; the native handle initialization stays serial.
	type check struct {
		size int64
		err  error
	}
	checks, _ := parallel.Indexed(len(adapters), len(adapters), func(i int) (check, error) {
		size, err := inspectLoRA(adapters[i], arch, blocks)
		return check{size: size, err: err}, nil
	})
	for i, a := range adapters {
		entry := &loadedLoRA{info: backend.AdapterInfo{Name: a.Name}}
		size, err := checks[i].size, checks[i].err
		entry.info.Bytes = size
		if err == nil {
			handle, loadErr := llama.AdapterLoraInit(model, a.Path)
			if loadErr == nil {
				entry.handle, entry.info.State = handle, "loaded"
			} else {
				err = fmt.Errorf("llama.cpp rejected the adapter (tensors do not match this model or are unsupported): %v", loadErr)
			}
		}
		if err != nil {
			entry.info.State, entry.info.Error = "failed", err.Error()
		}
		m.adapters[a.Name] = entry
		infos = append(infos, entry.info)
	}
	return infos
}

// closeAdapters releases adapter buffers before the model is freed. llama.cpp
// would free them with the model, but explicit release keeps the ownership
// order obvious.
func (m *llamaModel) closeAdapters() {
	for _, a := range m.adapters {
		if a.handle != 0 {
			llama.AdapterLoraFree(a.handle)
			a.handle = 0
		}
	}
}
