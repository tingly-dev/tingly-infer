package llamacpp

import (
	"fmt"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/generation"
	llamabind "github.com/tingly-dev/tingly-infer/llama"
)

// loadOwnAdapters loads every configured adapter once per model instance. It
// mirrors the yzma loader: the pinned digest and the base-model metadata are
// verified before llama.cpp sees the file, and no failure escapes. A broken
// adapter is recorded and only requests that name it are rejected.
func (m *ownModel) loadOwnAdapters(adapters []backend.LoRA, arch string, blocks uint64) []backend.AdapterInfo {
	m.adapters = make(map[string]*ownAdapter, len(adapters))
	infos := make([]backend.AdapterInfo, 0, len(adapters))
	for _, a := range adapters {
		entry := &ownAdapter{info: backend.AdapterInfo{Name: a.Name}}
		size, err := inspectLoRA(a, arch, blocks)
		entry.info.Bytes = size
		if err == nil {
			handle, loadErr := m.lib.LoadAdapter(m.model, a.Path)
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

// closeOwnAdapters releases adapter buffers before the model is freed.
// llama.cpp would free them with the model, but explicit release keeps the
// ownership order obvious and drops each adapter's reference on the model.
func (m *ownModel) closeOwnAdapters() {
	for _, a := range m.adapters {
		if a.handle != nil {
			a.handle.Free()
			a.handle = nil
		}
	}
	m.adapters = nil
}

// ownAdapter resolves a request's adapter selection. The runtime rejects
// unknown and failed adapters before admission; this keeps the native path
// safe if it is called directly.
func (m *ownModel) ownAdapter(a generation.Adapter) (*llamabind.Adapter, error) {
	if a.Name == "" {
		return nil, nil
	}
	entry := m.adapters[a.Name]
	if entry == nil || entry.handle == nil {
		return nil, fmt.Errorf("%w: LoRA adapter %q is not loaded", contracts.ErrBackend, a.Name)
	}
	return entry.handle, nil
}
