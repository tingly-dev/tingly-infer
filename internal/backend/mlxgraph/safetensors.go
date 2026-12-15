package mlxgraph

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
)

// Tensor is one safetensors header entry with the dtype in MLX spelling.
type Tensor struct {
	Shard string
	DType string
	Shape []int
}

var stDTypes = map[string]string{
	"F64": "float64", "F32": "float32", "F16": "float16", "BF16": "bfloat16",
	"I64": "int64", "I32": "int32", "I16": "int16", "I8": "int8",
	"U64": "uint64", "U32": "uint32", "U16": "uint16", "U8": "uint8",
	"BOOL": "bool",
}

// maxHeader bounds the JSON header; real ones are well under 1 MB.
const maxHeader = 100 << 20

// maxTensors bounds the entries read across every shard of one model
// directory. The largest shipping MoE checkpoints have ~4x10^4 tensors
// (Qwen3-235B is ~38k); 10^6 is far above any real checkpoint and still
// rejects an absurd header before the map grows without bound.
const maxTensors = 1_000_000

// Shards lists the model*.safetensors files of a model directory, the same
// pattern mlx-lm loads.
func Shards(modelDir string) ([]string, error) {
	files, err := filepath.Glob(filepath.Join(modelDir, "model*.safetensors"))
	if err != nil {
		return nil, err
	}
	if len(files) == 0 {
		return nil, fmt.Errorf("%s: no model*.safetensors", modelDir)
	}
	sort.Strings(files)
	return files, nil
}

// ReadTensors reads the headers of every shard without touching tensor data.
func ReadTensors(modelDir string) (map[string]Tensor, error) {
	files, err := Shards(modelDir)
	if err != nil {
		return nil, err
	}
	out := map[string]Tensor{}
	for _, f := range files {
		if err := readHeader(f, out); err != nil {
			return nil, err
		}
	}
	return out, nil
}

func readHeader(path string, out map[string]Tensor) error {
	r, err := os.Open(path)
	if err != nil {
		return err
	}
	defer r.Close()
	var n uint64
	if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	if n > maxHeader {
		return fmt.Errorf("%s: header of %d bytes", path, n)
	}
	b := make([]byte, n)
	if _, err := io.ReadFull(r, b); err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	var hdr map[string]json.RawMessage
	if err := json.Unmarshal(b, &hdr); err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	shard := filepath.Base(path)
	for name, raw := range hdr {
		if name == "__metadata__" {
			continue
		}
		var e struct {
			DType string `json:"dtype"`
			Shape []int  `json:"shape"`
		}
		if err := json.Unmarshal(raw, &e); err != nil {
			return fmt.Errorf("%s: %s: %w", path, name, err)
		}
		dt, ok := stDTypes[e.DType]
		if !ok {
			// Kept verbatim: only a graph parameter with it is an error,
			// and MatchParams reports that as a dtype mismatch.
			dt = "safetensors:" + e.DType
		}
		if prev, dup := out[name]; dup {
			return fmt.Errorf("%s: %s also in %s", path, name, prev.Shard)
		}
		if len(out) >= maxTensors {
			return fmt.Errorf("%s: more than %d tensors", path, maxTensors)
		}
		if e.Shape == nil {
			e.Shape = []int{}
		}
		out[name] = Tensor{Shard: shard, DType: dt, Shape: e.Shape}
	}
	return nil
}
