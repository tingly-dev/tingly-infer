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
	// DataStart is the file offset of the tensor data section (8 + header
	// length), Begin and End are the safetensors data_offsets within it. A
	// loader reads [DataStart+Begin, DataStart+End). Begin/End are zero for a
	// header that did not carry data_offsets (test fixtures built by hand).
	DataStart int64
	Begin     int64
	End       int64
}

var stDTypes = map[string]string{
	"F64": "float64", "F32": "float32", "F16": "float16", "BF16": "bfloat16",
	"I64": "int64", "I32": "int32", "I16": "int16", "I8": "int8",
	"U64": "uint64", "U32": "uint32", "U16": "uint16", "U8": "uint8",
	"BOOL": "bool",
}

// maxHeader bounds the JSON header; real ones are well under 1 MB.
const maxHeader = 100 << 20

// maxShards bounds the number of model*.safetensors files read from one model
// directory. Real checkpoints use a few dozen shards; 4096 rejects a directory
// of tiny shards before every one is opened.
const maxShards = 4096

// maxTensors bounds the entries kept across every shard of one model
// directory. The largest shipping MoE checkpoints have ~4x10^4 tensors; 2x10^5
// is ~5x above any real checkpoint and still rejects an absurd header while
// its entries are streamed, before the map grows without bound.
const maxTensors = 200_000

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
	if len(files) > maxShards {
		return nil, fmt.Errorf("%s: %d safetensors shards, limit %d", modelDir, len(files), maxShards)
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
	// Stream the header object: a header with millions of tiny entries must
	// hit maxTensors without first materializing every key and value.
	dec := json.NewDecoder(io.LimitReader(r, int64(n)))
	tok, err := dec.Token()
	if err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	if tok != json.Delim('{') {
		return fmt.Errorf("%s: header is not a JSON object", path)
	}
	shard := filepath.Base(path)
	for dec.More() {
		tok, err := dec.Token()
		if err != nil {
			return fmt.Errorf("%s: %w", path, err)
		}
		name, ok := tok.(string)
		if !ok {
			return fmt.Errorf("%s: header key is not a string", path)
		}
		var e struct {
			DType       string  `json:"dtype"`
			Shape       []int   `json:"shape"`
			DataOffsets []int64 `json:"data_offsets"`
		}
		if err := dec.Decode(&e); err != nil {
			return fmt.Errorf("%s: %s: %w", path, name, err)
		}
		if name == "__metadata__" {
			continue
		}
		dt, ok := stDTypes[e.DType]
		if !ok {
			// Kept verbatim: only a graph parameter with it is an error,
			// and MatchParams reports that as a dtype mismatch.
			dt = "safetensors:" + e.DType
		}
		if prev, dup := out[name]; dup {
			if prev.Shard == shard {
				return fmt.Errorf("%s: duplicate tensor %s", path, name)
			}
			return fmt.Errorf("%s: %s also in %s", path, name, prev.Shard)
		}
		if len(out) >= maxTensors {
			return fmt.Errorf("%s: more than %d tensors", path, maxTensors)
		}
		if e.Shape == nil {
			e.Shape = []int{}
		}
		t := Tensor{Shard: shard, DType: dt, Shape: e.Shape, DataStart: int64(8 + n)}
		if len(e.DataOffsets) == 2 {
			begin, end := e.DataOffsets[0], e.DataOffsets[1]
			if begin < 0 || end < begin {
				return fmt.Errorf("%s: %s: invalid data_offsets %v", path, name, e.DataOffsets)
			}
			t.Begin, t.End = begin, end
		} else if len(e.DataOffsets) != 0 {
			return fmt.Errorf("%s: %s: data_offsets has %d entries, want 2", path, name, len(e.DataOffsets))
		}
		out[name] = t
	}
	if _, err := dec.Token(); err != nil { // closing '}'
		return fmt.Errorf("%s: %w", path, err)
	}
	if _, err := dec.Token(); err != io.EOF {
		return fmt.Errorf("%s: trailing data in header", path)
	}
	return nil
}
