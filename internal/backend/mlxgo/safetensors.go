package mlxgo

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"unsafe"

	"github.com/tingly-dev/tingly-infer/internal/backend/mlxgraph"
	"github.com/tingly-dev/tingly-infer/internal/backend/mlxrt"
)

// store reads tensor data from a model directory's safetensors shards. The
// header index comes from mlxgraph (header only, no data); shard files are
// opened lazily and read at the tensor's byte range.
type store struct {
	dir     string
	tensors map[string]mlxgraph.Tensor
	files   map[string]*os.File
	sizes   map[string]int64
}

func openStore(dir string) (*store, error) {
	tensors, err := mlxgraph.ReadTensors(dir)
	if err != nil {
		return nil, err
	}
	return &store{dir: dir, tensors: tensors, files: map[string]*os.File{}, sizes: map[string]int64{}}, nil
}

// Close closes every opened shard.
func (s *store) Close() {
	for name, f := range s.files {
		f.Close()
		delete(s.files, name)
	}
}

func (s *store) shard(name string) (*os.File, int64, error) {
	if f, ok := s.files[name]; ok {
		return f, s.sizes[name], nil
	}
	path := filepath.Join(s.dir, name)
	f, err := os.Open(path)
	if err != nil {
		return nil, 0, err
	}
	fi, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, 0, err
	}
	s.files[name] = f
	s.sizes[name] = fi.Size()
	return f, fi.Size(), nil
}

// describe returns a tensor's header after checking its shape and dtype.
func (s *store) describe(name string, shape []int, dtypes ...string) (mlxgraph.Tensor, error) {
	t, ok := s.tensors[name]
	if !ok {
		return mlxgraph.Tensor{}, fmt.Errorf("mlxgo: checkpoint lacks %s", name)
	}
	if !slices.Equal(t.Shape, shape) {
		return mlxgraph.Tensor{}, fmt.Errorf("mlxgo: %s is %s%v, want %v", name, t.DType, t.Shape, shape)
	}
	if !slices.Contains(dtypes, t.DType) {
		return mlxgraph.Tensor{}, fmt.Errorf("mlxgo: %s has dtype %s, want one of %v", name, t.DType, dtypes)
	}
	if t.DataStart <= 0 || t.End < t.Begin {
		return mlxgraph.Tensor{}, fmt.Errorf("mlxgo: %s header has no usable data offsets", name)
	}
	return t, nil
}

// array reads one tensor and builds an MLX array. It returns the checkpoint
// dtype so callers can require related tensors to agree.
func (s *store) array(lib *mlxrt.Library, name string, shape []int, dtypes ...string) (*mlxrt.Array, string, error) {
	t, err := s.describe(name, shape, dtypes...)
	if err != nil {
		return nil, "", err
	}
	n, err := elemCount(shape)
	if err != nil {
		return nil, "", fmt.Errorf("mlxgo: %s: %w", name, err)
	}
	f, size, err := s.shard(t.Shard)
	if err != nil {
		return nil, "", fmt.Errorf("mlxgo: %s: %w", name, err)
	}
	off := t.DataStart + t.Begin
	want := t.End - t.Begin
	if off > size || want > size-off {
		return nil, "", fmt.Errorf("mlxgo: %s spans [%d,%d) of %s, which is %d bytes", name, off, off+want, t.Shard, size)
	}
	dims := mlxDims(shape)

	var a *mlxrt.Array
	switch t.DType {
	case "float16":
		v, err := readTyped[uint16](f, off, want, n)
		if err != nil {
			return nil, "", fmt.Errorf("mlxgo: %s: %w", name, err)
		}
		a, err = lib.NewFloat16(v, dims)
		if err != nil {
			return nil, "", fmt.Errorf("mlxgo: %s: %w", name, err)
		}
	case "bfloat16":
		v, err := readTyped[uint16](f, off, want, n)
		if err != nil {
			return nil, "", fmt.Errorf("mlxgo: %s: %w", name, err)
		}
		a, err = lib.NewBFloat16(v, dims)
		if err != nil {
			return nil, "", fmt.Errorf("mlxgo: %s: %w", name, err)
		}
	case "float32":
		v, err := readTyped[float32](f, off, want, n)
		if err != nil {
			return nil, "", fmt.Errorf("mlxgo: %s: %w", name, err)
		}
		a, err = lib.NewFloat32(v, dims)
		if err != nil {
			return nil, "", fmt.Errorf("mlxgo: %s: %w", name, err)
		}
	case "uint32":
		v, err := readTyped[uint32](f, off, want, n)
		if err != nil {
			return nil, "", fmt.Errorf("mlxgo: %s: %w", name, err)
		}
		a, err = lib.NewUint32(v, dims)
		if err != nil {
			return nil, "", fmt.Errorf("mlxgo: %s: %w", name, err)
		}
	default:
		return nil, "", fmt.Errorf("mlxgo: %s has unsupported dtype %s", name, t.DType)
	}
	return a, t.DType, nil
}

func elemCount(shape []int) (int, error) {
	n := 1
	for _, d := range shape {
		if d < 0 {
			return 0, fmt.Errorf("negative dimension in %v", shape)
		}
		n *= d
	}
	return n, nil
}

func mlxDims(shape []int) mlxrt.Dims {
	d := make(mlxrt.Dims, len(shape))
	for i, v := range shape {
		d[i] = int32(v)
	}
	return d
}

// readTyped allocates a typed slice and reads the bytes into it, so the slice
// is correctly aligned for its element type. Safetensors uses little-endian
// data, as do the targets MLX runs on.
func readTyped[T any](f *os.File, off, want int64, n int) ([]T, error) {
	out := make([]T, n)
	var size T
	b := int64(n) * int64(unsafe.Sizeof(size))
	if b != want {
		return nil, fmt.Errorf("%d elements need %d bytes, header range is %d", n, b, want)
	}
	if n == 0 {
		return out, nil
	}
	buf := unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), int(b))
	if _, err := f.ReadAt(buf, off); err != nil {
		return nil, err
	}
	return out, nil
}
