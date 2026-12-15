package mlxgo

import (
	"fmt"

	"github.com/tingly-dev/tingly-infer/internal/backend/mlxrt"
)

// kvStep is mlx-lm's KVCache.step: capacity grows in blocks of this many
// tokens, so a prefill and the first few decode steps do not reallocate.
const kvStep = 256

// kvCache is one layer's key/value cache. keys and values are fixed-capacity
// buffers of shape [1, kvHeads, capacity, headDim]; offset is the number of
// valid positions. MLX arrays are immutable, so an update builds a new array
// (mlx-lm writes in place); a growth copies the valid prefix into a larger
// zero buffer first.
type kvCache struct {
	keys, values *mlxrt.Array
	capacity     int
	offset       int
}

func (c *kvCache) reset() {
	if c.keys != nil {
		c.keys.Release()
	}
	if c.values != nil {
		c.values.Release()
	}
	c.keys, c.values = nil, nil
	c.capacity, c.offset = 0, 0
}

// update writes k and v at the current offset and returns views of the valid
// key/value range, [1, kvHeads, offset+L, headDim]. The caller releases the
// returned views (the cache keeps its own buffers).
func (c *kvCache) update(g *graph, k, v *mlxrt.Array) (*mlxrt.Array, *mlxrt.Array, error) {
	ks, err := k.Shape()
	if err != nil {
		return nil, nil, err
	}
	if len(ks) != 4 || ks[0] != 1 || ks[3] <= 0 {
		return nil, nil, fmt.Errorf("mlxgo: kv: key shape %s, want [1, heads, L, dim]", ks)
	}
	vs, err := v.Shape()
	if err != nil {
		return nil, nil, err
	}
	if len(vs) != 4 || vs[0] != ks[0] || vs[1] != ks[1] || vs[2] != ks[2] {
		return nil, nil, fmt.Errorf("mlxgo: kv: value shape %s does not match key shape %s", vs, ks)
	}
	heads, L, kdim := int(ks[1]), int(ks[2]), int(ks[3])
	vdim := int(vs[3])
	kd, err := k.Dtype()
	if err != nil {
		return nil, nil, err
	}
	vd, err := v.Dtype()
	if err != nil {
		return nil, nil, err
	}

	prev := c.offset
	used := prev + L
	if c.keys == nil || used > c.capacity {
		cap := (used + kvStep - 1) / kvStep * kvStep
		nk, err := g.lib.Zeros(g.s, mlxrt.Dims{1, int32(heads), int32(cap), int32(kdim)}, kd)
		if err != nil {
			return nil, nil, err
		}
		nv, err := g.lib.Zeros(g.s, mlxrt.Dims{1, int32(heads), int32(cap), int32(vdim)}, vd)
		if err != nil {
			nk.Release()
			return nil, nil, err
		}
		if c.keys != nil {
			if prev > 0 {
				if nk, err = g.copyPrefix(nk, c.keys, heads, prev, kdim); err != nil {
					nk.Release()
					nv.Release()
					return nil, nil, err
				}
				if nv, err = g.copyPrefix(nv, c.values, heads, prev, vdim); err != nil {
					nk.Release()
					nv.Release()
					return nil, nil, err
				}
			}
			c.keys.Release()
			c.values.Release()
		}
		c.keys, c.values, c.capacity = nk, nv, cap
	}

	if c.keys, err = g.writeRange(c.keys, k, heads, prev, L, kdim); err != nil {
		return nil, nil, err
	}
	if c.values, err = g.writeRange(c.values, v, heads, prev, L, vdim); err != nil {
		return nil, nil, err
	}
	c.offset = used
	kv, err := g.viewRange(c.keys, heads, 0, c.offset, kdim)
	if err != nil {
		return nil, nil, err
	}
	vv, err := g.viewRange(c.values, heads, 0, c.offset, vdim)
	if err != nil {
		kv.Release()
		return nil, nil, err
	}
	return kv, vv, nil
}

// copyPrefix copies src[..., :n, :] into the head of dst and returns the new
// dst. src is a view owned by the cache; dst is released on success.
func (g *graph) copyPrefix(dst, src *mlxrt.Array, heads, n, dim int) (*mlxrt.Array, error) {
	start := mlxrt.Dims{0, 0, 0, 0}
	stop := mlxrt.Dims{1, int32(heads), int32(n), int32(dim)}
	view, err := src.Slice(g.s, start, stop, unitStride(4))
	if err != nil {
		return nil, err
	}
	defer view.Release()
	out, err := dst.SliceUpdate(g.s, view, start, stop, unitStride(4))
	if err != nil {
		return nil, err
	}
	dst.Release()
	return out, nil
}

// writeRange returns a copy of dst with src written at rows [at, at+n), and
// releases dst on success. MLX arrays are immutable, so the caller must replace
// its buffer with the result.
func (g *graph) writeRange(dst, src *mlxrt.Array, heads, at, n, dim int) (*mlxrt.Array, error) {
	start := mlxrt.Dims{0, 0, int32(at), 0}
	stop := mlxrt.Dims{1, int32(heads), int32(at + n), int32(dim)}
	out, err := dst.SliceUpdate(g.s, src, start, stop, unitStride(4))
	if err != nil {
		return nil, err
	}
	dst.Release()
	return out, nil
}

func (g *graph) viewRange(a *mlxrt.Array, heads, from, to, dim int) (*mlxrt.Array, error) {
	start := mlxrt.Dims{0, 0, int32(from), 0}
	stop := mlxrt.Dims{1, int32(heads), int32(to), int32(dim)}
	return a.Slice(g.s, start, stop, unitStride(4))
}

// unitStride returns n ones, the stride vector the slice ops require.
func unitStride(n int) mlxrt.Dims {
	d := make(mlxrt.Dims, n)
	for i := range d {
		d[i] = 1
	}
	return d
}
