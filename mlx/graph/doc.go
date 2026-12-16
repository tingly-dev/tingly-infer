// Package graph reads the graph store written by script/mlxexport or another
// exporter: a manifest.json plus exported MLX step graphs (.mlxfn) that hold
// no weights. It matches a model directory (config.json and safetensors
// headers) to a graph and verifies file digests.
//
// It is pure Go and works with CGO_ENABLED=0. It does not load MLX: the
// caller runs the graph file through the mlx binding (mlx-c via purego) or
// any other MLX runtime.
//
// # Basic use
//
//	m, err := graph.Load("/models/graphs")
//	if err != nil {
//		return err
//	}
//	g, err := m.Find("/models/Qwen2.5-0.5B-Instruct-4bit", graph.Runtime{MLX: "0.32.5", Device: "gpu"})
//	if err != nil {
//		return err // errors.Is(err, graph.ErrNoGraph) when nothing fits
//	}
//	_ = g
//
// # Untrusted input
//
// A manifest, config.json and safetensors headers come from a model
// directory, so they are read as untrusted input: every file has a byte
// ceiling, a graph path may not escape the store, and graph, layer,
// parameter, file and match counts have hard limits. A digest mismatch or a
// config/header that disagrees with the recorded signature fails with the
// field, key or digest that did not match.
package graph
