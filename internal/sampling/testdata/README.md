# Sampling testdata

`goinfer_streams.json` is the recorded equivalence oracle for this package.
It was produced from GoInfer v0.27.0's `decoder` sampler (MIT, Copyright (c)
2026 Francis Townsend-Merino), the implementation `internal/sampling`
replaced, just before the module was dropped from `go.mod` (workstream G of
[the GoInfer retirement](../../../.design/goinfer-retirement.md)):

- `streams`: for every stream in `streamCases` (config, vocabulary size, row
  kind, seed), a SHA-256 over each step's token id, logprob, top alternatives
  (bit for bit) and error flag;
- `nan`: the token chosen for each malformed NaN row, per config.

The recorder needed GoInfer, so it is gone with the dependency; its source is
in the history of the PR that added this file. A deliberate change to what a
seed draws must say so and replace the affected hashes, recomputed with
`runStream`.

The recording was made on linux/amd64 with FMA, where `math.Exp` runs Go's
FMA assembly. Since the darwin/arm64 validation found `math.Exp`/`math.Log`
differ in the last bits between amd64 and arm64 (separate assembly, and FMA
fusion of the pure-Go code), the sampler uses `portable.go` instead:
bit-identical to the recording host's `math.Exp`, `math.Log` and `math.Log1p`
and the same on every GOARCH. The hashes did not change; check another
architecture with `GOARCH=arm64 go test -c` and run the binary under
`qemu-aarch64`.
