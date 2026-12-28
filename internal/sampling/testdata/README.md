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
