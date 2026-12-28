# Grammar testdata

`goinfer_grammar.json` is the recorded equivalence oracle against GoInfer
v0.27.0's `constrain` package (MIT, Copyright (c) 2026 Francis
Townsend-Merino), the implementation this package replaced. It was recorded
just before the module was dropped from `go.mod` (workstream G of
[the GoInfer retirement](../../../.design/goinfer-retirement.md)):

- `schemas`: the corpus — the `json` and `tools` eval suites, GoInfer's own
  fixtures (`schema_pin.json`, `pydantic/*.json`, `opencode-ken-tools.json`
  from `constrain/testdata`) and hand-written shapes — each with whether
  GoInfer compiled it, whether only leniently (tool parameters with dropped
  keywords), and up to 20 whitespace-free documents its grammar generated;
- `object_sets` / `object_walks`: 200 random walks of GoInfer's json_object
  grammar with the ASCII next-byte set and end flag before every byte and
  after the last.

The recorder needed GoInfer, so it is gone with the dependency; its source is
in the history of the PR that added this file. The schemas are stored inline,
so later edits to the eval suites do not change this corpus.
