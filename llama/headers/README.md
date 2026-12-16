# Pinned llama.cpp headers

These are the upstream C headers for llama.cpp **b13171**, copied verbatim so
the generated binding, its manifest and the runtime self-check all refer to a
reviewable source:

| File | Upstream path | SHA-256 |
|---|---|---|
| `llama.h` | `include/llama.h` | `95139e4abb8300c3d2b13b37499a834bf8cf1a3bb00a53b93f133ab48632c8a4` |
| `ggml.h` | `ggml/include/ggml.h` | `2c37ae7e63c6b1db28891fea892d5001d24c27b9bc13dfad8b487f3909b2ba35` |
| `ggml-backend.h` | `ggml/include/ggml-backend.h` | `31879e16308b7894f2156d34d0fb4fbf62e919c11799ebe656e5f9b2d2415052` |
| `mtmd.h` | `tools/mtmd/mtmd.h` | `1dc938cd32f21e38c7c3f0b51ab7a70e5c6e0054590c814eb508bad4c5cc6da8` |
| `mtmd-helper.h` | `tools/mtmd/mtmd-helper.h` | `be910287889be06749c4b836acdac369473661421a15c0120d3cb018197c3d10` |

The same digests are recorded in [`../surface.yaml`](../surface.yaml). If they
disagree, the manifest and the headers were changed independently; regenerate
with `go run ./script/llamagen -update` rather than editing either by hand.

`ggml-backend.h` is needed because the backend device enumeration and
`ggml_backend_load_all_from_path` live there, not in `ggml.h`. The `mtmd_*`
symbols live in `libmtmd`, not `libllama`: `surface.yaml` marks them with
`library: mtmd`, and the generator emits a second symbol table that the package
binds to the `libmtmd` shared library next to the llama library.

## Generator assumptions

The generator reads declarations after stripping comments and preprocessor
lines; it does not evaluate `#if`/`#ifdef` branches, so the selected symbols and
structs must sit in unconditional code (they do in this pin). It models enums,
object-like integer `#define`s, pointer/scalar/array fields, typedefs and
function prototypes. It does not model unions, bitfields, inline
function-pointer struct fields or anonymous nested aggregates; such
declarations are skipped unless selected, in which case generation fails.

llama.cpp is distributed under the MIT license; see [LICENSE](LICENSE) in this
directory and <https://github.com/ggml-org/llama.cpp>. The headers are
unmodified.
