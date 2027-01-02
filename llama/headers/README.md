# Pinned llama.cpp headers

These are the upstream C headers for llama.cpp **b13865**, copied verbatim so
the generated binding, its manifest and the runtime self-check all refer to a
reviewable source:

| File | Upstream path | SHA-256 |
|---|---|---|
| `llama.h` | `include/llama.h` | `5709e3079e193accfc386c84cd7b0955aab0aa24278c50ef276efc4c33172191` |
| `ggml.h` | `ggml/include/ggml.h` | `08e576b8622d7b44f1c790ff0b64caa986c557e977c350a9e9df999ecd1ac159` |
| `ggml-backend.h` | `ggml/include/ggml-backend.h` | `9c6ae50c00c698b4433166dc2e938863c84245a57ab2db4c99601466d8b80482` |
| `mtmd.h` | `tools/mtmd/mtmd.h` | `63a128f49db876604ddad2ddf74dcbba260635a0d4fe9fb45e9d65ee83014e24` |
| `mtmd-helper.h` | `tools/mtmd/mtmd-helper.h` | `470f495cd4e9e4202745517bcd8c659b89c780bbe387ac3893e30e73ad7415ef` |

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
