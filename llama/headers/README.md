# Pinned llama.cpp headers

These are the upstream C headers for llama.cpp **b13368**, copied verbatim so
the generated binding, its manifest and the runtime self-check all refer to a
reviewable source:

| File | Upstream path | SHA-256 |
|---|---|---|
| `llama.h` | `include/llama.h` | `e2659bfcc2b84af14beba0839be386cac364756e106273a0390de6c27d84c9b8` |
| `ggml.h` | `ggml/include/ggml.h` | `f885ea05c6da8c85586a59a9754b92e8fc606d7fa7fd7686311e1380cbf4cac7` |
| `ggml-backend.h` | `ggml/include/ggml-backend.h` | `b0068c964884b3dbbb39f9101dfaca0a1397cca78c993794b959462c9d5ac73a` |
| `mtmd.h` | `tools/mtmd/mtmd.h` | `2577e89a2f939bc0691ce7d153a059b74455dece416b324bdadc0544ca962f24` |
| `mtmd-helper.h` | `tools/mtmd/mtmd-helper.h` | `91a82a1468e3c28daa5c1d4e77d7ba0564bd09eb121e9f380ce97a63b009f6c3` |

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
