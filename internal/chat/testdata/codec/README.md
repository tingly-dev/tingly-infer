# Codec census goldens

These files are the equivalence oracle for `internal/chat`. They were
recorded by the codec census of
[github.com/townsendmerino/goinfer](https://github.com/townsendmerino/goinfer)
v0.27.0 (`chat/testdata/codec`, MIT License, Copyright (c) 2026 Francis
Townsend-Merino), the chat package Infer used before `internal/chat`.

- `sources/*.json.gz`: one file per template source (a family constructor,
  a tracked chat template, a tracked tokenizer or a local model). Each records
  the source's chat template and vocabulary probes, the family `Detect`
  chose, and per variant (thinking mode, tool format, reasoning effort) the
  stops, tool-call opener, reasoning markers, the rendered segments of a fixed
  set of conversations and the split of a fixed set of replies.
- `tool_call_parse.json`: what each family's tool-call parser reads from a
  fixed set of model outputs, with and without the declared tools.

`census_test.go` replays every record through `internal/chat` and requires
the same result. Image cases (which depend on multimodal block builders) and
token ids (which need the tokenizers) are not replayed; lenient (fenced) parse
rows are skipped because Infer does not enable lenient parsing.

When a deliberate change alters a render, update the affected record and say
why in the commit; do not re-record wholesale.

`../inkling2_chat_goldens.json` holds Inkling 2 renders pinned against the
checkpoint template; it also comes from goinfer v0.27.0 (`chat/testdata`, MIT
License) and is replayed by `inkling2_test.go`.
