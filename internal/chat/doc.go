// Package chat renders a conversation into the prompt a model family's chat
// template expects and reads a reply back into reasoning, answer text and tool
// calls. Each recognised family has a small Go renderer that writes the
// template's output as tagged segments: structural markers are Special (they
// tokenize with the added-token trie) and everything else, trusted structure
// and untrusted content alike, is plain text, so a marker a user types cannot
// become a control token.
//
// Detect picks the family from the checkpoint's chat-template string, or from
// its special tokens when it ships none. An unrecognised template is
// ErrUnknownTemplate; internal/template then runs the checkpoint's own Jinja
// program instead.
//
// The renderers, parsers and reply splitters reproduce the behaviour of the
// chat package of github.com/townsendmerino/goinfer v0.27.0 (MIT License,
// Copyright (c) 2026 Francis Townsend-Merino), which Infer used before this
// package. The logic is ported and restructured for Infer; the codec census
// goldens under testdata/codec come from the same project and are the
// equivalence oracle (see testdata/codec/README.md and THIRD_PARTY_NOTICES.md).
package chat
