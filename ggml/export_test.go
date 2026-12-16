package ggml

// ResetForTest exposes reset to the external consumer test. It is compiled
// only into test binaries; the public API intentionally cannot clear the
// registry, because doing so would disable the different-build guard.
var ResetForTest = reset
