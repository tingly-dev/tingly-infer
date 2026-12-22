// Package protocol owns the wire types, request parsing and response encoding
// of the OpenAI-compatible surface. It is transport agnostic: it never imports
// net/http, a runtime or a backend, and its exported API uses only types
// declared here plus the standard library. A host such as Tingly Box can
// therefore reuse the parsing and SSE encoding without the HTTP server in
// internal/server, and a different transport can replace that server without
// reimplementing the request rules.
//
// The package deliberately has no policy: admission, model lookup, identity,
// authentication, timers and runtime error mapping stay in the caller. Parsers
// enforce what belongs to the wire shape: unknown-field rejection, the request
// body budget, content-part forms and defaulted request fields. Media policy is
// not applied here: per-request image and audio counts and decoded sizes are
// host/runtime rules (internal/media in this repository), so a reusable caller
// must run them too.
//
// This is the OpenAI-compatible protocol. Anthropic Messages parsing is future
// work and belongs here when it lands, so a gateway can share it as well.
//
// Import rules, enforced by TestImportBoundary:
//
//   - standard library only: no net/http and no internal package of this module;
//   - exported signatures use only package types and standard-library types.
package protocol
