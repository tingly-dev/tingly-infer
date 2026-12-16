package main

import "fmt"

// The release pipeline overrides these with
// -ldflags "-X main.version=... -X main.commit=... -X main.date=...".
// A plain go build keeps the development defaults, which still make
// `tingly-infer --version` useful for support reports.
var (
	version = "dev"
	commit  = "unknown"
	date    = "unknown"
)

// versionString is the single line printed by --version.
func versionString() string {
	return fmt.Sprintf("tingly-infer %s (commit %s, built %s)", version, commit, date)
}
