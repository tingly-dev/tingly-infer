package chat

// Families and features whose dialects have not landed in this package yet.
// The census skips them; each dialect change removes its entry.
var (
	pendingFamilies = map[string]bool{"harmony": true, "flint": true, "inkling2": true}
	pendingTools    = true
)
