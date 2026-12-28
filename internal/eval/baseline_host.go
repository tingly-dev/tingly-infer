package eval

import (
	"fmt"
	"strings"
)

// BaselineHost identifies where a run computed its outputs as
// "<os>-<arch>-<profile>", for example linux-amd64-cpu or
// darwin-arm64-metal. The profile comes from the fingerprint config and
// defaults to cpu, which every run without a GPU runtime uses. It returns ""
// when the fingerprint does not record its OS.
func BaselineHost(fp Fingerprint) string {
	osArch := strings.TrimSpace(fp.OS)
	if osArch == "" {
		return ""
	}
	return baselineComponent(strings.ReplaceAll(osArch, "/", "-")) + "-" + fingerprintProfile(fp)
}

func fingerprintProfile(fp Fingerprint) string {
	if p, ok := fp.Config["profile"].(string); ok && strings.TrimSpace(p) != "" {
		return baselineComponent(p)
	}
	return "cpu"
}

// CrossHost reports whether base and cur ran on different hosts or device
// profiles (OS, architecture or cpu/metal/cuda/amd). Outputs from different
// hardware legitimately differ, so a comparison should then gate on pass rate
// and hard checks only. A baseline without an OS is not treated as cross-host.
func CrossHost(base, cur Fingerprint) bool {
	b, c := BaselineHost(base), BaselineHost(cur)
	return b != "" && c != "" && b != c
}

// crossHostNote is the single line that replaces per-field host warnings.
func crossHostNote(base, cur Fingerprint) string {
	label := func(fp Fingerprint) string { return strings.TrimSpace(fp.OS) + " " + fingerprintProfile(fp) }
	return fmt.Sprintf("baseline from a different host/engine (%s vs %s); output diffs expected, pass rate compared only", label(base), label(cur))
}

// hostField reports whether a fingerprint field describes the machine rather
// than the model or engine, so its mismatch is implied by a cross-host note.
func hostField(name string) bool {
	switch name {
	case "os", "os_version", "arch", "go_version", "config.library", "config.profile":
		return true
	}
	return strings.HasPrefix(name, "hardware.")
}

// IgnoreOutputs turns a comparison into a pass-rate-only one: output digest
// changes are expected across hosts and are no longer reported. Breaches
// (pass count and hard checks) are unaffected.
func (c *Comparison) IgnoreOutputs() {
	c.PassRateOnly = true
	c.OutputChanges = 0
	for i := range c.Cases {
		c.Cases[i].OutputChanged = false
	}
}
