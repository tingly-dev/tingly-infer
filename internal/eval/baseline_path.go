package eval

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

// baselineComponent sanitizes one filename component and never returns an
// empty string (an unknown engine or version becomes "unknown").
func baselineComponent(s string) string {
	out := sanitizeModelRE.ReplaceAllString(strings.TrimSpace(s), "_")
	out = strings.Trim(out, "._-")
	if out == "" {
		return "unknown"
	}
	return out
}

// BaselineEngineKey returns "<engine>-<version>", the compact engine identity
// used in baseline filenames (for example "llama-b13368",
// "llama-b13368" or "sdcpp-master-1247-bb5af6a").
func BaselineEngineKey(fp Fingerprint) string {
	return baselineComponent(fp.Engine) + "-" + baselineComponent(fp.EngineVersion)
}

// BaselineFileName returns the versioned baseline filename for one suite and
// model: "<suite>.<model>.<engine>-<version>.json".
func BaselineFileName(suite, model string, fp Fingerprint) string {
	return fmt.Sprintf("%s.%s.%s.json", baselineComponent(suite), SanitizeName(model), BaselineEngineKey(fp))
}

// HostBaselineFileName returns the host-qualified baseline filename,
// "<suite>.<model>.<engine>-<version>.<host>.json", recorded when the
// unqualified file already holds a baseline from a different host or device
// profile (see BaselineHost).
func HostBaselineFileName(suite, model string, fp Fingerprint) string {
	return fmt.Sprintf("%s.%s.%s.%s.json", baselineComponent(suite), SanitizeName(model), BaselineEngineKey(fp), baselineComponent(BaselineHost(fp)))
}

// BaselineRecordName picks the filename a new baseline is written to under
// dir: the unqualified versioned name, unless that file holds a baseline from
// another host or device profile, which a Metal or CUDA recording must not
// overwrite. Then the host-qualified name is used.
func BaselineRecordName(dir, suite, model string, fp Fingerprint) string {
	name := BaselineFileName(suite, model, fp)
	if BaselineHost(fp) == "" {
		return name
	}
	if _, err := os.Stat(filepath.Join(dir, HostBaselineFileName(suite, model, fp))); err == nil {
		return HostBaselineFileName(suite, model, fp)
	}
	if existing, err := LoadBaseline(filepath.Join(dir, name)); err == nil && CrossHost(existing.Fingerprint, fp) {
		return HostBaselineFileName(suite, model, fp)
	}
	return name
}

// LegacyBaselineFileName returns the unversioned filename used before engine
// versions were part of the baseline name.
func LegacyBaselineFileName(suite, model string) string {
	return fmt.Sprintf("%s.%s.json", baselineComponent(suite), SanitizeName(model))
}

// BaselineResolution describes which committed baseline a run should compare
// against.
type BaselineResolution struct {
	// Path is the resolved baseline file.
	Path string
	// EngineKey is the "<engine>-<version>" recorded by the resolved file.
	EngineKey string
	// Exact is true when the file matches the current engine and version.
	Exact bool
	// Legacy is true when the file uses the old unversioned name.
	Legacy bool
}

// ResolveBaseline finds the baseline for suite and model under dir using the
// default --compare rule. Versioned baselines for the same suite and model are
// ranked, newest first within a rank:
//  1. same engine, version and host (BaselineHost: OS, arch and device
//     profile), including a host-qualified file;
//  2. same engine and host, another version;
//  3. same engine and version on another host;
//  4. same engine, any version or host;
//  5. any engine;
//
// and the legacy unversioned <suite>.<model>.json file comes last.
//
// Exact is true when the engine and version match; callers should print a
// note when they compare against another version so it is never silent, and
// use CrossHost to compare pass rates only against another host.
func ResolveBaseline(dir, suite, model string, fp Fingerprint) (BaselineResolution, error) {
	exactPath := filepath.Join(dir, BaselineFileName(suite, model, fp))
	entries, err := os.ReadDir(dir)
	if err != nil && !os.IsNotExist(err) {
		return BaselineResolution{}, err
	}
	prefix := baselineComponent(suite) + "." + SanitizeName(model) + "."
	type candidate struct {
		path string
		key  string
		date time.Time
		rank int
	}
	wantKey := BaselineEngineKey(fp)
	var candidates []candidate
	exactBroken := false
	for _, entry := range entries {
		name := entry.Name()
		if entry.IsDir() || !strings.HasPrefix(name, prefix) || !strings.HasSuffix(name, ".json") ||
			len(name) <= len(prefix)+len(".json") {
			continue
		}
		m := filepath.Join(dir, name)
		info, err := os.Stat(m)
		if err != nil || !info.Mode().IsRegular() {
			continue
		}
		base, err := LoadBaseline(m)
		if err != nil {
			// A stray or partially written JSON file matching the glob must not
			// hide a valid fallback baseline. The exact file still wins below
			// so its load error is reported rather than silently skipped.
			if m == exactPath {
				exactBroken = true
			}
			continue
		}
		if base.Suite != suite || base.Model != model {
			continue
		}
		key := BaselineEngineKey(base.Fingerprint)
		var date time.Time
		if t, perr := time.Parse(time.RFC3339, base.Date); perr == nil {
			date = t
		}
		sameEngine := base.Fingerprint.Engine == fp.Engine
		sameHost := !CrossHost(base.Fingerprint, fp)
		rank := 5
		switch {
		case sameEngine && key == wantKey && sameHost:
			rank = 1
		case sameEngine && sameHost:
			rank = 2
		case sameEngine && key == wantKey:
			rank = 3
		case sameEngine:
			rank = 4
		}
		candidates = append(candidates, candidate{path: m, key: key, date: date, rank: rank})
	}
	if exactBroken {
		return BaselineResolution{Path: exactPath, EngineKey: wantKey, Exact: true}, nil
	}
	if len(candidates) > 0 {
		sort.SliceStable(candidates, func(i, j int) bool {
			a, b := candidates[i], candidates[j]
			if a.rank != b.rank {
				return a.rank < b.rank
			}
			// Within the exact rank the unqualified file is the canonical one.
			if a.rank == 1 && (a.path == exactPath) != (b.path == exactPath) {
				return a.path == exactPath
			}
			if !a.date.Equal(b.date) {
				return a.date.After(b.date)
			}
			if c := naturalCompare(a.key, b.key); c != 0 {
				return c > 0
			}
			return a.path > b.path
		})
		c := candidates[0]
		return BaselineResolution{Path: c.path, EngineKey: c.key, Exact: c.key == wantKey}, nil
	}

	legacyPath := filepath.Join(dir, LegacyBaselineFileName(suite, model))
	if info, err := os.Stat(legacyPath); err == nil && info.Mode().IsRegular() {
		return BaselineResolution{Path: legacyPath, EngineKey: "legacy", Legacy: true}, nil
	}
	return BaselineResolution{}, fmt.Errorf("baseline: %s: %w", exactPath, os.ErrNotExist)
}

// naturalCompare orders version-bearing strings naturally, so v0.10.0 comes
// after v0.9.0 and b13368 after b999 when dates tie.
func naturalCompare(a, b string) int {
	isDigit := func(c byte) bool { return c >= '0' && c <= '9' }
	ai, bi := 0, 0
	for ai < len(a) && bi < len(b) {
		ac, bc := a[ai], b[bi]
		if isDigit(ac) && isDigit(bc) {
			aj := ai
			for aj < len(a) && isDigit(a[aj]) {
				aj++
			}
			bj := bi
			for bj < len(b) && isDigit(b[bj]) {
				bj++
			}
			an := strings.TrimLeft(a[ai:aj], "0")
			bn := strings.TrimLeft(b[bi:bj], "0")
			if len(an) != len(bn) {
				if len(an) < len(bn) {
					return -1
				}
				return 1
			}
			if an != bn {
				if an < bn {
					return -1
				}
				return 1
			}
			ai, bi = aj, bj
			continue
		}
		if ac != bc {
			if ac < bc {
				return -1
			}
			return 1
		}
		ai++
		bi++
	}
	switch {
	case ai < len(a):
		return 1
	case bi < len(b):
		return -1
	default:
		return 0
	}
}
