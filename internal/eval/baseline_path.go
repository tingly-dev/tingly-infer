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
// "goinfer-cpu-v0.27.0" or "sdcpp-master-1247-bb5af6a").
func BaselineEngineKey(fp Fingerprint) string {
	return baselineComponent(fp.Engine) + "-" + baselineComponent(fp.EngineVersion)
}

// BaselineFileName returns the versioned baseline filename for one suite and
// model: "<suite>.<model>.<engine>-<version>.json".
func BaselineFileName(suite, model string, fp Fingerprint) string {
	return fmt.Sprintf("%s.%s.%s.json", baselineComponent(suite), SanitizeName(model), BaselineEngineKey(fp))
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
// default --compare rule:
//  1. the exact versioned file for the current engine and version;
//  2. otherwise the most recently recorded versioned baseline for the same
//     suite and model, preferring the same engine;
//  3. otherwise the legacy unversioned <suite>.<model>.json file.
//
// Exact is true only for the first case; callers should print a note when they
// compare against a fallback so a different engine version is never silent.
func ResolveBaseline(dir, suite, model string, fp Fingerprint) (BaselineResolution, error) {
	exactPath := filepath.Join(dir, BaselineFileName(suite, model, fp))
	if info, err := os.Stat(exactPath); err == nil && info.Mode().IsRegular() {
		return BaselineResolution{Path: exactPath, EngineKey: BaselineEngineKey(fp), Exact: true}, nil
	}

	entries, err := os.ReadDir(dir)
	if err != nil && !os.IsNotExist(err) {
		return BaselineResolution{}, err
	}
	prefix := baselineComponent(suite) + "." + SanitizeName(model) + "."
	type candidate struct {
		path string
		key  string
		date time.Time
	}
	var sameEngine, anyEngine []candidate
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
			// hide a valid fallback baseline.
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
		c := candidate{path: m, key: key, date: date}
		anyEngine = append(anyEngine, c)
		if base.Fingerprint.Engine == fp.Engine {
			sameEngine = append(sameEngine, c)
		}
	}
	pickNewest := func(list []candidate) (candidate, bool) {
		if len(list) == 0 {
			return candidate{}, false
		}
		sort.SliceStable(list, func(i, j int) bool {
			if !list[i].date.Equal(list[j].date) {
				return list[i].date.After(list[j].date)
			}
			if c := naturalCompare(list[i].key, list[j].key); c != 0 {
				return c > 0
			}
			return list[i].path > list[j].path
		})
		return list[0], true
	}
	if c, ok := pickNewest(sameEngine); ok {
		return BaselineResolution{Path: c.path, EngineKey: c.key}, nil
	}
	if c, ok := pickNewest(anyEngine); ok {
		return BaselineResolution{Path: c.path, EngineKey: c.key}, nil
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
