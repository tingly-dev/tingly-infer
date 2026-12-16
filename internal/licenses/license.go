package licenses

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

// License is the licence material read from one linked module's source tree.
// Body is the upstream file verbatim (line endings normalised); Type is the
// detected licence name, or empty when the text is not one we recognise.
type License struct {
	// File is the base name of the licence file that Body came from.
	File string
	// Type is one of the Type* constants, or "" for a custom text.
	Type string
	// Body is the complete licence text.
	Body string
	// Copyright holds the copyright line(s) found in the licence file, or in
	// the NOTICE when the licence file has none. It is what varies per module
	// within one licence type, so it is rendered in the table, not deduped.
	Copyright []string
	// Notice is the verbatim upstream NOTICE file, when the module has one.
	Notice string
	// NoticeFile is the base name of that NOTICE file.
	NoticeFile string
}

// Recognised licence types. Detection is content based; a text that does not
// match one of these signatures is kept whole as a custom entry rather than
// being forced into a type.
const (
	TypeMIT       = "MIT"
	TypeApache    = "Apache-2.0"
	TypeBSD2      = "BSD-2-Clause"
	TypeBSD3      = "BSD-3-Clause"
	TypeMITApache = "MIT AND Apache-2.0"

	// TypeCustom is the display label for an unrecognised licence body.
	TypeCustom = "Custom licence text"

	// hugeLicenseBytes is when a single body is large enough that the generated
	// file says so. The body is still reproduced in full; nothing is truncated.
	hugeLicenseBytes = 64 << 10
)

// licenseFileNames are the upstream files a module may keep its licence in,
// in preference order. Matching is case-insensitive because module archives
// are not consistent about the spelling.
var licenseFileNames = []string{
	"LICENSE", "LICENSE.txt", "LICENSE.md",
	"LICENCE", "LICENCE.txt",
	"COPYING", "COPYING.txt", "COPYING.md",
	"UNLICENSE",
}

var noticeFileNames = []string{"NOTICE", "NOTICE.txt", "NOTICE.md"}

var (
	// A copyright statement starts with "Copyright" and a year or (c)/©. The
	// year requirement keeps prose such as "copyright notice", "COPYRIGHT
	// HOLDERS" and the Apache appendix placeholder from being read as
	// attribution.
	copyrightRE  = regexp.MustCompile(`(?i)^\s*(?:[#;/*]+\s*)?Copyright\s+(?:\(c\)|©|\d{4})`)
	allRightsRE  = regexp.MustCompile(`(?i)^\s*(?:[#;/*]+\s*)?All rights reserved\.?\s*$`)
	titleRE      = regexp.MustCompile(`(?i)^(?:[#*=~-]+\s*)?(?:the\s+)?(?:mit|bsd(?:\s+\d-clause)?|apache(?:-2\.0)?)\s+licen[cs]e(?:\s*\(mit\))?\s*(?:[#*=~-]+)?$`)
	pointerURLRE = regexp.MustCompile(`^<{0,1}https?://\S+>{0,1}$`)
)

// knownTypes are the values notices data may declare for a recognised licence.
var knownTypes = map[string]bool{
	TypeMIT: true, TypeApache: true, TypeBSD2: true, TypeBSD3: true, TypeMITApache: true,
}

// classify recognises the common licence bodies from their own wording. It
// deliberately requires both the grant and the disclaimer for MIT, and the
// Apache terms or the standard Apache notice for Apache-2.0. A body that mixes
// licence families (other than the MIT+Apache combination this project uses) or
// carries a family we do not model is kept whole as a custom text: silently
// reporting one family would drop the other clauses.
func classify(body string) string {
	low := strings.ToLower(body)
	mit := strings.Contains(low, "permission is hereby granted, free of charge") &&
		strings.Contains(low, `the software is provided "as is"`)
	apache := strings.Contains(low, "terms and conditions for use, reproduction, and distribution") ||
		strings.Contains(low, "licensed under the apache license, version 2.0")
	bsd := strings.Contains(low, "redistribution and use in source and binary forms")
	other := hasAny(low,
		"gnu general public license",
		"mozilla public license",
		"eclipse public license",
		"permission to use, copy, modify, and/or distribute this software",
		"this is free and unencumbered software released into the public domain",
	)
	families := 0
	for _, hit := range []bool{mit, apache, bsd} {
		if hit {
			families++
		}
	}
	if other || families > 1 {
		if mit && apache && !bsd && !other {
			return TypeMITApache
		}
		return ""
	}
	switch {
	case mit:
		return TypeMIT
	case apache:
		return TypeApache
	case bsd:
		if strings.Contains(low, "neither the name of") {
			return TypeBSD3
		}
		return TypeBSD2
	}
	return ""
}

func hasAny(text string, needles ...string) bool {
	for _, needle := range needles {
		if strings.Contains(text, needle) {
			return true
		}
	}
	return false
}

// isCopyrightLine reports whether a line states a concrete copyright. The
// placeholder lines in the Apache appendix ("Copyright [yyyy] ...") are not
// attribution and must not be mistaken for one.
func isCopyrightLine(line string) bool {
	if !copyrightRE.MatchString(line) {
		return false
	}
	low := strings.ToLower(line)
	return !strings.Contains(low, "yyyy") &&
		!strings.Contains(low, "name of copyright owner") &&
		!strings.Contains(low, "[name of copyright owner]")
}

// copyrightLines returns the per-module copyright statements in a licence or
// notice text, including an "All rights reserved." line that belongs to the
// statement directly above it.
func copyrightLines(body string) []string {
	lines := strings.Split(normaliseText(body), "\n")
	var out []string
	for i, line := range lines {
		trimmed := strings.TrimSpace(strings.TrimLeft(strings.TrimSpace(line), "#;/* "))
		if !isCopyrightLine(line) {
			continue
		}
		out = append(out, trimmed)
		if i+1 < len(lines) {
			next := strings.TrimSpace(strings.TrimLeft(strings.TrimSpace(lines[i+1]), "#;/* "))
			if allRightsRE.MatchString(next) {
				out = append(out, next)
			}
		}
	}
	return out
}

// normalisedBody condenses a licence body to the part that carries its terms:
// copyright lines, title lines and lone URLs are dropped, whitespace is
// collapsed and the text is lowercased. The result is the dedup key, so two
// copies of the same terms still hash equal when their wording wrappers differ.
func normalisedBody(body string) string {
	var parts []string
	for _, line := range strings.Split(normaliseText(body), "\n") {
		trimmed := strings.TrimSpace(line)
		switch {
		case trimmed == "":
			continue
		case isCopyrightLine(trimmed), allRightsRE.MatchString(trimmed):
			continue
		case titleRE.MatchString(trimmed), pointerURLRE.MatchString(trimmed):
			continue
		}
		parts = append(parts, strings.ToLower(strings.Join(strings.Fields(trimmed), " ")))
	}
	return strings.Join(parts, " ")
}

// hash is the normalised-text hash used to give an unrecognised body its own
// appendix entry.
func (l License) hash() string {
	sum := sha256.Sum256([]byte(normalisedBody(l.Body)))
	return hex.EncodeToString(sum[:])
}

// displayBody is what the appendix reproduces. A recognised single-licence text
// is shown without the per-module copyright line (it is in the table) but is
// otherwise verbatim, URLs included; a custom or combined text is shown whole,
// because its structure carries meaning.
func (l License) displayBody() string {
	if l.Type == "" || l.Type == TypeMITApache {
		return normaliseText(l.Body)
	}
	var kept []string
	for _, line := range strings.Split(normaliseText(l.Body), "\n") {
		trimmed := strings.TrimSpace(line)
		if isCopyrightLine(trimmed) || allRightsRE.MatchString(trimmed) {
			continue
		}
		kept = append(kept, strings.TrimRight(line, " \t"))
	}
	for len(kept) > 0 && strings.TrimSpace(kept[0]) == "" {
		kept = kept[1:]
	}
	for len(kept) > 0 && strings.TrimSpace(kept[len(kept)-1]) == "" {
		kept = kept[:len(kept)-1]
	}
	if len(kept) == 0 {
		return ""
	}
	return strings.Join(kept, "\n") + "\n"
}

// displayType is the licence label used in the table and appendix heading.
func (l License) displayType() string {
	if l.Type == "" {
		return TypeCustom
	}
	return l.Type
}

// loadLicense reads the licence and NOTICE files of one module. modulePath is
// used only in error messages so a failure names the module a maintainer must
// fix. A missing licence, or a missing copyright line where the licence type
// normally has one, is an error: the generator never invents attribution.
func loadLicense(dir, modulePath, version string) (License, error) {
	if dir == "" {
		return License{}, fmt.Errorf("module %s %s: go list reported no source directory; cannot read its licence", modulePath, version)
	}
	licensePath, ok, err := lookupFile(dir, licenseFileNames)
	if err != nil {
		return License{}, fmt.Errorf("module %s %s: %w", modulePath, version, err)
	}
	if !ok {
		return License{}, fmt.Errorf("module %s %s: no LICENSE or COPYING file in %s", modulePath, version, dir)
	}
	data, err := os.ReadFile(licensePath)
	if err != nil {
		return License{}, fmt.Errorf("module %s %s: read %s: %w", modulePath, version, licensePath, err)
	}
	lic := License{File: filepath.Base(licensePath), Body: normaliseText(string(data))}
	lic.Type = classify(lic.Body)
	lic.Copyright = copyrightLines(lic.Body)

	noticePath, hasNotice, err := lookupFile(dir, noticeFileNames)
	if err != nil {
		return License{}, fmt.Errorf("module %s %s: %w", modulePath, version, err)
	}
	if hasNotice {
		data, err := os.ReadFile(noticePath)
		if err != nil {
			return License{}, fmt.Errorf("module %s %s: read %s: %w", modulePath, version, noticePath, err)
		}
		lic.Notice = normaliseText(string(data))
		lic.NoticeFile = filepath.Base(noticePath)
		if len(lic.Copyright) == 0 {
			lic.Copyright = copyrightLines(lic.Notice)
		}
	}
	if len(lic.Copyright) == 0 {
		switch lic.Type {
		case TypeApache, TypeMITApache:
			// The Apache licence body has no per-module copyright line; say so
			// explicitly instead of leaving a blank cell.
			lic.Copyright = []string{"not stated in the licence text"}
		default:
			return License{}, fmt.Errorf("module %s %s: no copyright line in %s and no NOTICE copyright; cannot determine attribution", modulePath, version, lic.File)
		}
	}
	return lic, nil
}

// lookupFile finds the first of names in dir, matching case-insensitively.
// It never guesses: when none of the names exists it reports that instead of
// picking an unrelated file.
func lookupFile(dir string, names []string) (string, bool, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return "", false, fmt.Errorf("read module directory %s: %w", dir, err)
	}
	byName := make(map[string]string, len(entries))
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		byName[strings.ToUpper(entry.Name())] = entry.Name()
	}
	for _, name := range names {
		if actual, ok := byName[strings.ToUpper(name)]; ok {
			return filepath.Join(dir, actual), true, nil
		}
	}
	return "", false, nil
}
