package gbnf

// formats maps the string formats the grammar enforces to the rule for the
// whole JSON string, quotes included. They follow the same definitions as
// GoInfer's constrain package (MIT, Copyright (c) 2026 Francis
// Townsend-Merino), written here as GBNF:
//
//   - date: RFC 3339 full-date, month 01-12, day 01-31
//   - time: RFC 3339 full-time, HH:MM:SS (second 60 for a leap second),
//     optional fraction, then Z, z or ±HH:MM
//   - date-time: full-date, T or t, full-time
//   - uuid: RFC 4122 text form, 8-4-4-4-12 hex digits
//   - ipv4: dotted quad, each 0-255 without a leading zero
//   - email: dot-atom local part, @, two or more domain labels of letters,
//     digits and inner hyphens
var formats = func() map[string]string {
	const (
		date  = `[0-9] [0-9] [0-9] [0-9] "-" ("0" [1-9] | "1" [0-2]) "-" ("0" [1-9] | [12] [0-9] | "3" [01])`
		hhmm  = `([01] [0-9] | "2" [0-3]) ":" [0-5] [0-9]`
		time  = hhmm + ` ":" ([0-5] [0-9] | "60") ("." [0-9]+)? ([Zz] | [+-] ` + hhmm + `)`
		hex4  = `[0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]`
		octet = `("25" [0-5] | "2" [0-4] [0-9] | "1" [0-9] [0-9] | [1-9] [0-9] | [0-9])`
		atext = "[a-zA-Z0-9!#$%&'*+/=?^_`{|}~-]"
		label = `[a-zA-Z0-9] ("-"* [a-zA-Z0-9])*`
		quote = `"\""`
	)
	wrap := func(body string) string { return quote + " " + body + " " + quote }
	return map[string]string{
		"date":      wrap(date),
		"time":      wrap(time),
		"date-time": wrap(date + ` [Tt] ` + time),
		"uuid":      wrap(hex4 + " " + hex4 + ` "-" ` + hex4 + ` "-" ` + hex4 + ` "-" ` + hex4 + ` "-" ` + hex4 + " " + hex4 + " " + hex4),
		"ipv4":      wrap(octet + ` "." ` + octet + ` "." ` + octet + ` "." ` + octet),
		"email":     wrap(atext + `+ ("." ` + atext + `+)* "@" ` + label + ` ("." ` + label + `)+`),
	}
}()
