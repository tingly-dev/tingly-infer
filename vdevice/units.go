package vdevice

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"
	"time"

	"go.yaml.in/yaml/v3"
)

// Bytes is a memory size. Scenario files accept a plain integer (bytes) or a
// number with a unit: B, KB, MB, GB, TB (powers of 1000) or KiB, MiB, GiB,
// TiB and Ki, Mi, Gi, Ti (powers of 1024), for example "24GiB" or "1.5 GB".
type Bytes uint64

// Common sizes for the Go API.
const (
	KiB Bytes = 1 << 10
	MiB Bytes = 1 << 20
	GiB Bytes = 1 << 30
	TiB Bytes = 1 << 40
)

var byteUnits = map[string]float64{
	"": 1, "b": 1,
	"kb": 1e3, "mb": 1e6, "gb": 1e9, "tb": 1e12,
	"kib": 1 << 10, "mib": 1 << 20, "gib": 1 << 30, "tib": 1 << 40,
	"ki": 1 << 10, "mi": 1 << 20, "gi": 1 << 30, "ti": 1 << 40,
}

// ParseBytes parses a size such as "512MiB", "24 GB" or "1048576".
func ParseBytes(s string) (Bytes, error) {
	v, err := parseQuantity(s, "")
	return Bytes(v), err
}

func parseQuantity(s, suffix string) (uint64, error) {
	orig := s
	s = strings.TrimSpace(s)
	if suffix != "" {
		if !strings.HasSuffix(strings.ToLower(s), suffix) {
			return 0, fmt.Errorf("%q: missing %s suffix", orig, suffix)
		}
		s = strings.TrimSpace(s[:len(s)-len(suffix)])
	}
	i := strings.IndexFunc(s, func(r rune) bool { return (r < '0' || r > '9') && r != '.' })
	if i < 0 {
		i = len(s)
	}
	num, unit := s[:i], strings.ToLower(strings.TrimSpace(s[i:]))
	mult, ok := byteUnits[unit]
	if num == "" || !ok {
		return 0, fmt.Errorf("%q: expected a number with an optional unit such as MiB or GB", orig)
	}
	if !strings.Contains(num, ".") {
		n, err := strconv.ParseUint(num, 10, 64)
		if err != nil {
			return 0, fmt.Errorf("%q: %w", orig, err)
		}
		if n != 0 && uint64(mult) > math.MaxUint64/n {
			return 0, fmt.Errorf("%q: too large", orig)
		}
		return n * uint64(mult), nil
	}
	f, err := strconv.ParseFloat(num, 64)
	if err != nil {
		return 0, fmt.Errorf("%q: %w", orig, err)
	}
	v := f * mult
	if math.IsNaN(v) || math.IsInf(v, 0) || v >= math.MaxUint64 {
		return 0, fmt.Errorf("%q: too large", orig)
	}
	return uint64(math.Round(v)), nil
}

func (b Bytes) String() string {
	switch {
	case b != 0 && b%GiB == 0:
		return strconv.FormatUint(uint64(b/GiB), 10) + "GiB"
	case b != 0 && b%MiB == 0:
		return strconv.FormatUint(uint64(b/MiB), 10) + "MiB"
	}
	return strconv.FormatUint(uint64(b), 10)
}

// UnmarshalYAML accepts an integer or a size string.
func (b *Bytes) UnmarshalYAML(n *yaml.Node) error {
	v, err := ParseBytes(n.Value)
	if err != nil {
		return fmt.Errorf("line %d: %w", n.Line, err)
	}
	*b = v
	return nil
}

// UnmarshalJSON accepts a number or a size string.
func (b *Bytes) UnmarshalJSON(data []byte) error {
	v, err := ParseBytes(unquote(data))
	*b = v
	return err
}

// MarshalJSON writes the size in its shortest exact form.
func (b Bytes) MarshalJSON() ([]byte, error) { return json.Marshal(b.String()) }

// MarshalYAML writes the size in its shortest exact form.
func (b Bytes) MarshalYAML() (any, error) { return b.String(), nil }

// Rate is a throughput in bytes per second, written like a size followed by
// "/s", for example "1008GB/s" or "25 GiB/s". A plain number is bytes/s.
type Rate float64

// ParseRate parses a rate such as "936GB/s".
func ParseRate(s string) (Rate, error) {
	t := strings.TrimSpace(s)
	if f, err := strconv.ParseFloat(t, 64); err == nil {
		if f < 0 || math.IsNaN(f) || math.IsInf(f, 0) {
			return 0, fmt.Errorf("%q: expected a finite nonnegative rate", s)
		}
		return Rate(f), nil
	}
	v, err := parseQuantity(t, "/s")
	return Rate(v), err
}

func (r Rate) String() string {
	if r != 0 && math.Mod(float64(r), 1e9) == 0 {
		return strconv.FormatFloat(float64(r)/1e9, 'f', -1, 64) + "GB/s"
	}
	if r != 0 && math.Mod(float64(r), 1e6) == 0 {
		return strconv.FormatFloat(float64(r)/1e6, 'f', -1, 64) + "MB/s"
	}
	return strconv.FormatFloat(float64(r), 'f', -1, 64) + "B/s"
}

// UnmarshalYAML accepts a number or a rate string.
func (r *Rate) UnmarshalYAML(n *yaml.Node) error {
	v, err := ParseRate(n.Value)
	if err != nil {
		return fmt.Errorf("line %d: %w", n.Line, err)
	}
	*r = v
	return nil
}

// UnmarshalJSON accepts a number or a rate string.
func (r *Rate) UnmarshalJSON(data []byte) error {
	v, err := ParseRate(unquote(data))
	*r = v
	return err
}

// MarshalJSON writes the rate as a string.
func (r Rate) MarshalJSON() ([]byte, error) { return json.Marshal(r.String()) }

// MarshalYAML writes the rate as a string.
func (r Rate) MarshalYAML() (any, error) { return r.String(), nil }

// Duration is a time.Duration written as a Go duration string ("30s").
type Duration time.Duration

func (d Duration) String() string { return time.Duration(d).String() }

// UnmarshalYAML accepts a Go duration string.
func (d *Duration) UnmarshalYAML(n *yaml.Node) error {
	v, err := time.ParseDuration(n.Value)
	if err != nil {
		return fmt.Errorf("line %d: %w", n.Line, err)
	}
	*d = Duration(v)
	return nil
}

// UnmarshalJSON accepts a Go duration string.
func (d *Duration) UnmarshalJSON(data []byte) error {
	var s string
	if err := json.Unmarshal(data, &s); err != nil {
		return errors.New("duration must be a string such as \"30s\"")
	}
	v, err := time.ParseDuration(s)
	*d = Duration(v)
	return err
}

// MarshalJSON writes the duration as a string.
func (d Duration) MarshalJSON() ([]byte, error) { return json.Marshal(d.String()) }

// MarshalYAML writes the duration as a string.
func (d Duration) MarshalYAML() (any, error) { return d.String(), nil }

func unquote(data []byte) string {
	var s string
	if json.Unmarshal(data, &s) == nil {
		return s
	}
	return string(data)
}
