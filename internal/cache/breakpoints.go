package cache

import (
	"slices"
	"time"
)

// Breakpoint asks the prefix pool to keep the first Tokens prompt tokens of a
// request for TTL, as an Anthropic cache_control marker does. Tokens 0 marks
// a breakpoint whose boundary could not be located in the prompt; the pool
// counts it as dropped.
type Breakpoint struct {
	Tokens int
	TTL    time.Duration
}

// maxPins bounds the pins kept per entry. A growing conversation that marks
// every turn would otherwise accumulate one pin per request.
const maxPins = 8

// pin protects the first n tokens of an entry until its deadline.
type pin struct {
	n     int
	ttl   time.Duration
	until time.Time
}

// lease records what a request asked for while it holds an entry. keep is
// the request's uncapped common prefix with the entry when it was leased:
// pins longer than keep are overwritten by the new suffix.
type lease struct {
	marks []Breakpoint
	keep  int
}

func livePins(pins []pin, now time.Time) []pin {
	return slices.DeleteFunc(pins, func(p pin) bool { return !now.Before(p.until) })
}

func longestPin(pins []pin, now time.Time) int {
	n := 0
	for _, p := range pins {
		if now.Before(p.until) {
			n = max(n, p.n)
		}
	}
	return n
}

// addPin merges a pin, keeping the longer TTL and later deadline for a
// boundary already pinned, and drops the earliest deadlines beyond maxPins.
// kept reports whether add survived.
func addPin(pins []pin, add pin) (out []pin, kept bool) {
	for i := range pins {
		if pins[i].n == add.n {
			pins[i].ttl = max(pins[i].ttl, add.ttl)
			if add.until.After(pins[i].until) {
				pins[i].until = add.until
			}
			return pins, true
		}
	}
	pins = append(pins, add)
	if len(pins) <= maxPins {
		return pins, true
	}
	slices.SortFunc(pins, func(a, b pin) int { return b.until.Compare(a.until) })
	return pins[:maxPins], slices.ContainsFunc(pins[:maxPins], func(p pin) bool { return p.n == add.n })
}

// commonPrefix is the uncapped number of equal leading tokens.
func commonPrefix(a, b []int) int {
	n := 0
	for n < len(a) && n < len(b) && a[n] == b[n] {
		n++
	}
	return n
}

// fullMatch is State.Match without the cap that keeps the last prompt
// position for recomputation: a trailing token that never matches lifts it.
func fullMatch(s State, ids []int) int {
	return s.Match(append(slices.Clip(ids), -1))
}

// deadline is when an idle entry expires: its idle TTL or its longest live
// pin, whichever is later.
func (e *cacheEntry) deadline(ttl time.Duration) time.Time {
	d := e.idleSince.Add(ttl)
	for _, p := range e.pins {
		if p.until.After(d) {
			d = p.until
		}
	}
	return d
}

func (e *cacheEntry) pinned(now time.Time) bool { return longestPin(e.pins, now) > 0 }
