package chat

import "strings"

// StreamableLen is how many bytes of pending may be released now without
// risking that a later tool-call opener makes them part of a call.
func StreamableLen(pending, opener string) int { return holdLen(pending, opener) }

// ProseStreamer releases the prose a reply writes before a tool call while
// holding back a partial opener and trailing whitespace.
type ProseStreamer struct {
	opener  string
	bare    bool
	pending strings.Builder
	started bool
	done    bool
	held    bool
}

// NewBareAwareProseStreamer returns a streamer for a family that also accepts
// an unwrapped JSON call: a reply that starts with '{' is held whole.
func NewBareAwareProseStreamer(opener string) *ProseStreamer {
	return &ProseStreamer{opener: opener, bare: true}
}

// Push feeds the next generated chunk and returns prose safe to emit.
func (p *ProseStreamer) Push(chunk string) string {
	if p.done || p.held {
		return ""
	}
	p.pending.WriteString(chunk)
	buf := p.pending.String()
	if p.bare && !p.started {
		if t := strings.TrimLeft(buf, " \t\r\n"); t != "" && t[0] == '{' {
			p.held = true
			return ""
		}
	}
	n := StreamableLen(buf, p.opener)
	safe, rest := buf[:n], buf[n:]
	if strings.Contains(buf, p.opener) {
		p.done, rest = true, ""
	}
	if !p.started {
		safe = strings.TrimLeft(safe, " \t\r\n")
		p.started = safe != ""
	}
	if p.done {
		safe = strings.TrimRight(safe, " \t\r\n")
	} else if trimmed := strings.TrimRight(safe, " \t\r\n"); len(trimmed) < len(safe) {
		rest = safe[len(trimmed):] + rest
		safe = trimmed
	}
	p.pending.Reset()
	p.pending.WriteString(rest)
	return safe
}
