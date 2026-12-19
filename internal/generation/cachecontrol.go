package generation

import (
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/tokenizer"
)

// Anthropic allows four cache_control breakpoints per request.
const maxBreakpoints = 4

// Probe renders place sentinel k at breakpoint k. U+FDD0 to U+FDD3 are
// Unicode noncharacters, never produced by tokenizers or clients in normal
// text; a prompt that contains one anyway gets no breakpoints.
const sentinelBase = 0xFDD0

func sentinel(k int) string { return string(rune(sentinelBase + k)) }

func isSentinel(r rune) bool { return r >= sentinelBase && r < sentinelBase+maxBreakpoints }

func stripSentinels(s string) string {
	return strings.Map(func(r rune) rune {
		if isSentinel(r) {
			return -1
		}
		return r
	}, s)
}

func breakpointTTL(c *contracts.CacheControl) (time.Duration, error) {
	if c.Type != "ephemeral" {
		return 0, fmt.Errorf("cache_control type %q is unsupported, want ephemeral", c.Type)
	}
	switch c.TTL {
	case "", "5m":
		return 5 * time.Minute, nil
	case "1h":
		return time.Hour, nil
	}
	return 0, fmt.Errorf("cache_control ttl %q is unsupported, want 5m or 1h", c.TTL)
}

// systemPrompt joins SystemBlocks, which must be text blocks.
func systemPrompt(opt contracts.ChatOptions) (string, error) {
	if len(opt.SystemBlocks) == 0 {
		return opt.System, nil
	}
	if opt.System != "" {
		return "", errors.New("give the system prompt either as System or as SystemBlocks")
	}
	texts := make([]string, len(opt.SystemBlocks))
	for i, b := range opt.SystemBlocks {
		if b.Type != contracts.BlockText {
			return "", fmt.Errorf("system block %d: only text blocks are supported", i)
		}
		texts[i] = b.Text
	}
	return strings.Join(texts, "\n"), nil
}

// cacheProbe holds the request rewritten with one sentinel per breakpoint,
// and the breakpoint TTLs in prompt order: tools, system, messages.
type cacheProbe struct {
	system   string
	messages []contracts.Message
	ttls     []time.Duration
}

// probeBreakpoints validates the cache_control markers of a request and
// places a sentinel at each one. It returns nil when there are none.
//
//   - A text block ends at its text; a tool_result at its content.
//   - A tool_use block ends with its assistant turn: the sentinel opens the
//     next message, whose turn header is then part of the cached prefix.
//   - Tool definitions render inside the system turn of local templates, so
//     a tool marker opens the first message and covers the system prompt.
func probeBreakpoints(messages []contracts.Message, opt contracts.ChatOptions) (*cacheProbe, error) {
	p := &cacheProbe{messages: slices.Clone(messages)}
	mark := func(c *contracts.CacheControl) (string, error) {
		ttl, err := breakpointTTL(c)
		if err != nil {
			return "", err
		}
		p.ttls = append(p.ttls, ttl)
		return sentinel(len(p.ttls) - 1), nil
	}
	var opening string // sentinels that open the next message
	for _, t := range opt.Tools {
		if t.CacheControl != nil {
			s, err := mark(t.CacheControl)
			if err != nil {
				return nil, err
			}
			opening += s
		}
	}
	texts := make([]string, len(opt.SystemBlocks))
	for i, b := range opt.SystemBlocks {
		texts[i] = b.Text
		if b.CacheControl != nil {
			s, err := mark(b.CacheControl)
			if err != nil {
				return nil, err
			}
			texts[i] += s
		}
	}
	p.system = strings.Join(texts, "\n")
	if len(opt.SystemBlocks) == 0 {
		p.system = opt.System
	}
	for i := range p.messages {
		msg := &p.messages[i]
		if opening != "" && !(i == 0 && len(msg.Blocks) == 0 && msg.Role == "system") {
			open(msg, opening)
			opening = ""
		}
		if !slices.ContainsFunc(msg.Blocks, marked) {
			continue
		}
		msg.Blocks = slices.Clone(msg.Blocks)
		for j := range msg.Blocks {
			b := &msg.Blocks[j]
			for _, c := range b.Content {
				if c.CacheControl != nil {
					return nil, fmt.Errorf("message %d: put cache_control on the tool_result block, not its content", i+1)
				}
			}
			if b.CacheControl == nil {
				continue
			}
			s, err := mark(b.CacheControl)
			if err != nil {
				return nil, fmt.Errorf("message %d: %w", i+1, err)
			}
			switch b.Type {
			case contracts.BlockText:
				b.Text += s
			case contracts.BlockToolResult:
				b.Content = slices.Clone(b.Content)
				if n := len(b.Content); n > 0 && b.Content[n-1].Type == contracts.BlockText {
					b.Content[n-1].Text += s
				} else {
					b.Content = append(b.Content, contracts.Block{Type: contracts.BlockText, Text: s})
				}
			case contracts.BlockToolUse:
				opening += s
			default:
				return nil, fmt.Errorf("message %d: cache_control is not allowed on %s blocks", i+1, b.Type)
			}
		}
	}
	if len(p.ttls) == 0 {
		return nil, nil
	}
	if len(p.ttls) > maxBreakpoints {
		return nil, fmt.Errorf("at most %d cache_control breakpoints are allowed", maxBreakpoints)
	}
	for i := 1; i < len(p.ttls); i++ {
		if p.ttls[i] > p.ttls[i-1] {
			return nil, errors.New("a 1h cache_control breakpoint must precede 5m breakpoints")
		}
	}
	return p, nil
}

func marked(b contracts.Block) bool {
	if b.CacheControl != nil {
		return true
	}
	return slices.ContainsFunc(b.Content, marked)
}

// open puts s at the start of a message's first content.
func open(msg *contracts.Message, s string) {
	if len(msg.Blocks) == 0 {
		msg.Content = s + msg.Content
		return
	}
	msg.Blocks = slices.Clone(msg.Blocks)
	b := &msg.Blocks[0]
	switch b.Type {
	case contracts.BlockToolResult:
		b.Content = slices.Clone(b.Content)
		if len(b.Content) > 0 && b.Content[0].Type == contracts.BlockText {
			b.Content[0].Text = s + b.Content[0].Text
		} else {
			b.Content = append([]contracts.Block{{Type: contracts.BlockText, Text: s}}, b.Content...)
		}
	case contracts.BlockText:
		b.Text = s + b.Text
	case contracts.BlockThinking:
		b.Thinking = s + b.Thinking
	}
}

// breakpoints maps each probe sentinel to a token boundary of ids, the
// encoded prompt. The probe is rendered like the prompt; the text before a
// sentinel is encoded alone and the boundary is its common prefix with ids,
// so a token that the tokenizer merges across the boundary is left out.
// A sentinel the template dropped or duplicated yields Tokens 0.
func (m *Model) breakpoints(p *cacheProbe, real []tokenizer.Segment, ids []int, render func(string, []contracts.Message) ([]tokenizer.Segment, error)) []cache.Breakpoint {
	marks := make([]cache.Breakpoint, len(p.ttls))
	for k, ttl := range p.ttls {
		marks[k].TTL = ttl
	}
	for _, s := range real {
		if strings.ContainsFunc(s.Text, isSentinel) {
			return marks
		}
	}
	segments, err := render(p.system, p.messages)
	if err != nil {
		return marks
	}
	for k := range marks {
		cut := cutAt(segments, sentinel(k))
		if cut == nil {
			continue
		}
		prefix, err := m.encode(cut, false)
		if err != nil {
			continue
		}
		n := 0
		for n < len(prefix) && n < len(ids) && prefix[n] == ids[n] {
			n++
		}
		marks[k].Tokens = n
	}
	return marks
}

// cutAt returns the segments before the only occurrence of s, without
// sentinels, or nil when s does not occur exactly once.
func cutAt(segments []tokenizer.Segment, s string) []tokenizer.Segment {
	at, count := -1, 0
	for i, seg := range segments {
		if c := strings.Count(seg.Text, s); c > 0 {
			at, count = i, count+c
		}
	}
	if count != 1 {
		return nil
	}
	out := make([]tokenizer.Segment, 0, at+1)
	for _, seg := range segments[:at] {
		out = append(out, tokenizer.Segment{Text: stripSentinels(seg.Text), Special: seg.Special})
	}
	head, _, _ := strings.Cut(segments[at].Text, s)
	return append(out, tokenizer.Segment{Text: stripSentinels(head), Special: segments[at].Special})
}
