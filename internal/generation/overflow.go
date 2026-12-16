package generation

import (
	"strings"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/townsendmerino/goinfer/chat"
)

// splitRounds groups turns into complete rounds. A round starts at a user turn
// that is not a tool-loop continuation and contains every following assistant,
// tool and tool-loop turn up to the next such user turn. Dropping a whole round
// therefore never leaves a tool result without its tool_use, nor an assistant
// turn after a user turn that was dropped.
func splitRounds(turns []chat.Turn) [][]chat.Turn {
	var rounds [][]chat.Turn
	for _, turn := range turns {
		if len(rounds) == 0 || turn.Role == "user" && !turn.ToolLoop {
			rounds = append(rounds, []chat.Turn{turn})
			continue
		}
		rounds[len(rounds)-1] = append(rounds[len(rounds)-1], turn)
	}
	return rounds
}

func flattenRounds(rounds [][]chat.Turn) []chat.Turn {
	n := 0
	for _, round := range rounds {
		n += len(round)
	}
	out := make([]chat.Turn, 0, n)
	for _, round := range rounds {
		out = append(out, round...)
	}
	return out
}

// roundHasMedia reports whether a round carries an image or audio marker.
// Media is an embedding, not text tokens, so it can never be trimmed, and a
// round that contains it is never dropped.
func roundHasMedia(round []chat.Turn) bool {
	for _, turn := range round {
		if strings.Contains(turn.Content, MediaMarker) || strings.Contains(turn.Reasoning, MediaMarker) {
			return true
		}
	}
	return false
}

// trimToBudget shrinks a text-only prompt to window-maxTokens tokens. It drops
// the oldest complete non-system rounds first, then trims the system prompt
// from the end at a rune boundary. It returns the fitted system prompt, turns
// and token ids, and how many prompt tokens were dropped from the original.
//
// It never drops a round that carries image or audio and never splits a
// message: if media is what keeps the prompt over the window it returns a
// ContextOverflowError with Media set instead. If the newest round alone plus
// max_tokens still exceeds the window, it returns a ContextOverflowError with
// Truncation set. count renders and tokenizes one candidate prompt.
func trimToBudget(system string, turns []chat.Turn, window, maxTokens int, count func(string, []chat.Turn) ([]int, error)) (string, []chat.Turn, []int, int, error) {
	budget := window - maxTokens
	full, err := count(system, turns)
	if err != nil {
		return "", nil, nil, 0, err
	}
	if len(full) <= budget {
		return system, turns, full, 0, nil
	}
	rounds := splitRounds(turns)
	if len(rounds) == 0 {
		return "", nil, nil, 0, &contracts.ContextOverflowError{PromptTokens: len(full), Context: window, MaxTokens: maxTokens}
	}

	// Drop the oldest rounds one at a time. Stop before a round that carries
	// media: dropping it would silently discard an image or audio input.
	keep := len(rounds)
	retained := turns
	for keep > 1 {
		oldest := rounds[len(rounds)-keep]
		if roundHasMedia(oldest) {
			break
		}
		keep--
		retained = flattenRounds(rounds[len(rounds)-keep:])
		ids, err := count(system, retained)
		if err != nil {
			return "", nil, nil, 0, err
		}
		if len(ids) <= budget {
			return system, retained, ids, len(full) - len(ids), nil
		}
	}

	retainedRounds := rounds[len(rounds)-keep:]
	ids, err := count(system, retained)
	if err != nil {
		return "", nil, nil, 0, err
	}
	if len(ids) <= budget {
		return system, retained, ids, len(full) - len(ids), nil
	}

	// Trim the system prompt at rune boundaries. The largest fitting prefix is
	// found by binary search; every candidate returned has been counted.
	runes := []rune(system)
	best, lo, hi := -1, 0, len(runes)
	var bestSystem string
	var bestIDs []int
	var bestTurns []chat.Turn
	for lo <= hi {
		mid := lo + (hi-lo)/2
		candidate := string(runes[:mid])
		got, err := count(candidate, retained)
		if err != nil {
			return "", nil, nil, 0, err
		}
		if len(got) <= budget {
			best, bestSystem, bestIDs, bestTurns = mid, candidate, got, retained
			lo = mid + 1
		} else {
			hi = mid - 1
		}
	}
	if best >= 0 {
		return bestSystem, bestTurns, bestIDs, len(full) - len(bestIDs), nil
	}

	// Even an empty system prompt does not fit. Report the smallest prompt we
	// could produce so the client can see what has to change.
	minimal, err := count("", retained)
	if err != nil {
		return "", nil, nil, 0, err
	}
	media := false
	for _, round := range retainedRounds {
		if roundHasMedia(round) {
			media = true
			break
		}
	}
	return "", nil, nil, 0, &contracts.ContextOverflowError{PromptTokens: len(minimal), Context: window, MaxTokens: maxTokens, Truncation: true, Media: media}
}
