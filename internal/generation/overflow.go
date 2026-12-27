package generation

import (
	"strings"

	"github.com/tingly-dev/tingly-infer/internal/chat"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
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
func trimToBudget(system string, turns []chat.Turn, window, maxTokens, reserve int, count func(string, []chat.Turn) ([]int, error)) (string, []chat.Turn, []int, int, error) {
	budget := window - reserve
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

	// The oldest round that carries media fixes how much can be dropped:
	// dropping it would silently discard an image or audio input. With no
	// media, only the newest round must stay.
	minKeep := 1
	for i, round := range rounds {
		if roundHasMedia(round) {
			minKeep = len(rounds) - i
			break
		}
	}
	// Dropping whole rounds is monotonic in the token count, so binary-search
	// the largest retained suffix that fits instead of re-rendering once per
	// dropped round.
	best, lo, hi := -1, minKeep, len(rounds)-1
	var bestIDs []int
	var bestTurns []chat.Turn
	for lo <= hi {
		keep := lo + (hi-lo)/2
		retained := flattenRounds(rounds[len(rounds)-keep:])
		ids, err := count(system, retained)
		if err != nil {
			return "", nil, nil, 0, err
		}
		if len(ids) <= budget {
			best, bestIDs, bestTurns = keep, ids, retained
			lo = keep + 1
		} else {
			hi = keep - 1
		}
	}
	if best >= 0 {
		return system, bestTurns, bestIDs, len(full) - len(bestIDs), nil
	}

	// Only the media floor (or the newest round) remains; trim the system
	// prompt at rune boundaries instead. Every candidate returned has been
	// counted.
	retained := flattenRounds(rounds[len(rounds)-minKeep:])
	retainedRounds := rounds[len(rounds)-minKeep:]
	ids, err := count(system, retained)
	if err != nil {
		return "", nil, nil, 0, err
	}
	if len(ids) <= budget {
		return system, retained, ids, len(full) - len(ids), nil
	}
	runes := []rune(system)
	best, lo, hi = -1, 0, len(runes)
	var bestSystem string
	bestIDs = nil
	bestTurns = nil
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
