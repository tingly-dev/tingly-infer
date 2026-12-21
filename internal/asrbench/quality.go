package asrbench

import (
	"strings"
	"unicode"
)

// Quality records the transcript checks for one fixture: the expected words
// appear in order and the detected language matches. Fixtures without an
// expectation leave that check true, so the block always describes what was
// verified.
type Quality struct {
	ExpectedText     string   `json:"expected_text,omitempty"`
	ExpectedLanguage string   `json:"expected_language,omitempty"`
	DetectedLanguage string   `json:"detected_language"`
	TextMatch        bool     `json:"text_match"`
	LanguageMatch    bool     `json:"language_match"`
	Passed           bool     `json:"passed"`
	MissingWords     []string `json:"missing_words,omitempty"`
}

// Words splits text into lowercase alphanumeric words, dropping punctuation
// and whitespace. It is the normalization shared by the quality check and the
// words-per-second metric.
func Words(text string) []string {
	var out []string
	var b strings.Builder
	flush := func() {
		if b.Len() > 0 {
			out = append(out, strings.ToLower(b.String()))
			b.Reset()
		}
	}
	for _, r := range text {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			b.WriteRune(r)
			continue
		}
		flush()
	}
	flush()
	return out
}

// NormalizeText joins Words with single spaces, so two transcripts that differ
// only in punctuation or spacing compare equal.
func NormalizeText(text string) string {
	return strings.Join(Words(text), " ")
}

// CheckQuality compares a transcript with a fixture's expectations. An empty
// expected text or language means that dimension is not checked.
func CheckQuality(f Fixture, text, language string) Quality {
	q := Quality{
		ExpectedText:     f.ExpectedText,
		ExpectedLanguage: f.ExpectedLanguage,
		DetectedLanguage: language,
	}
	expected := Words(f.ExpectedText)
	actual := Words(text)
	q.TextMatch, q.MissingWords = containsWords(actual, expected)
	q.LanguageMatch = f.ExpectedLanguage == "" || strings.EqualFold(language, f.ExpectedLanguage)
	q.Passed = q.TextMatch && q.LanguageMatch
	return q
}

// containsWords reports whether want appears as a contiguous run inside got,
// and which wanted words are absent. The missing list is empty when the run is
// present; otherwise it names the expected words not found anywhere in got.
func containsWords(got, want []string) (bool, []string) {
	if len(want) == 0 {
		return true, nil
	}
	for i := 0; i+len(want) <= len(got); i++ {
		match := true
		for j := range want {
			if got[i+j] != want[j] {
				match = false
				break
			}
		}
		if match {
			return true, nil
		}
	}
	present := make(map[string]int, len(got))
	for _, w := range got {
		present[w]++
	}
	var missing []string
	seen := map[string]bool{}
	for _, w := range want {
		if present[w] > 0 {
			present[w]--
			continue
		}
		if !seen[w] {
			missing = append(missing, w)
			seen[w] = true
		}
	}
	return false, missing
}
