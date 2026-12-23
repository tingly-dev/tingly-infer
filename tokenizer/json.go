package tokenizer

import (
	"cmp"
	"encoding/json"
	"fmt"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

type jsonAddedToken struct {
	ID         int32  `json:"id"`
	Content    string `json:"content"`
	SingleWord bool   `json:"single_word"`
	LStrip     bool   `json:"lstrip"`
	RStrip     bool   `json:"rstrip"`
	Normalized bool   `json:"normalized"`
	Special    bool   `json:"special"`
}

type tokenizerJSON struct {
	AddedTokens []jsonAddedToken `json:"added_tokens"`
	Model       struct {
		Type         string           `json:"type"`
		ByteFallback bool             `json:"byte_fallback"`
		IgnoreMerges bool             `json:"ignore_merges"`
		UnkToken     *string          `json:"unk_token"`
		Vocab        map[string]int32 `json:"vocab"`
		Merges       json.RawMessage  `json:"merges"`
	} `json:"model"`
	Decoder struct {
		Type     string `json:"type"`
		Content  string `json:"content"` // Strip
		Start    int    `json:"start"`   // Strip
		Decoders []struct {
			Type    string `json:"type"`
			Content string `json:"content"` // Strip
			Start   int    `json:"start"`   // Strip
		} `json:"decoders"`
	} `json:"decoder"`
	Normalizer   json.RawMessage `json:"normalizer"`
	PreTokenizer json.RawMessage `json:"pre_tokenizer"`
}

// parseMerges normalizes the two HF merge encodings into [left,right] pairs:
// the newer pair-array form ([["a","b"],...]) and the older flat space-joined
// form (["a b",...]).
func parseMerges(raw json.RawMessage) ([][2]string, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return nil, nil
	}
	var pairs [][]string
	if err := json.Unmarshal(raw, &pairs); err == nil {
		out := make([][2]string, len(pairs))
		for i, p := range pairs {
			if len(p) != 2 {
				return nil, fmt.Errorf("merge %d has %d parts, want 2", i, len(p))
			}
			out[i] = [2]string{p[0], p[1]}
		}
		return out, nil
	}
	var flat []string
	if err := json.Unmarshal(raw, &flat); err != nil {
		return nil, fmt.Errorf("merges: not a pair array or string array: %w", err)
	}
	out := make([][2]string, len(flat))
	for i, m := range flat {
		l, r, ok := strings.Cut(m, " ")
		if !ok {
			return nil, fmt.Errorf("merge %d %q has no space separator", i, m)
		}
		out[i] = [2]string{l, r}
	}
	return out, nil
}

func parseTokenizerJSON(raw []byte, displayPath, siblingDir string) (*Tokenizer, error) {
	var tj tokenizerJSON
	if err := json.Unmarshal(raw, &tj); err != nil {
		return nil, fmt.Errorf("tokenizer: parse %s: %w", displayPath, err)
	}
	if tj.Model.Type != "BPE" && tj.Model.Type != "" {
		return nil, fmt.Errorf("tokenizer: unsupported model type %q (want BPE)", tj.Model.Type)
	}
	if len(tj.Model.Vocab) == 0 {
		return nil, fmt.Errorf("tokenizer: empty vocab in %s", displayPath)
	}

	maxID := int32(-1)
	seenID := make(map[int32]string, len(tj.Model.Vocab))
	for piece, id := range tj.Model.Vocab {
		if id < 0 || id > maxTokenID {
			return nil, fmt.Errorf("tokenizer: vocab id %d for %q out of range [0,%d]", id, piece, maxTokenID)
		}
		if prev, ok := seenID[id]; ok && prev != piece {
			return nil, fmt.Errorf("tokenizer: duplicate vocab id %d for %q and %q", id, prev, piece)
		}
		seenID[id] = piece
		if id > maxID {
			maxID = id
		}
	}
	for _, a := range tj.AddedTokens {
		if a.ID < 0 || a.ID > maxTokenID {
			return nil, fmt.Errorf("tokenizer: added-token id %d out of range [0,%d]", a.ID, maxTokenID)
		}
		if a.SingleWord {
			return nil, fmt.Errorf("tokenizer: added token %q uses single_word, which is not supported", a.Content)
		}
		if a.ID > maxID {
			maxID = a.ID
		}
	}

	merges, err := parseMerges(tj.Model.Merges)
	if err != nil {
		return nil, fmt.Errorf("tokenizer: parse %s: %w", displayPath, err)
	}

	t := &Tokenizer{
		vocab:     tj.Model.Vocab,
		idToPiece: make([]string, int(maxID)+1),
		merges:    newMergeTable(len(merges)),
		byteToVal: make(map[int32]byte, 256),
	}
	for piece, id := range tj.Model.Vocab {
		t.idToPiece[id] = piece
	}
	for _, a := range tj.AddedTokens {
		t.idToPiece[a.ID] = a.Content
		if _, ok := t.vocab[a.Content]; !ok {
			t.vocab[a.Content] = a.ID
		}
	}
	for i, m := range merges {
		t.merges.add(t, m[0], m[1], int32(i))
	}

	if byteLevelDecoder(&tj) {
		if err := t.initByteLevelJSON(&tj, siblingDir); err != nil {
			return nil, err
		}
	} else if err := t.initSPMJSON(&tj, siblingDir); err != nil {
		return nil, err
	}

	t.added = newAddedTrie()
	t.addedRaw = newAddedTrie()
	t.addedNorm = newAddedTrie()
	for _, a := range tj.AddedTokens {
		if a.Normalized && (a.LStrip || a.RStrip) {
			// Strip flags are applied to the raw source text in this
			// implementation; a normalized token is matched after
			// normalization, where those offsets no longer apply.
			return nil, fmt.Errorf("tokenizer: added token %q combines normalized with lstrip/rstrip, which is not supported", a.Content)
		}
		norm := a.Content
		if a.Normalized {
			norm = t.normalizeAddedSurface(a.Content)
		}
		if err := t.added.add(a.Content, a.ID); err != nil {
			return nil, fmt.Errorf("tokenizer: added token %q: %w", a.Content, err)
		}
		if a.Normalized {
			if err := t.addedNorm.add(norm, a.ID); err != nil {
				return nil, fmt.Errorf("tokenizer: added token %q: %w", a.Content, err)
			}
		} else {
			if err := t.addedRaw.add(a.Content, a.ID); err != nil {
				return nil, fmt.Errorf("tokenizer: added token %q: %w", a.Content, err)
			}
		}
		t.markAdded(int(a.ID))
		if !a.Special {
			t.content.plain = append(t.content.plain, addedToken{raw: a.Content, norm: norm, id: a.ID, normalized: a.Normalized})
		}
		if a.RStrip {
			t.setRstrip(a.ID, true)
		}
		if a.LStrip {
			t.setLstrip(a.ID, true)
		}
	}
	return t, nil
}

// normalizeAddedSurface returns the form an added token takes in the normalized
// text, mirroring the normalizer only (not the pre-tokenizer). Hugging Face
// normalizes each normalized=true token's surface independently, so a
// SentencePiece "Prepend ▁" normalizer turns "<s>" into "▁<s>".
func (t *Tokenizer) normalizeAddedSurface(s string) string {
	if t.mode == modeSPM {
		if t.normOn {
			s = t.normForm.String(s)
		}
		if t.spaceToMarker {
			s = strings.ReplaceAll(s, " ", spaceMarker)
		}
		if t.prependSpace {
			s = spaceMarker + s
		}
		return s
	}
	if t.normOn {
		s = t.normForm.String(s)
	}
	return s
}

func byteLevelDecoder(tj *tokenizerJSON) bool {
	switch tj.Decoder.Type {
	case "ByteLevel":
		return true
	case "Sequence":
		if len(tj.Decoder.Decoders) == 0 {
			return false
		}
		for _, d := range tj.Decoder.Decoders {
			if d.Type != "ByteLevel" {
				return false
			}
		}
		return true
	}
	return false
}

func (t *Tokenizer) initByteLevelJSON(tj *tokenizerJSON, siblingDir string) error {
	t.mode = modeByteLevel
	t.byteEncoder, t.byteDecoder = buildByteLevelTables()

	form, normOn, prepend, spaceToMarker, err := parseNormalizer(tj.Normalizer)
	switch {
	case err != nil:
		t.decline(err.Error())
		t.preShape = shapeUnknown
		t.maxDigits = 1
	case prepend:
		t.decline("tokenizer: Prepend normalizer is not supported for byte-level pipelines")
		t.preShape = shapeUnknown
		t.maxDigits = 1
	case spaceToMarker:
		t.decline("tokenizer: a space -> ▁ Replace normalizer is not supported for byte-level pipelines")
		t.preShape = shapeUnknown
		t.maxDigits = 1
	default:
		t.normForm, t.normOn = form, normOn
	}
	analysis, err := analyzePreTokenizer(tj.PreTokenizer)
	if err != nil {
		return err
	}
	if analysis.decline != "" {
		t.decline(analysis.decline)
		t.preShape = shapeUnknown
	} else if t.preDecline == "" {
		t.preShape = analysis.shape
		t.maxDigits = analysis.maxDigits
		t.splitDigits = analysis.splitDigits
		t.preName = analysis.name
		t.seqSplits = analysis.seqSplits
		t.seqDigits = analysis.seqDigits
	}
	t.ignoreMerges = tj.Model.IgnoreMerges

	t.special = SpecialTokens{BOS: -1, EOS: -1, Pad: -1, Unk: -1, StartOfTurn: -1, EndOfTurn: -1}
	var cfg tokenizerConfig
	if siblingDir != "" {
		cfg = readTokenizerConfig(siblingDir)
	}
	lookup := func(piece string) int {
		if piece == "" {
			return -1
		}
		if id, ok := t.vocab[piece]; ok {
			return int(id)
		}
		return -1
	}
	t.special.BOS = lookup(cfg.BosToken)
	t.special.EOS = lookup(cfg.EosToken)
	t.special.Pad = lookup(cfg.PadToken)
	t.special.Unk = lookup(cfg.UnkToken)
	t.resolveTurnMarkers()
	t.chatTemplate = cfg.ChatTemplate
	return nil
}

func (t *Tokenizer) initSPMJSON(tj *tokenizerJSON, siblingDir string) error {
	t.mode = modeSPM
	t.preName = "llama"

	form, normOn, prepend, spaceToMarker, normErr := parseNormalizer(tj.Normalizer)
	if normErr != nil {
		t.decline(normErr.Error())
		spaceToMarker = false
	} else {
		t.normForm, t.normOn = form, normOn
		t.spaceToMarker = spaceToMarker
		if prepend {
			t.prependSpace = true
			t.stripLeadingSpace = 1
		}
	}

	for b := range 256 {
		p := fmt.Sprintf("<0x%02X>", b)
		t.bytePiece[b] = p
		if id, ok := t.vocab[p]; ok {
			t.byteToVal[id] = byte(b)
		} else if tj.Model.ByteFallback {
			// A missing byte piece is only acceptable when the byte is an ASCII
			// character that is itself a direct vocab piece. Gemma 2 omits
			// <0x09> because the raw tab is a token; bpe then never needs a
			// byte fallback for it. Any other gap would silently become <unk>.
			if b >= 0x80 {
				return fmt.Errorf("tokenizer: byte_fallback set but %q missing from vocab", p)
			}
			if _, ok := t.vocab[string(rune(b))]; !ok {
				return fmt.Errorf("tokenizer: byte_fallback set but %q missing from vocab and byte 0x%02X has no direct piece", p, b)
			}
		}
	}
	// byte_fallback is honored per byte actually needed; bpe falls back to unk
	// for a byte with no piece.
	t.byteFallback = tj.Model.ByteFallback

	t.unkPiece = "<unk>"
	if tj.Model.UnkToken != nil {
		t.unkPiece = *tj.Model.UnkToken
	}
	if id, ok := t.vocab[t.unkPiece]; ok {
		t.unkID = id
	} else if tj.Model.UnkToken != nil || t.byteFallback {
		return fmt.Errorf("tokenizer: required token %q not in vocab", t.unkPiece)
	}

	ms, isMS, msErr := parseMetaspace(tj.PreTokenizer, spaceToMarker)
	if msErr != nil {
		t.decline(msErr.Error())
	} else if isMS {
		switch {
		case t.prependSpace:
			t.decline("tokenizer: a Metaspace pre-tokenizer beside a Prepend normalizer is not supported")
		case tj.Decoder.Type != "Sequence":
			t.decline(fmt.Sprintf("tokenizer: a Metaspace pre-tokenizer with a %q decoder is not supported", tj.Decoder.Type))
		default:
			t.metaspace = ms
		}
	}
	// A SentencePiece decoder usually ends with Strip(" ", start=N) to remove
	// the dummy prefix. It applies with or without a Metaspace pre-tokenizer
	// (Yi has no Metaspace but still strips one leading space). The count is
	// bounded so a hostile tokenizer.json cannot force a huge allocation.
	setStrip := func(start int) {
		if start <= 0 {
			return
		}
		if start > maxStripLeadingSpaces {
			t.decline(fmt.Sprintf("tokenizer: decoder Strip start %d exceeds %d", start, maxStripLeadingSpaces))
			start = maxStripLeadingSpaces
		}
		if start > t.stripLeadingSpace {
			t.stripLeadingSpace = start
		}
	}
	if tj.Decoder.Type == "Strip" && tj.Decoder.Content == " " {
		setStrip(tj.Decoder.Start)
	}
	for _, d := range tj.Decoder.Decoders {
		if d.Type == "Strip" && d.Content == " " {
			setStrip(d.Start)
		}
	}

	t.special = SpecialTokens{BOS: -1, EOS: -1, Pad: -1, Unk: -1, StartOfTurn: -1, EndOfTurn: -1}
	lookupAny := func(pieces ...string) int {
		for _, p := range pieces {
			if id, ok := t.vocab[p]; ok {
				return int(id)
			}
		}
		return -1
	}
	t.special.BOS = lookupAny("<bos>", "<s>")
	t.special.EOS = lookupAny("<eos>", "</s>")
	t.special.Pad = lookupAny("<pad>")
	t.special.Unk = lookupAny(t.unkPiece)
	var cfg tokenizerConfig
	if siblingDir != "" {
		cfg = readTokenizerConfig(siblingDir)
	}
	t.resolveTurnMarkers()
	t.chatTemplate = cfg.ChatTemplate
	return nil
}

// preNode mirrors the tokenizer.json pre_tokenizer tree.
type preNode struct {
	Type             string            `json:"type"`
	Pattern          json.RawMessage   `json:"pattern"`
	Behavior         string            `json:"behavior"`
	Invert           bool              `json:"invert"`
	UseRegex         bool              `json:"use_regex"`
	AddPrefixSpace   bool              `json:"add_prefix_space"`
	IndividualDigits bool              `json:"individual_digits"`
	Pretokenizers    []json.RawMessage `json:"pretokenizers"`
}

type preAnalysis struct {
	name        string
	shape       splitShape
	maxDigits   int
	splitDigits bool
	seqDigits   bool
	decline     string
	seqSplits   []*regexp.Regexp
}

// analyzePreTokenizer classifies a tokenizer.json pre_tokenizer into one of the
// registered shapes. An unrecognised regex or unsupported node shape yields a
// non-empty decline rather than a guessed walker.
func analyzePreTokenizer(raw json.RawMessage) (preAnalysis, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return preAnalysis{name: "none", shape: shapeNone}, nil
	}
	var root preNode
	if err := json.Unmarshal(raw, &root); err != nil {
		return preAnalysis{}, fmt.Errorf("tokenizer: malformed pre_tokenizer: %w", err)
	}
	var (
		regexes              []string
		problems             []string
		stages               []preStage
		hasDigits            bool
		hasByteLevelUseRegex bool
		hasInverted          bool
	)
	var walk func(n preNode, depth int) error
	walk = func(n preNode, depth int) error {
		if depth > maxTokenizerJSONDepth {
			return fmt.Errorf("tokenizer: pre_tokenizer nesting exceeds %d levels", maxTokenizerJSONDepth)
		}
		stage := preStage{
			kind:       n.Type,
			behavior:   n.Behavior,
			invert:     n.Invert,
			individual: n.IndividualDigits,
			useRegex:   n.UseRegex,
			addPrefix:  n.AddPrefixSpace,
		}
		switch n.Type {
		case "Split":
			switch {
			case n.Invert:
				// "Removed + inverted" keeps the alternation matches and drops
				// the gaps between them. Every registered alternating shape
				// covers the whole string, so the result equals Isolated.
				if n.Behavior != "Removed" {
					problems = append(problems, fmt.Sprintf("inverted Split behavior %q", n.Behavior))
				} else {
					hasInverted = true
				}
			case n.Behavior != "" && n.Behavior != "Isolated":
				problems = append(problems, fmt.Sprintf("Split behavior %q", n.Behavior))
			}
			if len(n.Pattern) == 0 || string(n.Pattern) == "null" {
				problems = append(problems, "Split without a pattern")
			} else {
				var obj struct {
					Regex  string `json:"Regex"`
					String string `json:"String"`
				}
				if err := json.Unmarshal(n.Pattern, &obj); err == nil {
					switch {
					case obj.Regex != "":
						regexes = append(regexes, obj.Regex)
						stage.regex = obj.Regex
					case obj.String != "":
						problems = append(problems, "Split with a literal String pattern")
					default:
						problems = append(problems, "Split without a Regex pattern")
					}
				} else {
					var lit string
					if err := json.Unmarshal(n.Pattern, &lit); err == nil {
						switch {
						case strings.ContainsAny(lit, "\\[]()|+*?") && lit != "":
							regexes = append(regexes, lit)
							stage.regex = lit
						default:
							problems = append(problems, "Split with an unsupported pattern")
						}
					} else {
						return fmt.Errorf("tokenizer: malformed Split pattern: %w", err)
					}
				}
			}
		case "Digits":
			if n.IndividualDigits {
				hasDigits = true
			} else {
				// Digits(individual_digits=false) is only implemented by the
				// recognised Falcon pipeline; anything else would silently
				// skip a split.
				problems = append(problems, "Digits without individual_digits")
			}
		case "ByteLevel":
			if n.UseRegex {
				hasByteLevelUseRegex = true
			}
			if n.AddPrefixSpace {
				problems = append(problems, "ByteLevel add_prefix_space=true")
			}
		case "Punctuation":
			// Only the recognised Falcon pipeline implements this stage; any
			// other placement declines rather than dropping the split.
			problems = append(problems, "Punctuation pre-tokenizer outside the falcon pipeline")
		case "Sequence":
		default:
			problems = append(problems, fmt.Sprintf("unsupported pre-tokenizer node %q", n.Type))
		}
		if n.Type != "Sequence" {
			stages = append(stages, stage)
		}
		for _, sub := range n.Pretokenizers {
			var child preNode
			if err := json.Unmarshal(sub, &child); err != nil {
				return fmt.Errorf("tokenizer: malformed pre_tokenizer child: %w", err)
			}
			if err := walk(child, depth+1); err != nil {
				return err
			}
		}
		return nil
	}
	if err := walk(root, 0); err != nil {
		return preAnalysis{}, err
	}
	// A recognised multi-stage pipeline validates every stage itself, so it is
	// checked before the per-node problems that only apply outside it.
	if shape, name, splits, ok := detectSequencePipeline(stages); ok {
		return preAnalysis{
			name: name, shape: shape, seqSplits: splits,
			splitDigits: hasDigits, seqDigits: shape == shapeDeepSeek && hasDigits,
		}, nil
	}
	if len(problems) > 0 {
		return preAnalysis{shape: shapeUnknown, decline: "pre-tokenizer is not supported: " + strings.Join(problems, "; "), splitDigits: hasDigits}, nil
	}

	if len(regexes) > 0 {
		if len(regexes) > 1 {
			// Flint is the one supported multi-stage Split sequence.
			if len(regexes) == 3 && regexes[0] == `\p{N}{1,3}` &&
				regexes[1] == `[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+` &&
				classifySplit(regexes[2]) == shapeFlint {
				return preAnalysis{name: "flint", shape: shapeFlint, maxDigits: 3, splitDigits: hasDigits}, nil
			}
			return preAnalysis{shape: shapeUnknown, decline: fmt.Sprintf("pre-tokenizer has %d Split stages, which this build does not combine", len(regexes)), splitDigits: hasDigits}, nil
		}
		re := regexes[0]
		shape := classifySplit(re)
		if shape == shapeUnknown {
			why := "is not a supported alternation"
			if hasInverted {
				why = "is not a supported alternation and an inverted Split cannot be walked generically"
			}
			return preAnalysis{shape: shapeUnknown, decline: fmt.Sprintf("pre-tokenizer regex %q %s; token ids would differ from Hugging Face", re, why), splitDigits: hasDigits}, nil
		}
		maxDigits := digitRunCap(re)
		name := shape.String()
		switch {
		case shape == shapeQwen35:
			name = "qwen35"
		case shape == shapeCl100k && maxDigits == 1:
			name = "qwen2"
		case shape == shapeCl100k:
			name = "llama-bpe"
		case shape == shapeGPT2Original && hasDigits:
			name = "smollm"
		case shape == shapeGPT2Original:
			name = "gpt2"
		}
		return preAnalysis{name: name, shape: shape, maxDigits: maxDigits, splitDigits: hasDigits}, nil
	}
	if hasByteLevelUseRegex {
		name := "gpt2"
		if hasDigits {
			name = "smollm"
		}
		return preAnalysis{name: name, shape: shapeGPT2Original, splitDigits: hasDigits}, nil
	}
	if hasDigits {
		return preAnalysis{name: "mellum2", shape: shapeCl100k, maxDigits: 1, splitDigits: true}, nil
	}
	return preAnalysis{name: "none", shape: shapeNone}, nil
}

// tokenizerConfig is the subset of sibling files we read for special tokens,
// added tokens and the chat template.
type tokenizerConfig struct {
	BosToken     string
	EosToken     string
	PadToken     string
	UnkToken     string
	ChatTemplate string
	AddedTokens  []jsonAddedToken
}

func readTokenizerConfig(dir string) tokenizerConfig {
	var cfg tokenizerConfig
	// Read through the bounded regular-file helper: the sibling files sit next
	// to a downloaded model, and os.ReadFile would load an arbitrarily large
	// file (or block on a FIFO/device) before the size check.
	if raw, err := readFileBounded(filepath.Join(dir, "tokenizer_config.json"), 16<<20); err == nil {
		var m struct {
			BosToken           json.RawMessage           `json:"bos_token"`
			EosToken           json.RawMessage           `json:"eos_token"`
			PadToken           json.RawMessage           `json:"pad_token"`
			UnkToken           json.RawMessage           `json:"unk_token"`
			ChatTemplate       json.RawMessage           `json:"chat_template"`
			AddedTokensDecoder map[string]jsonAddedToken `json:"added_tokens_decoder"`
		}
		if json.Unmarshal(raw, &m) == nil {
			cfg.BosToken = tokenContent(m.BosToken)
			cfg.EosToken = tokenContent(m.EosToken)
			cfg.PadToken = tokenContent(m.PadToken)
			cfg.UnkToken = tokenContent(m.UnkToken)
			cfg.ChatTemplate = chatTemplateText(m.ChatTemplate)
			for idText, added := range m.AddedTokensDecoder {
				id, err := strconv.Atoi(idText)
				if err != nil || id < 0 || id > maxTokenID {
					continue
				}
				added.ID = int32(id)
				cfg.AddedTokens = append(cfg.AddedTokens, added)
			}
			slices.SortFunc(cfg.AddedTokens, func(a, b jsonAddedToken) int {
				return cmp.Compare(a.ID, b.ID)
			})
		}
	}
	if cfg.ChatTemplate == "" {
		if b, err := readFileBounded(filepath.Join(dir, "chat_template.jinja"), 4<<20); err == nil {
			cfg.ChatTemplate = string(b)
		}
	}
	return cfg
}

// tokenContent extracts the surface form from an HF token-config value, which
// is a JSON string, an {"content": "..."} object, or null.
func tokenContent(raw json.RawMessage) string {
	if len(raw) == 0 || string(raw) == "null" {
		return ""
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s
	}
	var obj struct {
		Content string `json:"content"`
	}
	if json.Unmarshal(raw, &obj) == nil {
		return obj.Content
	}
	return ""
}

// chatTemplateText handles both a plain template string and the named-template
// list form, choosing the "default" entry (or the first).
func chatTemplateText(raw json.RawMessage) string {
	if len(raw) == 0 || string(raw) == "null" {
		return ""
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s
	}
	var entries []struct {
		Name     string `json:"name"`
		Template string `json:"template"`
	}
	if json.Unmarshal(raw, &entries) == nil {
		for _, e := range entries {
			if e.Name == "default" && e.Template != "" {
				return e.Template
			}
		}
		for _, e := range entries {
			if e.Template != "" {
				return e.Template
			}
		}
	}
	return ""
}
