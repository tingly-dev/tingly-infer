package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"io"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"time"

	"github.com/hybridgroup/yzma/pkg/llama"
	"github.com/hybridgroup/yzma/pkg/mtmd"
)

// Behaviour baselines are raw completions, not chat prompts: the same tokens
// go through the same library, so a change points at llama.cpp, not at the
// model's template. The pinned baseline is recorded on one host and one thread
// count; logits are compared with a tolerance while token streams are exact.
const (
	chatPrompt   = "The capital of France is"
	embedText    = "The quick brown fox jumps over the lazy dog."
	visionPrompt = "<|im_start|>User: \nWhat color is this square? Answer with one word.<|im_end|>\n<|im_start|>Assistant:"
	greedyTokens = 16
	probeThreads = 4
	logitTol     = 0.05
	embedTol     = 1e-3
)

type logitSample struct {
	ID    int     `json:"id"`
	Logit float64 `json:"logit"`
}

type chatBaseline struct {
	ModelSHA256  string        `json:"model_sha256"`
	Prompt       string        `json:"prompt"`
	PromptTokens int           `json:"prompt_tokens"`
	Tokens       []int         `json:"tokens"`
	Text         string        `json:"text"`
	FirstArgmax  int           `json:"first_argmax"`
	Top          []logitSample `json:"first_top"`
	LogitsSum    float64       `json:"first_logits_sum"`
	LogitsL2     float64       `json:"first_logits_l2"`
}

type embedBaseline struct {
	ModelSHA256 string    `json:"model_sha256"`
	Text        string    `json:"text"`
	Dim         int       `json:"dim"`
	Norm        float64   `json:"norm"`
	Vector      []float64 `json:"vector"`
}

type visionBaseline struct {
	ModelSHA256     string `json:"model_sha256"`
	ProjectorSHA256 string `json:"projector_sha256"`
	Prompt          string `json:"prompt"`
	ImageSHA256     string `json:"image_sha256"`
	Tokens          []int  `json:"tokens"`
	Text            string `json:"text"`
}

type behaviorBaseline struct {
	Pin            string          `json:"pin"`
	Created        string          `json:"created"`
	Host           string          `json:"host"`
	Threads        int             `json:"threads"`
	LibraryVersion string          `json:"library_version,omitempty"`
	LibraryDir     string          `json:"library_dir,omitempty"`
	Chat           *chatBaseline   `json:"chat,omitempty"`
	Embed          *embedBaseline  `json:"embedding,omitempty"`
	Vision         *visionBaseline `json:"vision,omitempty"`
}

type behaviorPaths struct {
	Model  string
	Embed  string
	VLM    string
	MMProj string
}

type behaviorResult struct {
	Baseline *behaviorBaseline
	Current  *behaviorBaseline
	Errors   []string
}

func digestFile(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// runBehavior loads the candidate library once and records the same probes the
// committed baseline was recorded from. Optional probes are skipped when their
// weights are not configured.
func runBehavior(libDir string, paths behaviorPaths) (*behaviorBaseline, []string, error) {
	if err := llama.Load(libDir); err != nil {
		return nil, nil, fmt.Errorf("load candidate llama.cpp: %w", err)
	}
	if err := llama.Init(); err != nil {
		return nil, nil, fmt.Errorf("init candidate llama.cpp: %w", err)
	}
	mtmdReady := false
	var skips []string
	if paths.VLM != "" && paths.MMProj != "" {
		if err := mtmd.Load(libDir); err != nil {
			skips = append(skips, "vision: mtmd load: "+err.Error())
		} else {
			mtmdReady = true
		}
	}
	now := behaviorBaseline{
		Pin:            pinVersion,
		Created:        time.Now().UTC().Format("2006-01-02"),
		Host:           runtime.GOOS + "/" + runtime.GOARCH,
		Threads:        probeThreads,
		LibraryVersion: llama.Version(),
		LibraryDir:     filepath.Base(filepath.Clean(libDir)),
	}
	if paths.Model == "" {
		skips = append(skips, "chat: no -model / TINGLY_QWEN")
	} else {
		chat, err := probeChat(paths.Model)
		if err != nil {
			return nil, skips, err
		}
		now.Chat = chat
	}
	if paths.Embed == "" {
		skips = append(skips, "embedding: no -embed-model / TINGLY_EMBED")
	} else {
		emb, err := probeEmbedding(paths.Embed)
		if err != nil {
			skips = append(skips, "embedding: "+err.Error())
		} else {
			now.Embed = emb
		}
	}
	if paths.VLM == "" || paths.MMProj == "" {
		skips = append(skips, "vision: no -vlm-model + -mmproj / TINGLY_VLM + TINGLY_MMPROJ")
	} else if mtmdReady {
		vis, err := probeVision(paths.VLM, paths.MMProj)
		if err != nil {
			skips = append(skips, "vision: "+err.Error())
		} else {
			now.Vision = vis
		}
	}
	return &now, skips, nil
}

func contextParams(nCtx, nBatch int) llama.ContextParams {
	p := llama.ContextDefaultParams()
	p.NCtx = uint32(nCtx)
	p.NBatch = uint32(nBatch)
	p.NUbatch = p.NBatch
	p.NSeqMax = 1
	p.NThreads = probeThreads
	p.NThreadsBatch = probeThreads
	return p
}

func probeChat(modelPath string) (*chatBaseline, error) {
	model, err := llama.ModelLoadFromFile(modelPath, llama.ModelDefaultParams())
	if err != nil {
		return nil, fmt.Errorf("chat model: %w", err)
	}
	defer llama.ModelFree(model)
	vocab := llama.ModelGetVocab(model)
	nVocab := int(llama.VocabNTokens(vocab))
	ctx, err := llama.InitFromModel(model, contextParams(1024, 1024))
	if err != nil {
		return nil, fmt.Errorf("chat context: %w", err)
	}
	defer llama.Free(ctx)

	toks := llama.Tokenize(vocab, chatPrompt, true, false)
	if len(toks) == 0 {
		return nil, errors.New("chat prompt tokenized to nothing")
	}
	logits, err := decodeTokens(ctx, toks, nVocab)
	if err != nil {
		return nil, err
	}
	if !allFinite(logits) {
		return nil, errors.New("chat logits contain NaN or Inf")
	}
	first := append([]float32(nil), logits...)
	argmax := argmaxOf(first)
	top := topK(first, 16)
	sum, l2 := logitStats(first)

	var generated []llama.Token
	next := llama.Token(argmax)
	for i := 0; i < greedyTokens; i++ {
		generated = append(generated, next)
		if llama.VocabIsEOG(vocab, next) {
			break
		}
		logits, err = decodeTokens(ctx, []llama.Token{next}, nVocab)
		if err != nil {
			return nil, err
		}
		if !allFinite(logits) {
			return nil, errors.New("chat logits contain NaN or Inf")
		}
		next = llama.Token(argmaxOf(logits))
	}
	sha, err := digestFile(modelPath)
	if err != nil {
		return nil, err
	}
	return &chatBaseline{
		ModelSHA256:  sha,
		Prompt:       chatPrompt,
		PromptTokens: len(toks),
		Tokens:       tokenInts(generated),
		Text:         llama.Detokenize(vocab, generated, false, false),
		FirstArgmax:  argmax,
		Top:          top,
		LogitsSum:    sum,
		LogitsL2:     l2,
	}, nil
}

func decodeTokens(ctx llama.Context, toks []llama.Token, nVocab int) ([]float32, error) {
	code, err := llama.Decode(ctx, llama.BatchGetOne(toks))
	runtime.KeepAlive(toks)
	if err != nil {
		return nil, err
	}
	if code != 0 {
		return nil, fmt.Errorf("decode returned %d", code)
	}
	return llama.GetLogitsIth(ctx, -1, nVocab)
}

func argmaxOf(logits []float32) int {
	best := 0
	// Prefer the lowest id on ties so a tie is reproducible.
	for i, v := range logits {
		if v > logits[best] {
			best = i
		}
	}
	return best
}

func topK(logits []float32, k int) []logitSample {
	idx := make([]int, len(logits))
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(i, j int) bool {
		if logits[idx[i]] == logits[idx[j]] {
			return idx[i] < idx[j]
		}
		return logits[idx[i]] > logits[idx[j]]
	})
	if k > len(idx) {
		k = len(idx)
	}
	out := make([]logitSample, k)
	for i := 0; i < k; i++ {
		out[i] = logitSample{ID: idx[i], Logit: float64(logits[idx[i]])}
	}
	return out
}

func logitStats(logits []float32) (sum, l2 float64) {
	for _, v := range logits {
		sum += float64(v)
		l2 += float64(v) * float64(v)
	}
	return sum, math.Sqrt(l2)
}

func tokenInts(toks []llama.Token) []int {
	out := make([]int, len(toks))
	for i, t := range toks {
		out[i] = int(t)
	}
	return out
}

func probeEmbedding(modelPath string) (*embedBaseline, error) {
	model, err := llama.ModelLoadFromFile(modelPath, llama.ModelDefaultParams())
	if err != nil {
		return nil, fmt.Errorf("embedding model: %w", err)
	}
	defer llama.ModelFree(model)
	vocab := llama.ModelGetVocab(model)
	toks := llama.Tokenize(vocab, embedText, true, false)
	if len(toks) == 0 {
		return nil, errors.New("embedding text tokenized to nothing")
	}
	nCtx := max(256, len(toks))
	p := contextParams(nCtx, nCtx)
	p.Embeddings = 1
	ctx, err := llama.InitFromModel(model, p)
	if err != nil {
		return nil, fmt.Errorf("embedding context: %w", err)
	}
	defer llama.Free(ctx)
	pooling := llama.GetPoolingType(ctx)
	if pooling == llama.PoolingTypeNone || pooling == llama.PoolingTypeUnspecified {
		return nil, fmt.Errorf("model has no pooling type (%d)", pooling)
	}
	batch := llama.BatchInit(int32(len(toks)), 0, 1)
	defer llama.BatchFree(batch)
	for i, tok := range toks {
		if err := batch.Add(tok, llama.Pos(i), []llama.SeqId{0}, i == len(toks)-1); err != nil {
			return nil, err
		}
	}
	var code int32
	if llama.ModelHasEncoder(model) {
		code, err = llama.Encode(ctx, batch)
	} else {
		code, err = llama.Decode(ctx, batch)
	}
	runtime.KeepAlive(toks)
	if err != nil || code != 0 {
		return nil, fmt.Errorf("embed %d (%v)", code, err)
	}
	nEmbd := int(llama.ModelNEmbd(model))
	vec, err := llama.GetEmbeddingsSeq(ctx, 0, int32(nEmbd))
	if err != nil || len(vec) != nEmbd {
		return nil, fmt.Errorf("embedding vector (%v, len %d want %d)", err, len(vec), nEmbd)
	}
	norm := float64(l2Norm(vec))
	if norm == 0 {
		return nil, errors.New("embedding has zero norm")
	}
	out := make([]float64, len(vec))
	var sq float64
	for i, v := range vec {
		f := float64(v) / norm
		if math.IsNaN(f) || math.IsInf(f, 0) {
			return nil, errors.New("embedding contains NaN or Inf")
		}
		out[i] = f
		sq += f * f
	}
	sha, err := digestFile(modelPath)
	if err != nil {
		return nil, err
	}
	return &embedBaseline{
		ModelSHA256: sha,
		Text:        embedText,
		Dim:         nEmbd,
		Norm:        math.Sqrt(sq),
		Vector:      out,
	}, nil
}

func allFinite(vec []float32) bool {
	for _, v := range vec {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return false
		}
	}
	return true
}

func l2Norm(vec []float32) float32 {
	var sum float64
	for _, v := range vec {
		sum += float64(v) * float64(v)
	}
	return float32(math.Sqrt(sum))
}

func probeVision(modelPath, projector string) (*visionBaseline, error) {
	model, err := llama.ModelLoadFromFile(modelPath, llama.ModelDefaultParams())
	if err != nil {
		return nil, fmt.Errorf("vision model: %w", err)
	}
	defer llama.ModelFree(model)
	mctx, err := mtmd.InitFromFile(projector, model, mtmd.ContextParamsDefault())
	if err != nil {
		return nil, fmt.Errorf("projector: %w", err)
	}
	defer mtmd.Free(mctx)
	if !mtmd.SupportVision(mctx) {
		return nil, errors.New("projector does not support vision")
	}
	img := redSquarePNG()
	bitmap := mtmd.BitmapInitFromBuf(mctx, &img[0], uint64(len(img)), false, mtmd.InitOptDefault())
	if bitmap.Bitmap == 0 {
		return nil, errors.New("projector could not decode the image")
	}
	defer mtmd.BitmapFree(bitmap.Bitmap)
	before := mtmd.NewInputText("<|im_start|>User: \n", false, false)
	after := mtmd.NewInputText("What color is this square? Answer with one word.<|im_end|>\n<|im_start|>Assistant:", false, false)
	parts := []*mtmd.InputPart{
		mtmd.NewInputTextPart(before),
		mtmd.NewInputBitmapPart(bitmap.Bitmap),
		mtmd.NewInputTextPart(after),
	}
	chunks := mtmd.InputChunksInit()
	defer mtmd.InputChunksFree(chunks)
	if code := mtmd.TokenizeFromParts(mctx, chunks, parts, false); code != 0 {
		return nil, fmt.Errorf("mtmd tokenize %d", code)
	}
	runtime.KeepAlive(img)
	ctx, err := llama.InitFromModel(model, contextParams(4096, 2048))
	if err != nil {
		return nil, fmt.Errorf("vision context: %w", err)
	}
	defer llama.Free(ctx)
	var nPast llama.Pos
	if code := mtmd.HelperEvalChunks(mctx, ctx, chunks, 0, 0, 2048, true, &nPast); code != 0 {
		return nil, fmt.Errorf("mtmd eval %d", code)
	}
	logits, err := llama.GetLogitsIth(ctx, -1, int(llama.VocabNTokens(llama.ModelGetVocab(model))))
	if err != nil || len(logits) == 0 {
		return nil, fmt.Errorf("vision logits (%v)", err)
	}
	if !allFinite(logits) {
		return nil, errors.New("vision logits contain NaN or Inf")
	}
	vocab := llama.ModelGetVocab(model)
	var generated []llama.Token
	next := llama.Token(argmaxOf(logits))
	for i := 0; i < greedyTokens; i++ {
		generated = append(generated, next)
		if llama.VocabIsEOG(vocab, next) {
			break
		}
		if _, err := decodeTokens(ctx, []llama.Token{next}, int(llama.VocabNTokens(vocab))); err != nil {
			return nil, err
		}
		logits, err = llama.GetLogitsIth(ctx, -1, int(llama.VocabNTokens(vocab)))
		if err != nil || len(logits) == 0 {
			return nil, fmt.Errorf("vision logits (%v)", err)
		}
		if !allFinite(logits) {
			return nil, errors.New("vision logits contain NaN or Inf")
		}
		next = llama.Token(argmaxOf(logits))
	}
	modelSHA, err := digestFile(modelPath)
	if err != nil {
		return nil, err
	}
	projSHA, err := digestFile(projector)
	if err != nil {
		return nil, err
	}
	imgSHA := sha256.Sum256(img)
	return &visionBaseline{
		ModelSHA256:     modelSHA,
		ProjectorSHA256: projSHA,
		Prompt:          visionPrompt,
		ImageSHA256:     hex.EncodeToString(imgSHA[:]),
		Tokens:          tokenInts(generated),
		Text:            llama.Detokenize(vocab, generated, false, false),
	}, nil
}

func redSquarePNG() []byte {
	img := image.NewRGBA(image.Rect(0, 0, 128, 128))
	for y := 0; y < 128; y++ {
		for x := 0; x < 128; x++ {
			img.Set(x, y, color.RGBA{R: 220, G: 30, B: 30, A: 255})
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		panic(err)
	}
	return buf.Bytes()
}

func writeBaseline(path string, b *behaviorBaseline) error {
	data, err := json.MarshalIndent(b, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		return err
	}
	return os.WriteFile(path, data, 0644)
}

// behaviour diff
type behaviorCheck struct {
	Status string   `json:"status"` // PASS, DRIFT, FAIL, SKIP, NO_BASELINE
	Detail string   `json:"detail"`
	Notes  []string `json:"notes,omitempty"`
}

func compareBehavior(want, got *behaviorBaseline) map[string]behaviorCheck {
	out := map[string]behaviorCheck{}
	out["chat"] = compareChat(want.Chat, got.Chat)
	out["embedding"] = compareEmbedding(want.Embed, got.Embed)
	out["vision"] = compareVision(want.Vision, got.Vision)
	return out
}

func compareChat(want, got *chatBaseline) behaviorCheck {
	if want == nil || got == nil {
		return behaviorCheck{Status: "NO_BASELINE", Detail: "chat baseline or probe missing"}
	}
	if want.ModelSHA256 != got.ModelSHA256 {
		return behaviorCheck{Status: "SKIP", Detail: "different chat weight: baseline " + short(want.ModelSHA256) + ", probe " + short(got.ModelSHA256)}
	}
	if want.FirstArgmax != got.FirstArgmax {
		return behaviorCheck{Status: "FAIL", Detail: fmt.Sprintf("first-token argmax %d, baseline %d", got.FirstArgmax, want.FirstArgmax)}
	}
	if !slicesEqual(want.Tokens, got.Tokens) {
		return behaviorCheck{Status: "FAIL", Detail: fmt.Sprintf("greedy tokens diverge: %s", tokenDelta(want.Tokens, got.Tokens))}
	}
	c := behaviorCheck{Status: "PASS", Detail: fmt.Sprintf("%d greedy tokens identical, first argmax %d", len(got.Tokens), got.FirstArgmax)}
	maxDelta, missing := compareTop(want.Top, got.Top)
	c.Notes = append(c.Notes, fmt.Sprintf("top-16 logits: max delta %.6f", maxDelta))
	if missing > 0 {
		c.Notes = append(c.Notes, fmt.Sprintf("%d baseline top-token ids not in probe top-16", missing))
		c.Status = "DRIFT"
	}
	if maxDelta > logitTol {
		c.Status = "DRIFT"
		c.Detail += fmt.Sprintf("; logits moved %.4f > %.4f", maxDelta, logitTol)
	}
	if d := math.Abs(want.LogitsL2 - got.LogitsL2); d > logitTol*10 {
		c.Notes = append(c.Notes, fmt.Sprintf("logits L2 delta %.6f", d))
	}
	return c
}

func compareTop(want, got []logitSample) (maxDelta float64, missing int) {
	byID := map[int]float64{}
	for _, s := range got {
		byID[s.ID] = s.Logit
	}
	for _, s := range want {
		v, ok := byID[s.ID]
		if !ok {
			missing++
			continue
		}
		if math.IsNaN(v) || math.IsNaN(s.Logit) || math.IsInf(v, 0) || math.IsInf(s.Logit, 0) {
			missing++
			continue
		}
		if d := math.Abs(v - s.Logit); d > maxDelta {
			maxDelta = d
		}
	}
	return maxDelta, missing
}

func compareEmbedding(want, got *embedBaseline) behaviorCheck {
	if want == nil || got == nil {
		return behaviorCheck{Status: "NO_BASELINE", Detail: "embedding baseline or probe missing"}
	}
	if want.ModelSHA256 != got.ModelSHA256 {
		return behaviorCheck{Status: "SKIP", Detail: "different embedding weight: baseline " + short(want.ModelSHA256) + ", probe " + short(got.ModelSHA256)}
	}
	if len(want.Vector) != len(got.Vector) {
		return behaviorCheck{Status: "FAIL", Detail: fmt.Sprintf("embedding dimension %d, baseline %d", len(got.Vector), len(want.Vector))}
	}
	var dot, na, nb, maxDelta float64
	for i := range want.Vector {
		a, b := want.Vector[i], got.Vector[i]
		if math.IsNaN(a) || math.IsInf(a, 0) || math.IsNaN(b) || math.IsInf(b, 0) {
			return behaviorCheck{Status: "FAIL", Detail: fmt.Sprintf("non-finite embedding component at %d", i)}
		}
		dot += a * b
		na += a * a
		nb += b * b
		if d := math.Abs(a - b); d > maxDelta {
			maxDelta = d
		}
	}
	cos := dot / (math.Sqrt(na) * math.Sqrt(nb))
	if math.IsNaN(cos) || math.IsInf(cos, 0) || math.IsNaN(maxDelta) || math.IsInf(maxDelta, 0) {
		return behaviorCheck{Status: "FAIL", Detail: "embedding cosine or delta is not finite"}
	}
	c := behaviorCheck{Status: "PASS", Detail: fmt.Sprintf("dim %d, cosine %.8f, max delta %.6f", len(got.Vector), cos, maxDelta)}
	if cos < 0.9999 || maxDelta > embedTol {
		c.Status = "FAIL"
		c.Detail = fmt.Sprintf("embedding moved: cosine %.8f (< 0.9999), max delta %.6f (> %.6f)", cos, maxDelta, embedTol)
	} else if maxDelta > 1e-4 {
		c.Status = "DRIFT"
	}
	return c
}

func compareVision(want, got *visionBaseline) behaviorCheck {
	if want == nil || got == nil {
		return behaviorCheck{Status: "NO_BASELINE", Detail: "vision baseline or probe missing"}
	}
	if want.ModelSHA256 != got.ModelSHA256 || want.ProjectorSHA256 != got.ProjectorSHA256 {
		return behaviorCheck{Status: "SKIP", Detail: "different vision weights"}
	}
	if !slicesEqual(want.Tokens, got.Tokens) {
		return behaviorCheck{Status: "FAIL", Detail: fmt.Sprintf("vision tokens diverge: %s", tokenDelta(want.Tokens, got.Tokens))}
	}
	return behaviorCheck{Status: "PASS", Detail: fmt.Sprintf("%d vision tokens identical (%q)", len(got.Tokens), got.Text)}
}

func slicesEqual(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func tokenDelta(want, got []int) string {
	for i := 0; i < len(want) && i < len(got); i++ {
		if want[i] != got[i] {
			return fmt.Sprintf("position %d: probe %d, baseline %d (probe head %v)", i, got[i], want[i], head(got, 8))
		}
	}
	return fmt.Sprintf("length %d, baseline %d (probe head %v)", len(got), len(want), head(got, 8))
}

func head(v []int, n int) []int {
	if len(v) < n {
		return v
	}
	return v[:n]
}

func short(sha string) string {
	if len(sha) > 12 {
		return sha[:12]
	}
	return sha
}
