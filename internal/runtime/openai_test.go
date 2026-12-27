package runtime

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"math"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/chat"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/generation"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/sampling"
	"github.com/tingly-dev/tingly-infer/tokenizer"
)

// byteTokenizer is a byte-level BPE vocabulary: ids 0-255 are raw bytes,
// 256/257 are the ChatML markers and 258 is one merge of two control bytes
// that keeps the encoder enabled. It drives the real generation path with a
// scripted decoder instead of model weights.
func byteTokenizer(t testing.TB) *tokenizer.Tokenizer {
	t.Helper()
	// GPT-2 bytes_to_unicode: printable bytes map to themselves, the others
	// to code points from 256 upwards.
	vocab := map[string]int{}
	n := 0
	for b := range 256 {
		r := rune(b)
		if !(b >= '!' && b <= '~' || b >= 0xA1 && b <= 0xAC || b >= 0xAE) {
			r = rune(256 + n)
			n++
		}
		vocab[string(r)] = b
	}
	vocab["Āā"] = 258
	doc := map[string]any{
		"model":         map[string]any{"type": "BPE", "vocab": vocab, "merges": []string{"Ā ā"}},
		"decoder":       map[string]any{"type": "ByteLevel"},
		"pre_tokenizer": map[string]any{"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
		"added_tokens": []map[string]any{
			{"id": 256, "content": "<|im_start|>", "special": true},
			{"id": 257, "content": "<|im_end|>", "special": true},
		},
	}
	raw, _ := json.Marshal(doc)
	tok, err := tokenizer.LoadJSONBytes(raw)
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

const endOfTurn = 257

// fakeDecoder replays a scripted answer one byte per token. With a logit
// processor (structured output) it instead picks the best token the grammar
// allows from a fixed preference, so the grammar alone decides validity.
type fakeDecoder struct {
	mu     sync.Mutex
	script string
	params generation.Sampling
	prompt []int
	yields int
	limit  int
}

// Closing quotes and brackets rank first so documents finish quickly.
var preference = map[byte]float32{'"': 10, '}': 9, ']': 8, '0': 7, '1': 7, ',': 4, ':': 4, '{': 3, '[': 3, 'a': 2, ' ': 1}

func (f *fakeDecoder) decode(ctx context.Context, ids []int, limit int, _ cache.State, params generation.Sampling, yield func(sampling.Result) error) (int, error) {
	f.mu.Lock()
	f.params, f.prompt, f.yields, f.limit = params, slices.Clone(ids), 0, limit
	script := f.script
	f.mu.Unlock()
	var generated []int
	for i := range limit {
		id := endOfTurn
		if params.LogitProcessor != nil {
			logits := make([]float32, endOfTurn+2)
			for b, score := range preference {
				logits[b] = score
			}
			logits[endOfTurn] = 6
			params.LogitProcessor(generated, logits)
			id = 0
			for j, v := range logits {
				if v > logits[id] {
					id = j
				}
			}
			if math.IsInf(float64(logits[id]), -1) {
				return 0, errors.New("grammar masked every token")
			}
		} else if i < len(script) {
			id = int(script[i])
		}
		if slices.Contains(params.StopIDs, id) {
			break
		}
		info := sampling.Result{ID: id}
		if params.Logprobs {
			info.Logprob = -0.25
			for k := range params.TopLogprobs {
				info.Top = append(info.Top, sampling.TokenLogprob{ID: 'a' + k, Logprob: -float64(k + 1)})
			}
		}
		f.mu.Lock()
		f.yields++
		f.mu.Unlock()
		if err := yield(info); err != nil {
			if errors.Is(err, contracts.ErrHalt) {
				break
			}
			return 0, err
		}
		generated = append(generated, id)
	}
	return 0, ctx.Err()
}

func fakeModel(t testing.TB, script string) (*generation.Model, *fakeDecoder) {
	tok := byteTokenizer(t)
	m := generation.Prepare(model.Spec{Info: model.Info{ID: "fake"}, Tokens: tok, Format: chat.ChatML()}, 1024, nil)
	f := &fakeDecoder{script: script}
	m.Decode, m.VocabSize, m.Logprobs = f.decode, endOfTurn+2, true
	return m, f
}

func post(h http.Handler, body string) *httptest.ResponseRecorder {
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body)))
	return w
}

func request(fields string) string {
	if fields != "" {
		fields = "," + fields
	}
	return `{"model":"fake","messages":[{"role":"user","content":"hi"}]` + fields + `}`
}

type completion struct {
	Choices []struct {
		FinishReason string `json:"finish_reason"`
		Message      struct {
			Content *string `json:"content"`
		} `json:"message"`
		Logprobs *struct {
			Content []struct {
				Token   string  `json:"token"`
				Logprob float64 `json:"logprob"`
				Bytes   []int   `json:"bytes"`
				Top     []struct {
					Token string `json:"token"`
				} `json:"top_logprobs"`
			} `json:"content"`
		} `json:"logprobs"`
	} `json:"choices"`
	Usage struct {
		Completion int `json:"completion_tokens"`
	} `json:"usage"`
}

func decodeCompletion(t *testing.T, w *httptest.ResponseRecorder) completion {
	t.Helper()
	var c completion
	if w.Code != 200 || json.Unmarshal(w.Body.Bytes(), &c) != nil || len(c.Choices) != 1 || c.Choices[0].Message.Content == nil {
		t.Fatalf("%d %s", w.Code, w.Body)
	}
	return c
}

// Every rejected field yields an OpenAI error object with a 4xx status, not
// a silently different generation.
func TestOpenAIRejections(t *testing.T) {
	m, f := fakeModel(t, "ok")
	h := chatHandler("fake", 1, m.Chat)
	noLogprobs, _ := fakeModel(t, "ok")
	noLogprobs.Logprobs = false
	for _, tc := range []struct {
		name, body, param, code string
		status                  int
		handler                 http.Handler
	}{
		{name: "n", body: request(`"n":2`), param: "n"},
		{name: "unknown field", body: request(`"store":true`), param: "store", code: "unsupported_parameter"},
		{name: "legacy functions", body: request(`"functions":[]`), param: "functions", code: "unsupported_parameter"},
		{name: "stop type", body: request(`"stop":3`), param: "stop"},
		{name: "stop empty", body: request(`"stop":""`)},
		{name: "stop count", body: request(`"stop":["a","b","c","d","e"]`)},
		{name: "format type", body: request(`"response_format":{"type":"xml"}`), param: "response_format"},
		{name: "schema missing", body: request(`"response_format":{"type":"json_schema"}`), param: "response_format"},
		{name: "schema unsupported", body: request(`"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"type":"object","patternProperties":{"a":{}}}}}`)},
		{name: "format with tools", body: request(`"response_format":{"type":"json_object"},"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}]`)},
		{name: "logprobs stream", body: request(`"logprobs":true,"stream":true`), param: "logprobs"},
		{name: "logprobs backend", body: request(`"logprobs":true`), handler: chatHandler("fake", 1, noLogprobs.Chat)},
		{name: "top logprobs alone", body: request(`"top_logprobs":2`)},
		{name: "top logprobs range", body: request(`"logprobs":true,"top_logprobs":21`)},
		{name: "presence penalty", body: request(`"presence_penalty":2.5`)},
		{name: "bias key", body: request(`"logit_bias":{"x":1}`), param: "logit_bias"},
		{name: "bias token", body: request(`"logit_bias":{"99999":1}`)},
		{name: "bias value", body: request(`"logit_bias":{"1":101}`)},
		{name: "two limits", body: request(`"max_tokens":3,"max_completion_tokens":3`), param: "max_completion_tokens"},
		{name: "stream options", body: request(`"stream_options":{"include_usage":true}`), param: "stream_options"},
		{name: "image part", body: `{"model":"fake","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]}`},
		{name: "model", body: `{"model":"other","messages":[{"role":"user","content":"hi"}]}`, status: 404, param: "model", code: "model_not_found"},
		{name: "wrong type", body: request(`"temperature":"hot"`), param: "temperature"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			handler := h
			if tc.handler != nil {
				handler = tc.handler
			}
			f.yields = 0
			w := post(handler, tc.body)
			want := tc.status
			if want == 0 {
				want = 400
			}
			var body struct {
				Error map[string]any `json:"error"`
			}
			if w.Code != want || json.Unmarshal(w.Body.Bytes(), &body) != nil || body.Error["message"] == "" || body.Error["type"] == nil {
				t.Fatalf("%d %s", w.Code, w.Body)
			}
			for _, key := range []string{"message", "type", "param", "code"} {
				if _, ok := body.Error[key]; !ok {
					t.Fatalf("error lacks %s: %s", key, w.Body)
				}
			}
			if tc.param != "" && body.Error["param"] != tc.param {
				t.Fatalf("param %v, want %s", body.Error["param"], tc.param)
			}
			if tc.code != "" && body.Error["code"] != tc.code {
				t.Fatalf("code %v, want %s", body.Error["code"], tc.code)
			}
			if f.yields != 0 {
				t.Fatal("rejected request reached the decoder")
			}
		})
	}
}

// Accepted fields reach the sampler unchanged.
func TestOpenAIPassThrough(t *testing.T) {
	m, f := fakeModel(t, "hello")
	h := chatHandler("fake", 1, m.Chat)
	for _, tc := range []struct {
		name, fields string
		check        func(generation.Sampling) bool
	}{
		{"seed", `"seed":42,"temperature":0.7`, func(p generation.Sampling) bool { return p.Seed == 42 && p.Temperature == 0.7 }},
		{"penalties", `"presence_penalty":0.5,"frequency_penalty":-1`, func(p generation.Sampling) bool {
			return p.PresencePenalty == 0.5 && p.FrequencyPenalty == -1
		}},
		{"logit bias", `"logit_bias":{"104":-100,"7":5}`, func(p generation.Sampling) bool { return p.LogitBias[104] == -100 && p.LogitBias[7] == 5 }},
		{"user ignored", `"user":"someone"`, func(p generation.Sampling) bool { return true }},
		{"n=1", `"n":1`, func(p generation.Sampling) bool { return true }},
		{"text format", `"response_format":{"type":"text"}`, func(p generation.Sampling) bool { return p.LogitProcessor == nil }},
		{"null stop", `"stop":null`, func(p generation.Sampling) bool { return true }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := decodeCompletion(t, post(h, request(tc.fields)))
			if *c.Choices[0].Message.Content != "hello" || !tc.check(f.params) {
				t.Fatalf("%+v %+v", c, f.params)
			}
		})
	}

	// Without seed each request draws a new one, as OpenAI sampling does.
	seeds := map[int64]bool{}
	for range 3 {
		decodeCompletion(t, post(h, request(`"temperature":1`)))
		seeds[f.params.Seed] = true
	}
	if len(seeds) < 2 {
		t.Fatal("seed defaulted to a constant")
	}

	// max_completion_tokens aliases max_tokens and limits the decoder.
	c := decodeCompletion(t, post(h, request(`"max_completion_tokens":3`)))
	if *c.Choices[0].Message.Content != "hel" || c.Choices[0].FinishReason != "length" || c.Usage.Completion != 3 {
		t.Fatalf("%+v", c)
	}

	// Text parts and the developer role map onto the template's string turns.
	w := post(h, `{"model":"fake","messages":[{"role":"developer","content":"be brief"},{"role":"user","content":[{"type":"text","text":"he"},{"type":"text","text":"llo"}]}]}`)
	decodeCompletion(t, w)
	prompt := string(bytesOf(f.prompt))
	if !strings.Contains(prompt, "system\nbe brief") || !strings.Contains(prompt, "user\nhello") {
		t.Fatalf("prompt %q", prompt)
	}
}

func bytesOf(ids []int) []byte {
	var out []byte
	for _, id := range ids {
		if id < 256 {
			out = append(out, byte(id))
		}
	}
	return out
}

func TestOpenAIStop(t *testing.T) {
	for _, tc := range []struct {
		name, script, stop, want string
		halted                   bool
	}{
		{"string", "Hello ENDworld", `"END"`, "Hello ", true},
		{"earliest of many", "one two three", `["three","two"]`, "one ", true},
		{"partial prefix released", "Hello ENxEND tail", `["END"]`, "Hello ENx", true},
		{"at start", "ENDtext", `"END"`, "", true},
		{"no match keeps held tail", "Hello EN", `"END"`, "Hello EN", false},
		{"multibyte", "价格：100元。其余", `"元"`, "价格：100", true},
	} {
		for _, stream := range []bool{false, true} {
			t.Run(tc.name, func(t *testing.T) {
				m, f := fakeModel(t, tc.script)
				h := chatHandler("fake", 1, m.Chat)
				fields := `"stop":` + tc.stop
				if stream {
					fields += `,"stream":true`
				}
				w := post(h, request(fields))
				var text, reason string
				if stream {
					text, reason = readStream(t, w)
				} else {
					c := decodeCompletion(t, w)
					text, reason = *c.Choices[0].Message.Content, c.Choices[0].FinishReason
				}
				if text != tc.want || reason != "stop" {
					t.Fatalf("got %q %s", text, reason)
				}
				if tc.halted && f.yields >= len(tc.script) {
					t.Fatalf("decoder ran past the stop sequence: %d", f.yields)
				}
			})
		}
	}
}

// readStream returns the concatenated deltas and the finish reason, and
// checks that no delta carries a byte past the expected text.
func readStream(t *testing.T, w *httptest.ResponseRecorder) (string, string) {
	t.Helper()
	if w.Code != 200 || w.Header().Get("Content-Type") != "text/event-stream" {
		t.Fatalf("%d %s", w.Code, w.Body)
	}
	var text strings.Builder
	reason := ""
	done := false
	sc := bufio.NewScanner(strings.NewReader(w.Body.String()))
	for sc.Scan() {
		data, ok := strings.CutPrefix(sc.Text(), "data: ")
		if !ok {
			continue
		}
		if data == "[DONE]" {
			done = true
			continue
		}
		var chunk struct {
			Choices []struct {
				Delta struct {
					Content string `json:"content"`
				} `json:"delta"`
				FinishReason *string `json:"finish_reason"`
			} `json:"choices"`
		}
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			t.Fatal(err, data)
		}
		for _, c := range chunk.Choices {
			text.WriteString(c.Delta.Content)
			if c.FinishReason != nil {
				reason = *c.FinishReason
			}
		}
	}
	if !done {
		t.Fatalf("stream not terminated: %s", w.Body)
	}
	return text.String(), reason
}

func TestOpenAIStreamUsage(t *testing.T) {
	m, _ := fakeModel(t, "abc")
	h := chatHandler("fake", 1, m.Chat)
	for _, include := range []bool{false, true} {
		fields := `"stream":true`
		if include {
			fields += `,"stream_options":{"include_usage":true}`
		}
		w := post(h, request(fields))
		if text, _ := readStream(t, w); text != "abc" {
			t.Fatal(text)
		}
		frames := strings.Split(strings.TrimSpace(w.Body.String()), "\n\n")
		last := frames[len(frames)-2]
		has := strings.Contains(last, `"usage"`) && strings.Contains(last, `"choices":[]`) && strings.Contains(last, `"completion_tokens":3`)
		if has != include || (!include && strings.Contains(w.Body.String(), `"usage"`)) {
			t.Fatalf("include_usage=%v: %s", include, w.Body)
		}
	}
}

func TestOpenAIResponseFormat(t *testing.T) {
	schema := `{"type":"object","properties":{"answer":{"type":"string"},"count":{"type":"integer"},"tags":{"type":"array","items":{"type":"string"}}},"required":["answer","count","tags"],"additionalProperties":false}`
	for _, tc := range []struct {
		name, format string
		check        func(string) error
	}{
		{"json_object", `{"type":"json_object"}`, func(s string) error {
			var v map[string]any
			return json.Unmarshal([]byte(s), &v)
		}},
		{"json_schema", `{"type":"json_schema","json_schema":{"name":"reply","strict":true,"schema":` + schema + `}}`, func(s string) error {
			var v struct {
				Answer *string   `json:"answer"`
				Count  *int      `json:"count"`
				Tags   *[]string `json:"tags"`
			}
			d := json.NewDecoder(strings.NewReader(s))
			d.DisallowUnknownFields()
			if err := d.Decode(&v); err != nil {
				return err
			}
			if v.Answer == nil || v.Count == nil || v.Tags == nil {
				return errors.New("missing required property")
			}
			return nil
		}},
	} {
		for _, stream := range []bool{false, true} {
			t.Run(tc.name, func(t *testing.T) {
				// The script is not JSON: only the grammar can make the answer valid.
				m, f := fakeModel(t, "Sure! here you go")
				h := chatHandler("fake", 1, m.Chat)
				fields := `"max_tokens":200,"response_format":` + tc.format
				if stream {
					fields += `,"stream":true`
				}
				w := post(h, request(fields))
				var text, reason string
				if stream {
					text, reason = readStream(t, w)
				} else {
					c := decodeCompletion(t, w)
					text, reason = *c.Choices[0].Message.Content, c.Choices[0].FinishReason
				}
				t.Logf("structured answer %q", text)
				if err := tc.check(text); err != nil || reason != "stop" || f.params.LogitProcessor == nil {
					t.Fatalf("%q %s: %v", text, reason, err)
				}
			})
		}
	}
}

func TestOpenAILogprobs(t *testing.T) {
	m, _ := fakeModel(t, "hi there")
	h := chatHandler("fake", 1, m.Chat)
	c := decodeCompletion(t, post(h, request(`"logprobs":true,"top_logprobs":2,"stop":" there"`)))
	lp := c.Choices[0].Logprobs
	if *c.Choices[0].Message.Content != "hi" || lp == nil || len(lp.Content) != 2 {
		t.Fatalf("%+v", c)
	}
	for i, e := range lp.Content {
		if e.Token != string("hi"[i]) || e.Logprob != -0.25 || len(e.Bytes) != 1 || len(e.Top) != 2 || e.Top[1].Token != "b" {
			t.Fatalf("%+v", e)
		}
	}
	// Not requested: logprobs is present and null, as in the OpenAI schema.
	w := post(h, request(""))
	if !strings.Contains(w.Body.String(), `"logprobs":null`) {
		t.Fatal(w.Body)
	}
}

func TestOpenAIRoutes(t *testing.T) {
	m, _ := fakeModel(t, "")
	h := chatHandler("fake", 1, m.Chat)
	for _, tc := range []struct {
		method, path string
		status       int
	}{
		{"GET", "/v1/models/fake", 200},
		{"GET", "/v1/models/other", 404},
		{"POST", "/v1/embeddings", 404},
		{"GET", "/v1/chat/completions", 405},
		{"POST", "/v1/models", 405},
	} {
		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest(tc.method, tc.path, strings.NewReader("{}")))
		var body map[string]any
		if w.Code != tc.status || json.Unmarshal(w.Body.Bytes(), &body) != nil {
			t.Fatalf("%s %s: %d %s", tc.method, tc.path, w.Code, w.Body)
		}
		if tc.status == 200 && body["id"] != "fake" || tc.status != 200 && body["error"] == nil || tc.status == 405 && w.Header().Get("Allow") == "" {
			t.Fatalf("%s: %s", tc.path, w.Body)
		}
	}
	// The legacy completions route is registered for chat models and runs
	// the raw prompt path.
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/completions",
		strings.NewReader(`{"model":"fake","prompt":"hi","max_tokens":4,"temperature":0,"echo":true}`)))
	var completion struct {
		Object  string `json:"object"`
		Choices []struct {
			Text string `json:"text"`
		} `json:"choices"`
	}
	if w.Code != 200 || json.Unmarshal(w.Body.Bytes(), &completion) != nil ||
		completion.Object != "text_completion" || len(completion.Choices) != 1 || !strings.HasPrefix(completion.Choices[0].Text, "hi") {
		t.Fatalf("completions %d: %s", w.Code, w.Body)
	}
}
