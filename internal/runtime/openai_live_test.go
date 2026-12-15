package runtime

import (
	"encoding/json"
	"net/http"
	"os"
	"strings"
	"testing"
)

// TestOpenAICheckpoint runs the OpenAI controls against real weights: the
// llama.cpp backend with YZMA_LIB and TINGLY_QWEN, and GoInfer with
// TINGLY_QWEN alone.
func TestOpenAICheckpoint(t *testing.T) {
	path := os.Getenv("TINGLY_QWEN")
	if path == "" {
		t.Skip("set TINGLY_QWEN")
	}
	t.Run("llama", func(t *testing.T) {
		r := llamaFixture(t, CPUOptions{Sessions: 1})
		checkOpenAI(t, r.Handler(), r.ID(), true)
	})
	t.Run("goinfer", func(t *testing.T) {
		r, err := Open(path, CPUOptions{Sessions: 1})
		if err != nil {
			t.Fatal(err)
		}
		defer r.Close()
		checkOpenAI(t, r.Handler(), r.ID(), false)
	})
}

func checkOpenAI(t *testing.T, h http.Handler, id string, logprobs bool) {
	ask := func(content, fields string) string {
		return `{"model":"` + id + `","messages":[{"role":"user","content":` + quote(content) + `}],` + fields + `}`
	}
	t.Run("json_schema", func(t *testing.T) {
		schema := `{"type":"object","properties":{"city":{"type":"string"},"country":{"type":"string"}},"required":["city","country"],"additionalProperties":false}`
		c := decodeCompletion(t, post(h, ask("Name the capital of France as JSON.", `"max_tokens":60,"response_format":{"type":"json_schema","json_schema":{"name":"capital","strict":true,"schema":`+schema+`}}`)))
		var v struct{ City, Country string }
		text := *c.Choices[0].Message.Content
		d := json.NewDecoder(strings.NewReader(text))
		d.DisallowUnknownFields()
		if err := d.Decode(&v); err != nil || v.City == "" || c.Choices[0].FinishReason != "stop" {
			t.Fatalf("%q %v", text, err)
		}
		t.Logf("%s", text)
	})
	t.Run("stop stream", func(t *testing.T) {
		text, reason := readStream(t, post(h, ask("Count from 1 to 10, separated by commas.", `"max_tokens":60,"stream":true,"stop":["5"]`)))
		if strings.Contains(text, "5") || !strings.Contains(text, "4") || reason != "stop" {
			t.Fatalf("%q %s", text, reason)
		}
		t.Logf("%q", text)
	})
	t.Run("seed", func(t *testing.T) {
		body := ask("Write a short sentence about the sea.", `"max_tokens":16,"temperature":1,"seed":7`)
		a := decodeCompletion(t, post(h, body))
		b := decodeCompletion(t, post(h, body))
		if *a.Choices[0].Message.Content != *b.Choices[0].Message.Content {
			t.Fatalf("seed not reproducible: %q vs %q", *a.Choices[0].Message.Content, *b.Choices[0].Message.Content)
		}
	})
	t.Run("logprobs", func(t *testing.T) {
		w := post(h, ask("Say hello.", `"max_tokens":8,"logprobs":true,"top_logprobs":3`))
		if !logprobs {
			if w.Code != 400 {
				t.Fatalf("%d %s", w.Code, w.Body)
			}
			return
		}
		c := decodeCompletion(t, w)
		lp := c.Choices[0].Logprobs
		var joined []byte
		for _, e := range lp.Content {
			if e.Logprob > 0 || len(e.Top) != 3 {
				t.Fatalf("%+v", e)
			}
			for _, b := range e.Bytes {
				joined = append(joined, byte(b))
			}
		}
		if len(lp.Content) == 0 || string(joined) != *c.Choices[0].Message.Content {
			t.Fatalf("%q vs %q", joined, *c.Choices[0].Message.Content)
		}
	})
}

func quote(s string) string {
	b, _ := json.Marshal(s)
	return string(b)
}
