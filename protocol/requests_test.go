package protocol

import (
	"bytes"
	"mime/multipart"
	"strings"
	"testing"
)

func TestParseEmbedRequest(t *testing.T) {
	req, err := ParseEmbedRequest(strings.NewReader(`{"model":"e","input":["a","b"],"encoding_format":"float"}`))
	if err != nil {
		t.Fatal(err)
	}
	texts, err := req.Inputs()
	if err != nil || len(texts) != 2 || texts[1] != "b" {
		t.Fatalf("%v %v", texts, err)
	}
	for body, want := range map[string]string{
		`{"model":"e","input":"x","encoding_format":"base64"}`: "encoding_format",
		`{"model":"e","input":"x","dimensions":8}`:             "dimensions",
		`{"model":"e","input":[1,2]}`:                          "token ID arrays",
		`{"model":"e","input":[]}`:                             "at least one",
		`{"model":"e","input":[null]}`:                         "only strings",
		`{"model":"e"}`:                                        "input is required",
	} {
		req, err := ParseEmbedRequest(strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		if _, err := req.Inputs(); err == nil || !strings.Contains(err.Error(), want) {
			t.Fatalf("%s: %v", body, err)
		}
	}
}

func TestParseImageRequestAndResolve(t *testing.T) {
	req, err := ParseImageRequest(strings.NewReader(`{"model":"i","prompt":"a","size":"256x512","n":2,"cfg_scale":1.5,"flow_shift":0.3}`))
	if err != nil {
		t.Fatal(err)
	}
	params, err := req.Resolve()
	if err != nil {
		t.Fatal(err)
	}
	if params.Width != 256 || params.Height != 512 || params.Count != 2 || params.CFG != 1.5 || params.FlowShift != 0.3 {
		t.Fatalf("%+v", params)
	}
	for body, want := range map[string]string{
		`{"model":"i","prompt":"x","response_format":"url"}`: "b64_json",
		`{"model":"i","prompt":"x","size":"wide"}`:           "size must be",
		`{"model":"i","prompt":"x","n":0}`:                   "n must be",
		`{"model":"i","prompt":" "}`:                         "prompt is required",
	} {
		req, err := ParseImageRequest(strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		if _, err := req.Resolve(); err == nil || !strings.Contains(err.Error(), want) {
			t.Fatalf("%s: %v", body, err)
		}
	}
}

func imageEditMultipart(t *testing.T, fields [][2]string, image []byte) (*multipart.Reader, func()) {
	t.Helper()
	var buf bytes.Buffer
	mw := multipart.NewWriter(&buf)
	for _, kv := range fields {
		if err := mw.WriteField(kv[0], kv[1]); err != nil {
			t.Fatal(err)
		}
	}
	if image != nil {
		p, err := mw.CreateFormFile("image", "image.png")
		if err != nil {
			t.Fatal(err)
		}
		p.Write(image)
	}
	if err := mw.Close(); err != nil {
		t.Fatal(err)
	}
	return multipart.NewReader(&buf, mw.Boundary()), func() {}
}

func TestParseImageEditForm(t *testing.T) {
	mr, done := imageEditMultipart(t, [][2]string{
		{"model", "i"}, {"prompt", "p"}, {"size", "64x64"}, {"n", "1"},
		{"steps", "2"}, {"cfg_scale", "1"}, {"strength", "0.5"}, {"seed", "3"},
	}, []byte("png"))
	defer done()
	form, err := ParseImageEditForm(mr)
	if err != nil {
		t.Fatal(err)
	}
	params, err := form.Resolve()
	if err != nil {
		t.Fatal(err)
	}
	if form.Model != "i" || form.Prompt != "p" || string(form.Image) != "png" ||
		params.Width != 64 || params.Height != 64 || params.Count != 1 || params.Strength != 0.5 ||
		form.Seed == nil || *form.Seed != 3 || form.Steps != 2 {
		t.Fatalf("form %+v params %+v", form, params)
	}

	for _, tc := range []struct {
		name   string
		fields [][2]string
		image  []byte
		want   string
	}{
		{"missing image", [][2]string{{"model", "i"}, {"prompt", "p"}}, nil, "image is required"},
		{"unknown field", [][2]string{{"model", "i"}, {"prompt", "p"}, {"background", "x"}}, []byte("p"), "unsupported parameter"},
		{"bad steps", [][2]string{{"model", "i"}, {"prompt", "p"}, {"steps", "x"}}, []byte("p"), "steps must be an integer"},
		{"bad strength", [][2]string{{"model", "i"}, {"prompt", "p"}, {"strength", "NaN"}}, []byte("p"), "finite number"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			mr, done := imageEditMultipart(t, tc.fields, tc.image)
			defer done()
			_, err := ParseImageEditForm(mr)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("%v", err)
			}
		})
	}

	// n must be 1 when an image is supplied.
	mr, done = imageEditMultipart(t, [][2]string{{"model", "i"}, {"prompt", "p"}, {"n", "2"}}, []byte("p"))
	defer done()
	form, err = ParseImageEditForm(mr)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := form.Resolve(); err == nil || !strings.Contains(err.Error(), "n must be 1") {
		t.Fatalf("%v", err)
	}
}

func speechMultipart(t *testing.T, fields map[string]string, file []byte) *multipart.Reader {
	t.Helper()
	var buf bytes.Buffer
	mw := multipart.NewWriter(&buf)
	for k, v := range fields {
		if err := mw.WriteField(k, v); err != nil {
			t.Fatal(err)
		}
	}
	if file != nil {
		p, err := mw.CreateFormFile("file", "speech.wav")
		if err != nil {
			t.Fatal(err)
		}
		p.Write(file)
	}
	if err := mw.Close(); err != nil {
		t.Fatal(err)
	}
	return multipart.NewReader(&buf, mw.Boundary())
}

func TestParseTranscribeForm(t *testing.T) {
	form, err := ParseTranscribeForm(speechMultipart(t, map[string]string{
		"model": "w", "language": "en", "prompt": "names", "temperature": "0.2", "translate": "false",
	}, []byte("RIFF")))
	if err != nil {
		t.Fatal(err)
	}
	if form.Model != "w" || form.Language != "en" || form.Prompt != "names" || form.Temperature != 0.2 ||
		form.ResponseFormat != "json" || form.Translate == nil || *form.Translate || form.Filename != "speech.wav" {
		t.Fatalf("%+v", form)
	}
	if _, err := ParseTranscribeForm(speechMultipart(t, map[string]string{"model": "w", "response_format": "srt"}, []byte("x"))); err == nil || !strings.Contains(err.Error(), "not supported yet") {
		t.Fatalf("%v", err)
	}
	if _, err := ParseTranscribeForm(speechMultipart(t, map[string]string{"model": "w"}, nil)); err == nil || !strings.Contains(err.Error(), "file is required") {
		t.Fatalf("%v", err)
	}
	if _, err := ParseTranscribeForm(speechMultipart(t, map[string]string{"model": "w", "bogus": "x"}, []byte("x"))); err == nil || !strings.Contains(err.Error(), "unsupported parameter") {
		t.Fatalf("%v", err)
	}
	if _, err := ParseTranscribeForm(speechMultipart(t, map[string]string{"temperature": "2"}, []byte("x"))); err == nil || !strings.Contains(err.Error(), "temperature") {
		t.Fatalf("%v", err)
	}
	if _, err := ParseTranscribeForm(speechMultipart(t, map[string]string{"model": "w", "temperature": "NaN"}, []byte("x"))); err == nil || !strings.Contains(err.Error(), "temperature") {
		t.Fatalf("NaN temperature accepted: %v", err)
	}
}

func TestParseBatch(t *testing.T) {
	body, err := ParseBatch(strings.NewReader(`{"model":"m","requests":[{"id":"a","messages":[{"role":"user","content":"hi"}]}]}`))
	if err != nil {
		t.Fatal(err)
	}
	if body.Model != "m" || len(body.Requests) != 1 || body.Requests[0].ID != "a" {
		t.Fatalf("%+v", body)
	}
	for body, want := range map[string]string{
		`{}`: "requests must not be empty",
		`{"requests":[` + strings.Repeat(`{},`, MaxBatchItems) + `{}]}`: "at most",
		`{"requests":[{}],"bogus":1}`:                                   "unknown field",
		`{"requests":[{}]} {}`:                                          "expected a single JSON object",
	} {
		if _, err := ParseBatch(strings.NewReader(body)); err == nil || !strings.Contains(err.Error(), want) {
			t.Fatalf("%.40s: %v", body, err)
		}
	}
}

func TestParseRerankRequest(t *testing.T) {
	req, err := ParseRerankRequest(strings.NewReader(`{"model":"e","query":"q","documents":["a","b"],"top_n":1,"return_documents":true}`))
	if err != nil {
		t.Fatal(err)
	}
	params, err := req.Resolve()
	if err != nil {
		t.Fatal(err)
	}
	if params.Query != "q" || len(params.Documents) != 2 || params.TopN == nil || *params.TopN != 1 || !params.ReturnDocuments {
		t.Fatalf("%+v", params)
	}
	for body, want := range map[string]string{
		`{"model":"e","query":"q"}`:                                 "documents must contain at least one",
		`{"model":"e","query":"q","documents":["a"],"texts":["b"]}`: "not both",
		`{"model":"e","query":"q","documents":[null]}`:              "only strings",
		`{"model":"e","query":"q","documents":[""]}`:                "must not be empty",
		`{"model":"e","documents":["a"]}`:                           "query is required",
		`{"model":"e","query":"q","documents":["a"],"top_n":2}`:     "top_n",
	} {
		req, err := ParseRerankRequest(strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		if _, err := req.Resolve(); err == nil || !strings.Contains(err.Error(), want) {
			t.Fatalf("%s: %v", body, err)
		}
	}
}
