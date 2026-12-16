package main

import (
	"strings"
	"testing"
)

func TestParseDeclarations(t *testing.T) {
	src := []byte(`
/* llama_model_free is mentioned here but is not a declaration */
// LLAMA_API void llama_model_free(struct llama_model *);
#if defined(__cplusplus)
extern "C" {
#endif
LLAMA_API struct llama_model * llama_model_load_from_file(
        const char * path_model,
        struct llama_model_params params);
LLAMA_API void llama_model_free(
        struct llama_model * model);
struct llama_batch { int32_t n_tokens; };
`)
	names := map[string]bool{"llama_model_free": true, "llama_model_load_from_file": true, "n_tokens": true}
	got := parseDeclarations(src, names)
	if _, ok := got["n_tokens"]; ok {
		t.Fatal("parsed a struct field as a function")
	}
	if !strings.Contains(got["llama_model_load_from_file"], "llama_model_load_from_file (") &&
		!strings.Contains(got["llama_model_load_from_file"], "llama_model_load_from_file(") {
		t.Fatalf("declaration %q", got["llama_model_load_from_file"])
	}
	if !strings.Contains(got["llama_model_free"], "llama_model_free(") {
		t.Fatalf("declaration %q", got["llama_model_free"])
	}
}

func TestDiffDeclarations(t *testing.T) {
	m := &symManifest{Libraries: map[string]symSet{
		"llama": {Required: []string{"llama_ok", "llama_changed", "llama_appeared", "llama_missing"}},
	}}
	pin := map[string][]byte{"llama.h": []byte(`
LLAMA_API void llama_ok(int a);
LLAMA_API void llama_changed(int a);
LLAMA_API void llama_gone(int a);
`)}
	next := map[string][]byte{"llama.h": []byte(`
LLAMA_API void llama_ok(int a);
LLAMA_API void llama_changed(float a);
LLAMA_API void llama_appeared(int a);
`)}
	d := diffDeclarations(m, pin, next)
	if d.Compared != 3 {
		t.Fatalf("compared = %d", d.Compared)
	}
	if len(d.Changed) != 2 {
		t.Fatalf("changed = %+v", d.Changed)
	}
	if len(d.Missing) != 1 || d.Missing[0] != "llama_missing" {
		t.Fatalf("missing = %v", d.Missing)
	}
}

func TestProbeSourceCoversAllFields(t *testing.T) {
	src := probeSource([]string{"llama_batch"}, layoutFields)
	for _, field := range layoutFields["llama_batch"] {
		if !strings.Contains(src, "offsetof(llama_batch, "+field+")") {
			t.Fatalf("probe lacks field %s", field)
		}
	}
	if !strings.Contains(src, "sizeof(llama_batch)") {
		t.Fatal("probe lacks sizeof")
	}
}

func TestCompareLayouts(t *testing.T) {
	pin := map[string]string{"sizeof:llama_batch": "32", "offset:llama_batch.logits": "24"}
	next := map[string]string{"sizeof:llama_batch": "40", "offset:llama_batch.logits": "24"}
	d := compareLayouts(pin, next, nil)
	if d.Checked != 2 || len(d.Changed) != 1 || d.Changed[0].Key != "sizeof:llama_batch" {
		t.Fatalf("%+v", d)
	}
}
