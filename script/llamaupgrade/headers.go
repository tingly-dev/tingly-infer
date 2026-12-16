package main

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"
)

// headerPaths are the public headers the binding depends on. Paths are
// relative to the llama.cpp repository root at the release tag.
var headerPaths = []string{
	"include/llama.h",
	"ggml/include/ggml.h",
	"ggml/include/ggml-backend.h",
	"ggml/include/ggml-cpu.h",
	"ggml/include/ggml-opt.h",
	"ggml/include/ggml-alloc.h",
	"ggml/include/ggml-cpp.h",
	"ggml/include/gguf.h",
	"tools/mtmd/mtmd.h",
	"tools/mtmd/mtmd-helper.h",
}

func rawBase() string {
	if base := os.Getenv("LLAMA_RAW_BASE"); base != "" {
		return strings.TrimRight(base, "/")
	}
	return "https://raw.githubusercontent.com/ggml-org/llama.cpp"
}

// fetchHeaders vendors the public headers for one tag into dir. Missing files
// are returned individually so a renamed header is a reportable finding.
func fetchHeaders(ctx context.Context, version, dir string) (map[string][]byte, []string, error) {
	if err := os.MkdirAll(dir, 0755); err != nil {
		return nil, nil, err
	}
	out := map[string][]byte{}
	var problems []string
	client := &http.Client{Timeout: 60 * time.Second}
	for _, p := range headerPaths {
		name := filepath.Base(p)
		path := filepath.Join(dir, name)
		if data, err := os.ReadFile(path); err == nil && len(data) > 0 {
			out[name] = data
			continue
		}
		url := rawBase() + "/" + version + "/" + p
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
		if err != nil {
			return nil, nil, err
		}
		resp, err := client.Do(req)
		if err != nil {
			problems = append(problems, fmt.Sprintf("%s: %v", p, err))
			continue
		}
		body, readErr := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
		resp.Body.Close()
		if readErr != nil {
			problems = append(problems, fmt.Sprintf("%s: %v", p, readErr))
			continue
		}
		if resp.StatusCode != http.StatusOK {
			problems = append(problems, fmt.Sprintf("%s: %s", p, resp.Status))
			continue
		}
		if err := os.WriteFile(path, body, 0644); err != nil {
			return nil, nil, err
		}
		out[name] = body
	}
	return out, problems, nil
}

var (
	blockComment = regexp.MustCompile(`(?s)/\*.*?\*/`)
	lineComment  = regexp.MustCompile(`(?m)//.*$`)
	preprocLine  = regexp.MustCompile(`(?m)^[ \t]*#.*$`)
	spaces       = regexp.MustCompile(`\s+`)
)

// parseDeclarations finds the function declaration statement for each
// requested symbol. Comments and preprocessor lines are stripped first so a
// mention in a comment cannot masquerade as a signature.
func parseDeclarations(src []byte, names map[string]bool) map[string]string {
	text := blockComment.ReplaceAllString(string(src), " ")
	text = lineComment.ReplaceAllString(text, " ")
	text = preprocLine.ReplaceAllString(text, "")
	text = strings.ReplaceAll(text, "\\\n", " ")
	type matcher struct {
		name string
		re   *regexp.Regexp
	}
	matchers := make([]matcher, 0, len(names))
	for name := range names {
		matchers = append(matchers, matcher{name, regexp.MustCompile(`(^|[^A-Za-z0-9_])` + regexp.QuoteMeta(name) + `\s*\(`)})
	}
	found := map[string]string{}
	for _, stmt := range strings.Split(text, ";") {
		norm := strings.TrimSpace(spaces.ReplaceAllString(stmt, " "))
		if norm == "" {
			continue
		}
		for _, m := range matchers {
			if _, ok := found[m.name]; ok {
				continue
			}
			if m.re.MatchString(norm) {
				found[m.name] = norm
			}
		}
	}
	return found
}

type declChange struct {
	Symbol string `json:"symbol"`
	Pin    string `json:"pin"`
	Next   string `json:"candidate"`
}

type headerDiff struct {
	Compared int
	Missing  []string
	Changed  []declChange
	Problems []string
}

// diffDeclarations compares declarations for every required manifest symbol
// across the pinned and candidate headers. Headers are matched by base name;
// symbols declared in any included header are compared.
func diffDeclarations(manifest *symManifest, pin, next map[string][]byte) headerDiff {
	names := map[string]bool{}
	for _, set := range manifest.Libraries {
		for _, sym := range set.Required {
			names[sym] = true
		}
	}
	pinDecls := map[string]string{}
	nextDecls := map[string]string{}
	for _, name := range []string{"llama.h", "ggml.h", "ggml-backend.h", "mtmd.h", "mtmd-helper.h"} {
		if src, ok := pin[name]; ok {
			for k, v := range parseDeclarations(src, names) {
				if _, seen := pinDecls[k]; !seen {
					pinDecls[k] = v
				}
			}
		}
		if src, ok := next[name]; ok {
			for k, v := range parseDeclarations(src, names) {
				if _, seen := nextDecls[k]; !seen {
					nextDecls[k] = v
				}
			}
		}
	}
	var d headerDiff
	for sym := range names {
		a, aok := pinDecls[sym]
		b, bok := nextDecls[sym]
		switch {
		case aok && bok:
			d.Compared++
			if a != b {
				d.Changed = append(d.Changed, declChange{Symbol: sym, Pin: a, Next: b})
			}
		case aok != bok:
			d.Compared++
			d.Changed = append(d.Changed, declChange{Symbol: sym, Pin: a, Next: b})
		default:
			d.Missing = append(d.Missing, sym)
		}
	}
	sort.Slice(d.Changed, func(i, j int) bool { return d.Changed[i].Symbol < d.Changed[j].Symbol })
	sort.Strings(d.Missing)
	return d
}

// probeHeaders are the headers the compiled probe includes (directly or
// transitively). A missing one means the layout gate cannot run.
var probeHeaders = []string{
	"llama.h", "mtmd.h", "mtmd-helper.h", "ggml.h", "ggml-backend.h",
	"ggml-cpu.h", "ggml-opt.h", "ggml-alloc.h", "gguf.h",
}

func missingHeaders(h map[string][]byte) []string {
	var missing []string
	for _, name := range probeHeaders {
		if len(h[name]) == 0 {
			missing = append(missing, name)
		}
	}
	return missing
}

// layoutFields lists the struct fields yzma fills by value. A moved field
// silently corrupts native calls, so these are checked with a compiled probe.
var layoutFields = map[string][]string{
	"llama_model_params": {
		"devices", "tensor_buft_overrides", "n_gpu_layers", "split_mode", "load_mode",
		"lazy_mode", "main_gpu", "tensor_split", "progress_callback",
		"progress_callback_user_data", "kv_overrides", "vocab_only",
		"check_tensors", "use_extra_bufts", "no_host", "no_alloc", "load_mtp",
	},
	"llama_context_params": {
		"n_ctx", "n_batch", "n_ubatch", "n_seq_max", "n_rs_seq", "n_outputs_max",
		"n_outputs_max_per_seq", "n_threads", "n_threads_batch", "ctx_type",
		"rope_scaling_type", "pooling_type", "attention_type", "flash_attn_type",
		"rope_freq_base", "rope_freq_scale", "yarn_ext_factor", "yarn_attn_factor",
		"yarn_beta_fast", "yarn_beta_slow", "yarn_orig_ctx", "cb_eval",
		"cb_eval_user_data", "type_k", "type_v", "moe_cache_size",
		"moe_cache_cpu_share", "abort_callback", "abort_callback_data",
		"embeddings", "offload_kqv", "no_perf", "op_offload", "swa_full",
		"kv_unified", "samplers", "n_samplers", "ctx_other",
	},
	"llama_batch": {
		"n_tokens", "token", "embd", "pos", "n_seq_id", "seq_id", "logits",
	},
	"llama_sampler_chain_params":       {"no_perf"},
	"llama_logit_bias":                 {"token", "bias"},
	"llama_model_tensor_buft_override": {"pattern", "buft"},
	"mtmd_context_params": {
		"use_gpu", "device", "print_timings", "n_threads", "image_marker",
		"media_marker", "flash_attn_type", "warmup", "image_min_tokens",
		"image_max_tokens", "cb_eval", "cb_eval_user_data", "batch_max_tokens",
		"progress_callback", "progress_callback_user_data",
	},
}

// probeSource renders a C++ probe. mtmd.h includes C++ standard headers, so a
// C compiler cannot consume it; c++ is the least surprising host requirement.
func probeSource(structs []string, fields map[string][]string) string {
	var b strings.Builder
	b.WriteString("// generated by llama:upgrade-check; compile-only layout probe\n")
	b.WriteString("#include <cstddef>\n#include <cstdio>\n#include \"llama.h\"\n#include \"mtmd.h\"\n#include \"mtmd-helper.h\"\n")
	b.WriteString("int main() {\n")
	for _, s := range structs {
		b.WriteString(fmt.Sprintf("\tstd::printf(\"sizeof:%s %%zu\\n\", sizeof(%s));\n", s, s))
		for _, f := range fields[s] {
			b.WriteString(fmt.Sprintf("\tstd::printf(\"offset:%s.%s %%zu\\n\", offsetof(%s, %s));\n", s, f, s, f))
		}
	}
	b.WriteString("\treturn 0;\n}\n")
	return b.String()
}

func findCXX() (string, error) {
	if c := os.Getenv("CXX"); c != "" {
		if _, err := exec.LookPath(c); err == nil {
			return c, nil
		}
	}
	for _, c := range []string{"c++", "g++", "clang++"} {
		if path, err := exec.LookPath(c); err == nil {
			return path, nil
		}
	}
	return "", fmt.Errorf("no C++ compiler (c++, g++, clang++); set CXX")
}

// runLayoutProbe compiles and runs the headers with the host compiler. If the
// full probe fails, each struct is retried alone so the report can name the
// broken ones instead of only printing one compiler error.
func runLayoutProbe(headersDir, workdir string, fields map[string][]string) (map[string]string, map[string]string, error) {
	cxx, err := findCXX()
	if err != nil {
		return nil, nil, err
	}
	all := make([]string, 0, len(fields))
	for s := range fields {
		all = append(all, s)
	}
	sort.Strings(all)
	out, err := buildProbe(cxx, headersDir, workdir, all, fields)
	if err == nil {
		return out, map[string]string{}, nil
	}
	results := map[string]string{}
	broken := map[string]string{}
	for _, s := range all {
		part, perr := buildProbe(cxx, headersDir, workdir, []string{s}, fields)
		if perr != nil {
			broken[s] = perr.Error()
			continue
		}
		for k, v := range part {
			results[k] = v
		}
	}
	return results, broken, nil
}

func buildProbe(cxx, headersDir, workdir string, structs []string, fields map[string][]string) (map[string]string, error) {
	src := filepath.Join(workdir, "probe.cc")
	bin := filepath.Join(workdir, "probe")
	if err := os.WriteFile(src, []byte(probeSource(structs, fields)), 0644); err != nil {
		return nil, err
	}
	cmd := exec.Command(cxx, "-std=c++17", "-I", headersDir, "-o", bin, src)
	var stderr strings.Builder
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		msg := strings.TrimSpace(stderr.String())
		if msg == "" {
			msg = err.Error()
		}
		return nil, fmt.Errorf("compile failed: %s", truncate(msg, 1200))
	}
	raw, err := exec.Command(bin).Output()
	if err != nil {
		return nil, fmt.Errorf("probe failed: %w", err)
	}
	out := map[string]string{}
	for _, line := range strings.Split(string(raw), "\n") {
		fields := strings.Fields(line)
		if len(fields) != 2 {
			continue
		}
		out[fields[0]] = fields[1]
	}
	return out, nil
}

type layoutDiff struct {
	Checked int
	Changed []layoutChange
	Broken  map[string]string
}

type layoutChange struct {
	Key  string `json:"key"`
	Pin  string `json:"pin"`
	Next string `json:"candidate"`
}

func compareLayouts(pin, next map[string]string, broken map[string]string) layoutDiff {
	d := layoutDiff{Broken: broken}
	for k, a := range pin {
		b, ok := next[k]
		if !ok {
			continue
		}
		d.Checked++
		if a != b {
			d.Changed = append(d.Changed, layoutChange{Key: k, Pin: a, Next: b})
		}
	}
	sort.Slice(d.Changed, func(i, j int) bool { return d.Changed[i].Key < d.Changed[j].Key })
	return d
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}
