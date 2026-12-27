// Package try holds tests for try.sh, behind task serve:qwen, serve:hy,
// curl:qwen and curl:hy.
package try

import (
	"os"
	"os/exec"
	"strings"
	"testing"
)

// TestDryRun runs both modes without starting anything and checks that they
// print every step, bypass proxies for loopback, keep the bearer token out
// of the output and pass worker flags through.
func TestDryRun(t *testing.T) {
	for _, tool := range []string{"bash", "curl", "jq"} {
		if _, err := exec.LookPath(tool); err != nil {
			t.Skip("needs", tool)
		}
	}
	const secret = "sk-test-secret"
	for _, tc := range []struct {
		mode, kind, flag string
		want             []string
	}{
		{"serve", "qwen", "-dry-run", []string{"task example:qwen:fetch MODEL=/nowhere/m.gguf", "task llama:fetch TARGET=linux:cpu", "task build TARGET=linux:cpu", "-lib auto -port 18555 -parallel 2", "task curl:qwen PORT=18555", "HF_ENDPOINT=", "HF_HUB_CACHE="}},
		{"serve", "hy", "--dry-run", []string{"task example:hy:fetch HY_MODEL=/nowhere/m.gguf", "task llama:fetch TARGET=linux:cpu", "task llama:check", "-lib auto -port 18555", "HF_ENDPOINT=", "HF_HUB_CACHE="}},
		{"curl", "qwen", "-dry-run", []string{"--noproxy '*'", "/v1/models", "中国的首都是哪里？", `"stream":true`, "Bearer $TINGLY_INFER_API_KEY"}},
		{"curl", "hy", "-dry-run", []string{"翻译为中文", "翻译为英文", `"stream":false`, "Dry run: no request was sent"}},
	} {
		args := []string{"try.sh", tc.mode, tc.kind, tc.flag}
		if tc.mode == "serve" {
			args = append(args, "--", "-parallel", "2")
		}
		cmd := exec.Command("bash", args...)
		cmd.Env = append(os.Environ(), "TRY_MODEL=/nowhere/m.gguf", "TRY_PORT=18555", "TRY_TARGET=linux:cpu",
			"TRY_BIN=/nowhere/bin", "TRY_LIB=", "DRY_RUN=", "TINGLY_INFER_API_KEY="+secret)
		out, err := cmd.CombinedOutput()
		name := tc.mode + " " + tc.kind
		if err != nil {
			t.Fatalf("%s: %v\n%s", name, err, out)
		}
		text := string(out)
		if strings.Contains(text, secret) {
			t.Fatalf("%s: token leaked:\n%s", name, text)
		}
		for _, w := range tc.want {
			if !strings.Contains(text, w) {
				t.Errorf("%s: missing %q in:\n%s", name, w, text)
			}
		}
	}
	if out, err := exec.Command("bash", "try.sh", "curl", "hy", "--", "-parallel", "2").CombinedOutput(); err == nil || !strings.Contains(string(out), "takes no worker flags") {
		t.Fatalf("curl mode accepted worker flags: %v\n%s", err, out)
	}
}
