// Package try holds tests for try.sh, the one-command smoke test behind
// task try:qwen and task try:hy.
package try

import (
	"os"
	"os/exec"
	"strings"
	"testing"
)

// TestDryRun runs the script without starting anything and checks that it
// prints every step, keeps the bearer token out of the output and passes
// worker flags through.
func TestDryRun(t *testing.T) {
	for _, tool := range []string{"bash", "curl", "jq"} {
		if _, err := exec.LookPath(tool); err != nil {
			t.Skip("needs", tool)
		}
	}
	const secret = "sk-test-secret"
	for _, tc := range []struct {
		kind, flag string
		want       []string
	}{
		{"qwen", "-dry-run", []string{"task example:qwen:fetch MODEL=/nowhere/m.gguf", "-lib none -port 18555 -parallel 2", "中国的首都是哪里？", `"stream":true`}},
		{"hy", "--dry-run", []string{"task example:hy:fetch HY_MODEL=/nowhere/m.gguf", "task llama:fetch TARGET=linux:cpu", "task llama:check", "翻译为中文", "翻译为英文", `"stream":false`}},
	} {
		cmd := exec.Command("bash", "try.sh", tc.kind, tc.flag, "--", "-parallel", "2")
		cmd.Env = append(os.Environ(), "TRY_MODEL=/nowhere/m.gguf", "TRY_PORT=18555", "TRY_TARGET=linux:cpu",
			"TRY_BIN=/nowhere/bin", "TRY_LIB=", "DRY_RUN=", "TINGLY_INFER_API_KEY="+secret)
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("%s: %v\n%s", tc.kind, err, out)
		}
		text := string(out)
		if strings.Contains(text, secret) || !strings.Contains(text, "Bearer $TINGLY_INFER_API_KEY") {
			t.Fatalf("%s: token not redacted:\n%s", tc.kind, text)
		}
		for _, w := range append(tc.want, "/v1/models", "Dry run: nothing was started") {
			if !strings.Contains(text, w) {
				t.Errorf("%s: missing %q in:\n%s", tc.kind, w, text)
			}
		}
	}
}
