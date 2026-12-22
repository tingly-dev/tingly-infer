package protocol

import (
	"go/parser"
	"go/token"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

const moduleInternal = "github.com/tingly-dev/tingly-infer/internal"

// TestImportBoundary enforces the reuse promise: a host outside this module can
// import protocol. It may use the standard library only, never net/http and
// never internal/..., and its exported API is therefore free of internal types.
func TestImportBoundary(t *testing.T) {
	files, err := filepath.Glob("*.go")
	if err != nil {
		t.Fatal(err)
	}
	fset := token.NewFileSet()
	for _, name := range files {
		if strings.HasSuffix(name, "_test.go") {
			continue
		}
		f, err := parser.ParseFile(fset, name, nil, parser.ImportsOnly)
		if err != nil {
			t.Fatal(err)
		}
		for _, spec := range f.Imports {
			path, err := strconv.Unquote(spec.Path.Value)
			if err != nil {
				t.Fatal(err)
			}
			if path == "net/http" || strings.HasPrefix(path, moduleInternal) || strings.HasPrefix(path, "internal/") {
				t.Errorf("%s imports forbidden package %q", name, path)
			}
		}
	}

	// Transitive check: the module's internal packages and net/http must not
	// appear in the dependency closure.
	deps := goList(t, "-deps", ".")
	for _, dep := range strings.Fields(deps) {
		if dep == "net/http" || strings.HasPrefix(dep, moduleInternal) {
			t.Errorf("dependency closure contains forbidden package %q", dep)
		}
	}

	// Exported API check: go doc renders only exported declarations, so an
	// internal type in a signature would show up as a module-internal path.
	doc := goDoc(t, "-all", ".")
	if strings.Contains(doc, moduleInternal) {
		t.Errorf("exported API names a module-internal package:\n%s", doc)
	}
}

func goList(t *testing.T, args ...string) string {
	t.Helper()
	return runGo(t, "list", args...)
}

func goDoc(t *testing.T, args ...string) string {
	t.Helper()
	return runGo(t, "doc", args...)
}

func runGo(t *testing.T, sub string, args ...string) string {
	t.Helper()
	if _, err := os.Stat("doc.go"); err != nil {
		t.Skipf("not running from the package directory: %v", err)
	}
	cmd := exec.Command("go", append([]string{sub}, args...)...)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("go %s %v: %v\n%s", sub, args, err, out)
	}
	return string(out)
}
