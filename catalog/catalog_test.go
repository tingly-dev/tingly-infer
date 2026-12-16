package catalog

import (
	"fmt"
	"strings"
	"testing"
)

const digest = "ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e"
const revision = "9217f5db79a29953eb74d5343926648285ec7e67"

func modelYAML(name, extra string) string {
	return fmt.Sprintf(`version: 1
default: %[1]s
models:
  - name: %[1]s
    title: Test model
    license: Apache-2.0
    hardware: cpu
%[2]s
    files:
      - role: weights
        repo: Qwen/Qwen2.5-0.5B-Instruct-GGUF
        revision: %s
        path: model.gguf
        size: 10
        sha256: %s
        dest: model.gguf
`, name, extra, revision, digest)
}

func TestEmbeddedCatalog(t *testing.T) {
	c, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	if c.Version != 1 || c.Default != "qwen2.5-0.5b" {
		t.Fatalf("version/default = %d/%q", c.Version, c.Default)
	}
	for _, name := range []string{
		"qwen2.5-0.5b", "qwen3-0.6b", "smollm2-135m", "bge-small",
		"smolvlm-256m", "sd-turbo", "lfm2-audio",
	} {
		m, ok := c.Get(name)
		if !ok {
			t.Fatalf("missing %s", name)
		}
		if _, ok := m.Primary(); !ok {
			t.Fatalf("%s has no primary file", name)
		}
	}
	// Every digest in the shipped table must be a pin, not a branch.
	for _, m := range c.Models {
		for _, f := range m.Files {
			if !isLowerHex(f.SHA256, 64) {
				t.Errorf("%s/%s digest is not lowercase 64-hex", m.Name, f.Role)
			}
			if !isLowerHex(f.Revision, 40) {
				t.Errorf("%s/%s revision is not a full commit", m.Name, f.Role)
			}
		}
	}
}

func TestParseValid(t *testing.T) {
	c, err := Parse([]byte(modelYAML("tiny", "")))
	if err != nil {
		t.Fatal(err)
	}
	m, err := c.DefaultModel()
	if err != nil {
		t.Fatal(err)
	}
	if got := m.TotalBytes(); got != 10 {
		t.Fatalf("TotalBytes = %d", got)
	}
	if names := c.Names(); len(names) != 1 || names[0] != "tiny" {
		t.Fatalf("Names = %v", names)
	}
}

func TestParseProjector(t *testing.T) {
	doc := modelYAML("vision", "") + `      - role: projector
        repo: ggml-org/SmolVLM-256M-Instruct-GGUF
        revision: b9e4379657e1450d04d02eec8e345667265b0a00
        path: mmproj.gguf
        size: 20
        sha256: 7e943f7c53f0382a6fc41b6ee0c2def63ba4fded9ab8ed039cc9e2ab905e0edd
        dest: mmproj.gguf
`
	// Append the projector inside the existing files list: modelYAML ends with
	// the weights entry, so the extra list item is valid YAML at this indent.
	c, err := Parse([]byte(doc))
	if err != nil {
		t.Fatal(err)
	}
	m, _ := c.DefaultModel()
	if _, ok := m.Projector(); !ok {
		t.Fatal("projector not found")
	}
	if got := m.TotalBytes(); got != 30 {
		t.Fatalf("TotalBytes = %d", got)
	}
}

func TestRejectsUppercaseDigest(t *testing.T) {
	bad := strings.Replace(modelYAML("tiny", ""), digest, strings.ToUpper(digest), 1)
	if _, err := Parse([]byte(bad)); err == nil {
		t.Fatal("accepted an uppercase digest")
	}
}

func TestRejectsShortDigest(t *testing.T) {
	bad := strings.Replace(modelYAML("tiny", ""), digest, digest[:63], 1)
	if _, err := Parse([]byte(bad)); err == nil {
		t.Fatal("accepted a short digest")
	}
}

func TestRejectsDuplicateNames(t *testing.T) {
	doc := `version: 1
default: one
models:
  - name: one
    title: One
    license: MIT
    hardware: cpu
    files:
      - {role: weights, repo: a/b, revision: ` + revision + `, path: x.gguf, size: 1, sha256: ` + digest + `, dest: model.gguf}
  - name: one
    title: Two
    license: MIT
    hardware: cpu
    files:
      - {role: weights, repo: a/b, revision: ` + revision + `, path: y.gguf, size: 1, sha256: ` + digest + `, dest: model.gguf}
`
	if _, err := Parse([]byte(doc)); err == nil {
		t.Fatal("accepted duplicate names")
	}
}

func TestRejectsMovingRevision(t *testing.T) {
	bad := strings.Replace(modelYAML("tiny", ""), revision, "main", 1)
	if _, err := Parse([]byte(bad)); err == nil {
		t.Fatal("accepted a branch as a revision")
	}
}

func TestRejectsUnknownHardware(t *testing.T) {
	bad := strings.Replace(modelYAML("tiny", ""), "hardware: cpu", "hardware: quantum", 1)
	if _, err := Parse([]byte(bad)); err == nil {
		t.Fatal("accepted an unknown hardware class")
	}
}

func TestRejectsUnknownField(t *testing.T) {
	// KnownFields catches a typo that would otherwise silently lose a pin.
	bad := strings.Replace(modelYAML("tiny", ""), "    files:", "    filez:", 1)
	if _, err := Parse([]byte(bad)); err == nil {
		t.Fatal("accepted an unknown field")
	}
}

func TestRejectsBadDest(t *testing.T) {
	for _, dest := range []string{"", "..", "../x.gguf", "a/b.gguf", `a\b.gguf`} {
		doc := strings.Replace(modelYAML("tiny", ""), "dest: model.gguf", "dest: "+dest, 1)
		if _, err := Parse([]byte(doc)); err == nil {
			t.Errorf("accepted dest %q", dest)
		}
	}
}

func TestRejectsMissingDefault(t *testing.T) {
	bad := strings.Replace(modelYAML("tiny", ""), "default: tiny", "default: other", 1)
	if _, err := Parse([]byte(bad)); err == nil {
		t.Fatal("accepted a default that is not listed")
	}
}
