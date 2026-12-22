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
    min_ram_gib: 1
    recommended_ram_gib: 2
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
		"smolvlm-256m", "qwen2.5-vl-3b", "qwen3-vl-2b", "glm-ocr", "sd-turbo", "lfm2-audio",
		"whisper-base", "whisper-small", "whisper-large-v3-turbo",
		"qwen3-4b", "qwen3-8b", "gemma-3-4b", "llama-3.2-3b", "phi-4-mini",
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
		if m.MinRAMGiB <= 0 || m.RecommendedRAMGiB < m.MinRAMGiB {
			t.Errorf("%s: bad RAM guidance min=%d recommended=%d", m.Name, m.MinRAMGiB, m.RecommendedRAMGiB)
		}
		for _, f := range m.Files {
			if !isLowerHex(f.SHA256, 64) {
				t.Errorf("%s/%s digest is not lowercase 64-hex", m.Name, f.Role)
			}
			if !isLowerHex(f.Revision, 40) {
				t.Errorf("%s/%s revision is not a full commit", m.Name, f.Role)
			}
			if f.Size <= 0 {
				t.Errorf("%s/%s size = %d", m.Name, f.Role, f.Size)
			}
			if err := validBaseName(f.Dest); err != nil {
				t.Errorf("%s/%s dest: %v", m.Name, f.Role, err)
			}
		}
	}
}

func TestEmbeddedLocalSizes(t *testing.T) {
	c, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name, license, repo, revision, path, sha256 string
		minRAM, recRAM                              int
		size                                        int64
	}{
		{
			"qwen3-4b", "Apache-2.0", "Qwen/Qwen3-4B-GGUF",
			"bc640142c66e1fdd12af0bd68f40445458f3869b", "Qwen3-4B-Q4_K_M.gguf",
			"7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5",
			4, 8, 2497280256,
		},
		{
			"qwen3-8b", "Apache-2.0", "Qwen/Qwen3-8B-GGUF",
			"7c41481f57cb95916b40956ab2f0b139b296d974", "Qwen3-8B-Q4_K_M.gguf",
			"d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785",
			8, 16, 5027783488,
		},
		{
			"gemma-3-4b", "Gemma Terms of Use", "ggml-org/gemma-3-4b-it-GGUF",
			"d0976223747697cb51e056d85c532013931fe52e", "gemma-3-4b-it-Q4_K_M.gguf",
			"882e8d2db44dc554fb0ea5077cb7e4bc49e7342a1f0da57901c0802ea21a0863",
			4, 8, 2489757856,
		},
		{
			"llama-3.2-3b", "Llama 3.2 Community License", "bartowski/Llama-3.2-3B-Instruct-GGUF",
			"5ab33fa94d1d04e903623ae72c95d1696f09f9e8", "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
			"6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff",
			4, 8, 2019377696,
		},
		{
			"phi-4-mini", "MIT", "unsloth/Phi-4-mini-instruct-GGUF",
			"78eb92a46fc37e6b524df991ed9aca9bc6aa7b80", "Phi-4-mini-instruct-Q4_K_M.gguf",
			"88c00229914083cd112853aab84ed51b87bdf6b9ce42f532d8c85c7c63b1730a",
			4, 8, 2491874272,
		},
	} {
		m, ok := c.Get(tc.name)
		if !ok {
			t.Fatalf("missing %s", tc.name)
		}
		f, ok := m.Primary()
		if !ok {
			t.Fatalf("%s has no primary file", tc.name)
		}
		if m.Hardware != HardwareCPU || m.License != tc.license {
			t.Errorf("%s hardware/license = %s/%s", tc.name, m.Hardware, m.License)
		}
		if m.MinRAMGiB != tc.minRAM || m.RecommendedRAMGiB != tc.recRAM {
			t.Errorf("%s RAM = %d/%d, want %d/%d", tc.name, m.MinRAMGiB, m.RecommendedRAMGiB, tc.minRAM, tc.recRAM)
		}
		if f.Repo != tc.repo || f.Revision != tc.revision || f.Path != tc.path || f.Size != tc.size || f.SHA256 != tc.sha256 {
			t.Errorf("%s pin = %+v", tc.name, f)
		}
		if f.Dest != "model.gguf" || f.Role != RoleWeights {
			t.Errorf("%s role/dest = %s/%s", tc.name, f.Role, f.Dest)
		}
	}
}

func TestEmbeddedSpeech(t *testing.T) {
	c, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name, path string
		size       int64
		sha256     string
	}{
		{"whisper-base", "ggml-base.bin", 147951465, "60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe"},
		{"whisper-small", "ggml-small.bin", 487601967, "1be3a9b2063867b937e64e2ec7483364a79917e157fa98c5d94b5c1fffea987b"},
		{"whisper-large-v3-turbo", "ggml-large-v3-turbo-q5_0.bin", 574041195, "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2"},
	} {
		m, ok := c.Get(tc.name)
		if !ok {
			t.Fatalf("missing %s", tc.name)
		}
		f, ok := m.Primary()
		if !ok {
			t.Fatalf("%s has no primary file", tc.name)
		}
		if m.Hardware != HardwareSpeech || m.License != "MIT" {
			t.Errorf("%s hardware/license = %s/%s", tc.name, m.Hardware, m.License)
		}
		if f.Repo != "ggerganov/whisper.cpp" || f.Revision != whisperRevision || f.Path != tc.path || f.Size != tc.size || f.SHA256 != tc.sha256 {
			t.Errorf("%s pin = %+v", tc.name, f)
		}
		if f.Dest != "model.bin" || f.Role != RoleWeights {
			t.Errorf("%s role/dest = %s/%s", tc.name, f.Role, f.Dest)
		}
	}
}

const whisperRevision = "5359861c739e955e79d9a303bcbc70fb988958b1"

// TestEmbeddedQwen25VL pins the OCR vision entry: the ggml-org Q4_K_M weights
// and the Q8_0 projector are separate files, so both digests and sizes matter.
func TestEmbeddedQwen25VL(t *testing.T) {
	c, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	m, ok := c.Get("qwen2.5-vl-3b")
	if !ok {
		t.Fatal("missing qwen2.5-vl-3b")
	}
	if m.Hardware != HardwareVision || m.License != "Apache-2.0" {
		t.Fatalf("hardware/license = %s/%s", m.Hardware, m.License)
	}
	if m.MinRAMGiB != 6 || m.RecommendedRAMGiB != 12 {
		t.Fatalf("RAM = %d/%d, want 6/12", m.MinRAMGiB, m.RecommendedRAMGiB)
	}
	weights, ok := m.Primary()
	if !ok || weights.Role != RoleWeights {
		t.Fatalf("primary = %+v", weights)
	}
	if want := (File{
		Role: RoleWeights, Repo: "ggml-org/Qwen2.5-VL-3B-Instruct-GGUF",
		Revision: "5037fcf163dd95d1e41d1974465f0898ed108ca2",
		Path:     "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
		Size:     1929901056,
		SHA256:   "d02fe9b69ad8cadbbd228e387667af66612c44bed29ffc8eb1e7caf9ac486c12",
		Dest:     "model.gguf",
	}); weights != want {
		t.Errorf("weights pin = %+v, want %+v", weights, want)
	}
	projector, ok := m.Projector()
	if !ok || projector.Role != RoleProjector {
		t.Fatalf("projector = %+v", projector)
	}
	if want := (File{
		Role: RoleProjector, Repo: "ggml-org/Qwen2.5-VL-3B-Instruct-GGUF",
		Revision: "5037fcf163dd95d1e41d1974465f0898ed108ca2",
		Path:     "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf",
		Size:     844757728,
		SHA256:   "980c9b2f78c04e6cff93d277ada09e768394f112d75db3b4e9dea8a69f9fb904",
		Dest:     "mmproj.gguf",
	}); projector != want {
		t.Errorf("projector pin = %+v, want %+v", projector, want)
	}
}

// TestEmbeddedQwen3VL pins the general-vision/OCR alternative: Qwen3-VL 2B
// Q8_0 weights and its Q8_0 projector, both from the same ggml-org repository.
func TestEmbeddedQwen3VL(t *testing.T) {
	c, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	m, ok := c.Get("qwen3-vl-2b")
	if !ok {
		t.Fatal("missing qwen3-vl-2b")
	}
	if m.Hardware != HardwareVision || m.License != "Apache-2.0" {
		t.Fatalf("hardware/license = %s/%s", m.Hardware, m.License)
	}
	if m.MinRAMGiB != 4 || m.RecommendedRAMGiB != 8 {
		t.Fatalf("RAM = %d/%d, want 4/8", m.MinRAMGiB, m.RecommendedRAMGiB)
	}
	weights, ok := m.Primary()
	if !ok || weights.Role != RoleWeights {
		t.Fatalf("primary = %+v", weights)
	}
	if want := (File{
		Role: RoleWeights, Repo: "ggml-org/Qwen3-VL-2B-Instruct-GGUF",
		Revision: "ea6a11058182570be6436b9a2e4ee7f7b49f908d",
		Path:     "Qwen3-VL-2B-Instruct-Q8_0.gguf",
		Size:     1834427296,
		SHA256:   "b7802e29f71a9e5b5e3f83f613df898a2204342dcea71a231ea501d481813c39",
		Dest:     "model.gguf",
	}); weights != want {
		t.Errorf("weights pin = %+v, want %+v", weights, want)
	}
	projector, ok := m.Projector()
	if !ok || projector.Role != RoleProjector {
		t.Fatalf("projector = %+v", projector)
	}
	if want := (File{
		Role: RoleProjector, Repo: "ggml-org/Qwen3-VL-2B-Instruct-GGUF",
		Revision: "ea6a11058182570be6436b9a2e4ee7f7b49f908d",
		Path:     "mmproj-Qwen3-VL-2B-Instruct-Q8_0.gguf",
		Size:     445053056,
		SHA256:   "69066c8f279ec85ff48ab4059f6ebba0d2932ca57667f2bbdac7d9805bca9e7b",
		Dest:     "mmproj.gguf",
	}); projector != want {
		t.Errorf("projector pin = %+v, want %+v", projector, want)
	}
}

// TestEmbeddedGLMOCR pins the lightweight OCR entry: MIT-licensed GLM-OCR
// Q8_0 weights and its Q8_0 projector.
func TestEmbeddedGLMOCR(t *testing.T) {
	c, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	m, ok := c.Get("glm-ocr")
	if !ok {
		t.Fatal("missing glm-ocr")
	}
	if m.Hardware != HardwareVision || m.License != "MIT" {
		t.Fatalf("hardware/license = %s/%s", m.Hardware, m.License)
	}
	if m.MinRAMGiB != 4 || m.RecommendedRAMGiB != 8 {
		t.Fatalf("RAM = %d/%d, want 4/8", m.MinRAMGiB, m.RecommendedRAMGiB)
	}
	weights, ok := m.Primary()
	if !ok || weights.Role != RoleWeights {
		t.Fatalf("primary = %+v", weights)
	}
	if want := (File{
		Role: RoleWeights, Repo: "ggml-org/GLM-OCR-GGUF",
		Revision: "65a42de1148dbed2297e922b5dbc7d9b70c36578",
		Path:     "GLM-OCR-Q8_0.gguf",
		Size:     950433408,
		SHA256:   "45bc244a6446aff850521dc41f18bc8d7105ad5f0c2c8c28af04e7cc4f4d50b1",
		Dest:     "model.gguf",
	}); weights != want {
		t.Errorf("weights pin = %+v, want %+v", weights, want)
	}
	projector, ok := m.Projector()
	if !ok || projector.Role != RoleProjector {
		t.Fatalf("projector = %+v", projector)
	}
	if want := (File{
		Role: RoleProjector, Repo: "ggml-org/GLM-OCR-GGUF",
		Revision: "65a42de1148dbed2297e922b5dbc7d9b70c36578",
		Path:     "mmproj-GLM-OCR-Q8_0.gguf",
		Size:     484403648,
		SHA256:   "9c4b58e33e316ed142eb5dcb41abec3844d3e6e5dc361ffb782c3fa9d175141f",
		Dest:     "mmproj.gguf",
	}); projector != want {
		t.Errorf("projector pin = %+v, want %+v", projector, want)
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

func TestRejectsBadRAMGuidance(t *testing.T) {
	for _, tc := range []struct{ name, old, new string }{
		{"missing min", "    min_ram_gib: 1\n", ""},
		{"zero min", "    min_ram_gib: 1", "    min_ram_gib: 0"},
		{"negative min", "    min_ram_gib: 1", "    min_ram_gib: -2"},
		{"missing recommended", "    recommended_ram_gib: 2\n", ""},
		{"recommended below min", "    min_ram_gib: 1", "    min_ram_gib: 3"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			doc := strings.Replace(modelYAML("tiny", ""), tc.old, tc.new, 1)
			if doc == modelYAML("tiny", "") {
				t.Fatal("test mutation did not apply")
			}
			if _, err := Parse([]byte(doc)); err == nil {
				t.Fatalf("accepted invalid RAM guidance:\n%s", doc)
			}
		})
	}
}

func TestCheckRAM(t *testing.T) {
	m := &Model{Name: "demo", MinRAMGiB: 4, RecommendedRAMGiB: 8}
	const gib = uint64(1 << 30)
	for _, tc := range []struct {
		name            string
		total, avail    uint64
		known           bool
		want            RAMVerdict
		wantDescription []string
	}{
		{"unknown", 0, 0, false, RAMUnknown, []string{"demo needs about 4 GiB RAM (8 GiB recommended)", "host memory unknown"}},
		{"below minimum", 3 * gib, 3 * gib, true, RAMInsufficient, []string{"you have 3 total", "below minimum"}},
		{"below recommended", 6 * gib, 6 * gib, true, RAMTight, []string{"you have 6 total, 6 available", "(tight)"}},
		{"available below minimum", 16 * gib, 2 * gib, true, RAMTight, []string{"you have 16 total, 2 available", "(tight)"}},
		{"available unknown", 16 * gib, 0, true, RAMOK, []string{"you have 16 total"}},
		{"ok", 16 * gib, 8 * gib, true, RAMOK, []string{"you have 16 total, 8 available"}},
		{"fractional", 15*gib + gib/2, 8 * gib, true, RAMOK, []string{"you have 15.5 total, 8 available"}},
		{"just below threshold", 3*gib + gib*96/100, 3*gib + gib*96/100, true, RAMInsufficient, []string{"you have 3.9 total", "below minimum"}},
		{"tiny available", 16 * gib, 40 << 20, true, RAMTight, []string{"you have 16 total, <0.1 available", "(tight)"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			fit := m.CheckRAM(tc.total, tc.avail, tc.known)
			if fit.Verdict != tc.want {
				t.Fatalf("verdict = %s, want %s (%+v)", fit.Verdict, tc.want, fit)
			}
			got := fit.Describe()
			for _, want := range tc.wantDescription {
				if !strings.Contains(got, want) {
					t.Errorf("Describe() = %q, missing %q", got, want)
				}
			}
		})
	}
}
