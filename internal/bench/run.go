// Package bench runs reproducible native chat workloads and compares their measurements.
package bench

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"runtime"
	"runtime/debug"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/internal/artifact"
	"github.com/tingly-dev/tingly-infer/internal/engineversion"
	"github.com/tingly-dev/tingly-infer/internal/llamapack"
)

const prompt = "Write a numbered list of ten European capital cities and their countries. Give one short fact about each city."

type record struct {
	Label     string           `json:"model_label"`
	Case      string           `json:"case"`
	CaseSHA   string           `json:"case_sha256"`
	Host      string           `json:"host"`
	Rounds    int              `json:"rounds"`
	Workloads int              `json:"workloads"`
	Schema    string           `json:"schema"`
	Model     infer.ModelInfo  `json:"model"`
	OS        string           `json:"os"`
	Arch      string           `json:"arch"`
	Go        string           `json:"go"`
	Modified  bool             `json:"modified"`
	Revision  string           `json:"revision,omitempty"`
	Threads   int              `json:"gomaxprocs"`
	LoadMS    float64          `json:"open_ms"`
	MaxTokens int              `json:"max_tokens"`
	Metal     *infer.MetalPlan `json:"metal,omitempty"`
	Status    infer.Status     `json:"status"`
	Iteration int              `json:"iteration"`
	Phase     string           `json:"phase"`
	Sample    infer.Sample     `json:"sample"`
	Finish    string           `json:"finish"`
	TextSHA   string           `json:"text_sha256"`
	// Fingerprint is the shared self-describing metadata block. Older JSONL
	// rows omit it; readers accept both.
	Fingerprint *artifact.Fingerprint `json:"fingerprint,omitempty"`
}

// buildRecordFingerprint assembles the unified metadata block for a benchmark
// row from the runtime status, model descriptor and case options.
func buildRecordFingerprint(info infer.ModelInfo, st infer.Status, c Case, rounds int) *artifact.Fingerprint {
	engineName, engineVersion := "goinfer-cpu", engineversion.GoInfer()
	switch st.Backend {
	case "llama":
		engineName, engineVersion = "llama", engineversion.Llama("", llamapack.Version)
	case "", "cpu", "goinfer-cpu":
	default:
		engineName = st.Backend
		engineVersion = "unknown"
	}
	if engineVersion == "" {
		engineVersion = "unknown"
	}
	quant := info.Quantization
	if quant == "" {
		quant = "unknown"
	}
	model := artifact.Model{
		Name:         info.ID,
		ID:           info.ID,
		Architecture: info.Architecture,
		Family:       info.Architecture,
		SHA256:       info.SHA256,
		Quantization: quant,
	}
	gpu := "none"
	if strings.TrimSpace(st.GPUDevice) != "" {
		gpu = st.GPUDevice
	}
	cfg := map[string]any{
		"threads":    runtime.GOMAXPROCS(0),
		"context":    st.Context,
		"parallel":   st.Parallel,
		"max_tokens": c.MaxTokens,
		"rounds":     rounds,
		"backend":    st.Backend,
		"quant":      st.Quant,
	}
	if st.KV != nil {
		cfg["kv_type"] = st.KV.Type
	}
	if strings.TrimSpace(st.GPUDevice) != "" {
		cfg["gpu_device"] = st.GPUDevice
		cfg["gpu_layers"] = st.GPULayers
	}
	ver := runtime.Version()
	if v := engineversion.GoInfer(); v != "" {
		ver += " goinfer=" + v
	}
	if engineName == "llama" {
		ver += " llama.cpp=" + llamapack.Version
	}
	fp := artifact.Build(artifact.BuildInput{
		Model:          model,
		Engine:         engineName,
		EngineVersion:  engineVersion,
		ModuleVersion:  engineversion.GoInfer(),
		RuntimeVersion: ver,
		Config:         cfg,
		GPU:            gpu,
		SharedHost:     true,
		Date:           time.Now().UTC(),
	})
	return &fp
}

func Single(out io.Writer, r *infer.Runtime, load time.Duration, rounds, tokens int, timeout time.Duration, host string) error {
	c := Case{Name: "capitals", Messages: []infer.Message{{Role: "user", Content: prompt}}, MaxTokens: tokens}
	return measure(out, r, load, rounds, timeout, c, record{Schema: artifact.BenchCapitalsSchema, Label: r.ID(), Host: host, Workloads: 1})
}

func measure(out io.Writer, r *infer.Runtime, load time.Duration, rounds int, timeout time.Duration, c Case, row record) error {
	data, err := json.Marshal(c)
	if err != nil {
		return err
	}
	row.Case, row.CaseSHA, row.Rounds = c.Name, fmt.Sprintf("%x", sha256.Sum256(data)), rounds
	row.Model, row.OS, row.Arch, row.Go = r.ModelInfo(), runtime.GOOS, runtime.GOARCH, runtime.Version()
	row.Threads, row.MaxTokens, row.LoadMS = runtime.GOMAXPROCS(0), c.MaxTokens, float64(load)/float64(time.Millisecond)
	row.Status = r.Status()
	row.Fingerprint = buildRecordFingerprint(row.Model, row.Status, c, rounds)
	if bi, ok := debug.ReadBuildInfo(); ok {
		for _, s := range bi.Settings {
			if s.Key == "vcs.modified" {
				row.Modified = s.Value == "true"
			}
			if s.Key == "vcs.revision" {
				row.Revision = s.Value
			}
		}
	}
	if p, ok := r.MetalPlan(); ok {
		row.Metal = &p
	}
	opt := infer.ChatOptions{MaxTokens: c.MaxTokens}
	phases := []string{"uncached"}
	if r.Capabilities().PrefixCache {
		opt.Prefix.Scope = "benchmark"
		phases = []string{"cold", "warm"}
	}
	enc := json.NewEncoder(out)
	msgs := c.Messages
	for i := 0; i <= rounds; i++ {
		if opt.Prefix.Scope != "" {
			if err := r.ForgetPrefixes(opt.Prefix.Scope); err != nil {
				return err
			}
		}
		var reference string
		for _, phase := range phases {
			row.Iteration, row.Phase = i, phase
			row.Sample = infer.Sample{}
			ctx, cancel := context.WithTimeout(context.Background(), timeout)
			res, err := r.Chat(infer.WithObserver(ctx, func(s infer.Sample) { row.Sample = s }), msgs, opt, nil)
			cancel()
			if err != nil {
				return err
			}
			if row.Sample.Outcome != "ok" || res.CompletionTokens == 0 || row.Sample.Output != res.CompletionTokens {
				return fmt.Errorf("missing inference sample or output")
			}
			if !strings.Contains(res.Text, c.Contains) {
				return fmt.Errorf("round %d %s: required text absent", i, phase)
			}
			if phase == "warm" {
				if res.CachedTokens <= 0 || res.Text != reference {
					return fmt.Errorf("round %d: warm cache missed or changed greedy output", i)
				}
			} else if res.CachedTokens != 0 {
				return fmt.Errorf("unexpected reuse on %s prompt", phase)
			}
			reference = res.Text
			if i == 0 {
				continue
			} // warm up the backend before recording measurements
			row.Status = r.Status()
			row.Finish = res.FinishReason
			row.TextSHA = fmt.Sprintf("%x", sha256.Sum256([]byte(res.Text)))
			if err := enc.Encode(row); err != nil {
				return err
			}
		}
	}
	return nil
}
