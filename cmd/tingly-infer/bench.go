package main

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"runtime"
	"runtime/debug"
	"time"

	"github.com/tingly-dev/tingly-infer"
)

const prompt = "Write a numbered list of ten European capital cities and their countries. Give one short fact about each city."

type record struct {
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
}

func benchmark(out io.Writer, r *infer.Runtime, load time.Duration, rounds, tokens int, timeout time.Duration) error {
	row := record{Schema: "tingly-infer/capitals-v1", Model: r.ModelInfo(), OS: runtime.GOOS, Arch: runtime.GOARCH, Go: runtime.Version(), Threads: runtime.GOMAXPROCS(0), MaxTokens: tokens, LoadMS: float64(load) / float64(time.Millisecond)}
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
	opt := infer.ChatOptions{MaxTokens: tokens}
	phases := []string{"uncached"}
	if r.Capabilities().PrefixCache {
		opt.Prefix.Scope = "benchmark"
		phases = []string{"cold", "warm"}
	}
	enc := json.NewEncoder(out)
	msgs := []infer.Message{{Role: "user", Content: prompt}}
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
