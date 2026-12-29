// Command evalmargin measures how decisive each greedy eval answer is. For
// every text-only chat case it reruns the request with logprobs and reports
// the smallest gap, in nats, between the chosen token and the best runner-up
// over the visible answer. A small gap is a near-tie: other numerics (Metal,
// CUDA, another CPU or llama.cpp build) can flip it, so a case whose verdict
// hinges on that token is not deterministic across hosts. See
// .design/eval.md ("Deterministic cases").
//
// Thinking-on and tool cases are skipped: the runtime withholds logprobs for
// hidden reasoning and tool syntax.
//
//	go run ./script/evalmargin -model ~/.tingly-infer/models/qwen2.5-0.5b/model.gguf \
//	    -lib ~/.tingly-infer/lib/b13368/linux-amd64-cpu eval/suites/text.yaml
package main

import (
	"context"
	"flag"
	"fmt"
	"math"
	"os"
	"strings"
	"text/tabwriter"

	infer "github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/eval"
)

func main() {
	model := flag.String("model", "", "GGUF checkpoint")
	lib := flag.String("lib", "", "llama.cpp library directory")
	only := flag.String("case", "", "comma-separated case IDs (default all)")
	warn := flag.Float64("warn", 2, "flag answers whose smallest gap is below this many nats")
	flag.Parse()
	if *model == "" || *lib == "" || flag.NArg() == 0 {
		fmt.Fprintln(os.Stderr, "usage: evalmargin -model <gguf> -lib <dir> <suite.yaml>...")
		os.Exit(2)
	}
	rt, err := infer.Open(*model, infer.CPUOptions{Backend: "llama", Library: *lib})
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	defer rt.Close()
	want := map[string]bool{}
	for id := range strings.SplitSeq(*only, ",") {
		if id != "" {
			want[id] = true
		}
	}
	w := tabwriter.NewWriter(os.Stdout, 0, 4, 2, ' ', 0)
	fmt.Fprintln(w, "case\tmin gap\tat token\trunner-up\tanswer\t")
	for _, path := range flag.Args() {
		suite, err := eval.Load(path)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		for i := range suite.Cases {
			c := &suite.Cases[i]
			if len(want) > 0 && !want[c.ID] {
				continue
			}
			row, ok := measure(rt, c)
			if !ok {
				continue
			}
			mark := ""
			if row.gap < *warn {
				mark = "  <- near-tie"
			}
			fmt.Fprintf(w, "%s/%s\t%.2f\t%q\t%q\t%q%s\t\n", suite.Name, c.ID, row.gap, row.token, row.alt, truncate(row.text, 48), mark)
		}
	}
	w.Flush()
}

type row struct {
	gap        float64
	token, alt string
	text       string
}

// measure reruns one case with logprobs. It reports false for cases the
// runtime cannot score (media, tools, thinking, expected errors).
func measure(rt *infer.Runtime, c *eval.Case) (row, bool) {
	if c.KindName() != "chat" || c.ExpectError != "" {
		return row{}, false
	}
	opt, err := c.ContractsOptions()
	if err != nil || opt.EnableThinking || len(opt.Tools) > 0 {
		return row{}, false
	}
	msgs := make([]contracts.Message, 0, len(c.Messages))
	for _, m := range c.Messages {
		if m.Content.List {
			return row{}, false
		}
		msgs = append(msgs, contracts.Message{Role: m.Role, Content: m.Content.Text})
	}
	opt.Logprobs, opt.TopLogprobs = true, 2
	res, err := rt.Chat(context.Background(), msgs, opt, nil)
	if err != nil {
		return row{gap: math.NaN(), text: "error: " + err.Error()}, true
	}
	out := row{gap: math.Inf(1), text: res.Text}
	for _, lp := range res.Logprobs {
		for _, alt := range lp.Top {
			if alt.Token == lp.Token {
				continue
			}
			if gap := lp.Logprob - alt.Logprob; gap < out.gap {
				out.gap, out.token, out.alt = gap, lp.Token, alt.Token
			}
			break
		}
	}
	return out, true
}

func truncate(s string, n int) string {
	if r := []rune(s); len(r) > n {
		return string(r[:n]) + "…"
	}
	return s
}
