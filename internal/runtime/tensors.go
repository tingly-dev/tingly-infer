package runtime

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/placement"
)

// TensorOverride places the GGUF tensors whose names match Pattern on
// Device, like llama.cpp's -ot pattern=device: "CPU" keeps them in host
// memory, an engine device name (CUDA1) pins them there. The first matching
// rule wins and explicit rules come before CPUExperts.
type TensorOverride = backend.TensorOverride

// ValidTensorOverrides checks rule syntax (see CPUOptions.TensorOverrides).
func ValidTensorOverrides(rules []TensorOverride) error { return validTensorOverrides(rules) }

// validTensorOverrides checks rule syntax. Patterns are compiled as Go
// regular expressions, which accept the subset llama.cpp's std::regex
// patterns normally use; a pattern only std::regex understands is rejected.
func validTensorOverrides(rules []TensorOverride) error {
	for _, r := range rules {
		if r.Pattern == "" || strings.IndexByte(r.Pattern, 0) >= 0 {
			return fmt.Errorf("tensor override pattern %q is empty or has a NUL byte", r.Pattern)
		}
		if _, err := regexp.Compile(r.Pattern); err != nil {
			return fmt.Errorf("tensor override pattern %q: %v", r.Pattern, err)
		}
		// Go-only syntax that ECMAScript std::regex rejects or reads
		// differently: flags and named groups, \A \z \Q \E, \p classes.
		for _, bad := range []string{"(?", `\A`, `\z`, `\Q`, `\E`, `\p`, `\P`} {
			if strings.Contains(r.Pattern, bad) {
				return fmt.Errorf("tensor override pattern %q uses %s, which llama.cpp's std::regex does not accept", r.Pattern, bad)
			}
		}
		if r.Device == "" || strings.ContainsAny(r.Device, ", =") {
			return fmt.Errorf("tensor override %q needs a device name", r.Pattern)
		}
	}
	return nil
}

// ParseTensorOverride parses the -override-tensor form pattern=device.
func ParseTensorOverride(s string) (TensorOverride, error) {
	i := strings.LastIndexByte(s, '=')
	if i <= 0 || i == len(s)-1 {
		return TensorOverride{}, fmt.Errorf("tensor override %q is not pattern=device", s)
	}
	r := TensorOverride{Pattern: s[:i], Device: s[i+1:]}
	return r, validTensorOverrides([]TensorOverride{r})
}

// expertBlockList returns the blocks that have routed experts, in order.
func expertBlockList(per []uint64) []int {
	var blocks []int
	for i, b := range per {
		if b > 0 {
			blocks = append(blocks, i)
		}
	}
	return blocks
}

// cpuExpertRule is the CPU rule for o.CPUExperts: every routed expert for
// -1 (or n covering every block), otherwise the experts of n evenly spread
// blocks (placement.SpreadExperts), matching the planner's estimate.
func cpuExpertRule(n int, per []uint64) (TensorOverride, bool) {
	blocks := expertBlockList(per)
	if n == 0 || len(blocks) == 0 {
		return TensorOverride{}, false
	}
	if n < 0 || n >= len(blocks) {
		return TensorOverride{Pattern: model.ExpertPattern, Device: "CPU"}, true
	}
	chosen := placement.SpreadExperts(n, blocks)
	parts := make([]string, len(chosen))
	for i, b := range chosen {
		parts[i] = strconv.Itoa(b)
	}
	return TensorOverride{Pattern: `^blk\.(` + strings.Join(parts, "|") + `)` + model.ExpertPattern, Device: "CPU"}, true
}

// tensorPlan is the resolved tensor placement of one load: the engine rules
// and the weight bytes they keep in host memory.
type tensorPlan struct {
	Rules     []TensorOverride
	HostBytes uint64
}

// planTensors resolves o.TensorOverrides and o.CPUExperts against the
// checkpoint's tensor directory. It reads the directory only when a rule
// exists.
func planTensors(path string, o CPUOptions) (tensorPlan, error) {
	if len(o.TensorOverrides) == 0 && o.CPUExperts == 0 {
		return tensorPlan{}, nil
	}
	sizes, err := model.TensorSizes(path)
	if err != nil {
		return tensorPlan{}, fmt.Errorf("tensor overrides: %w", err)
	}
	plan := tensorPlan{Rules: append([]TensorOverride(nil), o.TensorOverrides...)}
	if r, ok := cpuExpertRule(o.CPUExperts, model.ExpertBlocks(sizes)); ok {
		plan.Rules = append(plan.Rules, r)
	} else if o.CPUExperts != 0 {
		return tensorPlan{}, fmt.Errorf("%w: cpu experts requested, but the checkpoint has no routed expert tensors", ErrUnsupported)
	}
	res := make([]*regexp.Regexp, len(plan.Rules))
	for i, r := range plan.Rules {
		if res[i], err = regexp.Compile(r.Pattern); err != nil {
			return tensorPlan{}, err
		}
	}
	for _, t := range sizes {
		for i, re := range res {
			if re.MatchString(t.Name) {
				if strings.EqualFold(plan.Rules[i].Device, "CPU") {
					plan.HostBytes += t.Bytes
				}
				break
			}
		}
	}
	return plan, nil
}
