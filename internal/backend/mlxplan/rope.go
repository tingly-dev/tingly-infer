package mlxplan

import (
	"encoding/json"
	"fmt"
)

// ropeParameters is transformers' nested rope_parameters object. mlx-lm's
// qwen3 ModelArgs reads it when the flat rope_theta/rope_scaling fields are
// absent.
type ropeParameters struct {
	theta    float64
	thetaSet bool
	thetaRaw json.RawMessage
	scaling  *RopeScaling
}

func (r *reader) parseRopeParameters() *ropeParameters {
	raw, ok := r.raw["rope_parameters"]
	if !ok {
		return nil
	}
	r.consume("rope_parameters")
	if isNull(raw) {
		return nil
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil || obj == nil {
		r.problem("rope_parameters", raw, "expected an object")
		return nil
	}
	out := &ropeParameters{}
	if thetaRaw, ok := obj["rope_theta"]; ok {
		r.consume("rope_parameters.rope_theta")
		v, err := parseFloat(thetaRaw)
		if err != nil {
			r.problem("rope_parameters.rope_theta", thetaRaw, "expected a number")
		} else {
			out.theta, out.thetaSet, out.thetaRaw = v, true, thetaRaw
		}
	}
	if scalingRaw, ok := obj["rope_scaling"]; ok {
		r.consume("rope_parameters.rope_scaling")
		out.scaling = r.ropeScalingObject("rope_parameters.rope_scaling", scalingRaw)
		for k, v := range obj {
			switch k {
			case "rope_theta", "rope_scaling":
			default:
				r.problem("rope_parameters."+k, v, "unknown key in rope_parameters")
			}
		}
		return out
	}
	rest := make(map[string]json.RawMessage, len(obj))
	for k, v := range obj {
		if k != "rope_theta" {
			rest[k] = v
		}
	}
	if len(rest) > 0 {
		out.scaling = r.ropeScalingMap("rope_parameters", rest)
	}
	return out
}

func (r *reader) parseRopeScaling(key string, raw json.RawMessage) *RopeScaling {
	if _, ok := r.raw[key]; !ok {
		return nil
	}
	r.consume(key)
	return r.ropeScalingObject(key, raw)
}

// ropeScalingObject parses one rope scaling dict. The object has already been
// consumed at prefix; its keys are recorded as prefix.key.
func (r *reader) ropeScalingObject(prefix string, raw json.RawMessage) *RopeScaling {
	if isNull(raw) {
		return nil
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil || obj == nil {
		r.problem(prefix, raw, "expected an object")
		return nil
	}
	return r.ropeScalingMap(prefix, obj)
}

func (r *reader) ropeScalingMap(prefix string, obj map[string]json.RawMessage) *RopeScaling {
	typ := "default"
	typeRaw, hasType := obj["type"]
	ropeTypeRaw, hasRopeType := obj["rope_type"]
	if hasType {
		r.consume(prefix + ".type")
	}
	if hasRopeType {
		r.consume(prefix + ".rope_type")
	}
	switch {
	case hasType && hasRopeType:
		a, errA := parseString(typeRaw)
		b, errB := parseString(ropeTypeRaw)
		if errA != nil || errB != nil {
			r.problem(prefix+".type", typeRaw, "expected a string")
			return nil
		}
		if a != b {
			r.problem(prefix+".rope_type", ropeTypeRaw, "conflicts with type %q", a)
			return nil
		}
		typ = a
	case hasType:
		v, err := parseString(typeRaw)
		if err != nil {
			r.problem(prefix+".type", typeRaw, "expected a string")
			return nil
		}
		typ = v
	case hasRopeType:
		v, err := parseString(ropeTypeRaw)
		if err != nil {
			r.problem(prefix+".rope_type", ropeTypeRaw, "expected a string")
			return nil
		}
		typ = v
	}

	o := nestedReader{r: r, prefix: prefix, obj: obj}
	out := &RopeScaling{Type: typ}

	var allowed []string
	switch typ {
	case "default":
		allowed = []string{"type", "rope_type", "factor"}
		factor, ok := o.float("factor", false)
		if !ok {
			factor = 1
		}
		if factor != 1 {
			r.problem(prefix+".factor", obj["factor"], "type default ignores the factor; only 1 is supported")
		}
		out.Factor = factor
	case "linear":
		allowed = []string{"type", "rope_type", "factor"}
		factor, ok := o.float("factor", true)
		if !ok {
			return nil
		}
		if factor <= 0 {
			r.problem(prefix+".factor", obj["factor"], "must be positive")
		}
		out.Factor = factor
	case "dynamic":
		allowed = []string{"type", "rope_type", "factor"}
		factor, ok := o.float("factor", true)
		if !ok {
			return nil
		}
		if factor <= 0 {
			r.problem(prefix+".factor", obj["factor"], "must be positive")
		}
		out.Factor = factor
	case "yarn":
		allowed = []string{"type", "rope_type", "factor", "original_max_position_embeddings",
			"beta_fast", "beta_slow", "mscale", "mscale_all_dim"}
		factor, ok := o.float("factor", true)
		if !ok {
			return nil
		}
		if factor <= 0 {
			r.problem(prefix+".factor", obj["factor"], "must be positive")
		}
		out.Factor = factor
		out.OriginalMaxPosition = o.integer("original_max_position_embeddings", 4096)
		out.BetaFast = o.floatOr("beta_fast", 32)
		out.BetaSlow = o.floatOr("beta_slow", 1)
		out.Mscale = o.floatOr("mscale", 1)
		out.MscaleAllDim = o.floatOr("mscale_all_dim", 0)
	case "llama3":
		allowed = []string{"type", "rope_type", "factor", "original_max_position_embeddings",
			"low_freq_factor", "high_freq_factor"}
		factor, ok := o.float("factor", true)
		if !ok {
			return nil
		}
		if factor <= 0 {
			r.problem(prefix+".factor", obj["factor"], "must be positive")
		}
		out.Factor = factor
		out.OriginalMaxPosition = o.integer("original_max_position_embeddings", 8192)
		out.LowFreqFactor = o.floatOr("low_freq_factor", 1)
		out.HighFreqFactor = o.floatOr("high_freq_factor", 4)
	case "proportional":
		allowed = []string{"type", "rope_type", "factor", "partial_rotary_factor"}
		factor, ok := o.float("factor", false)
		if !ok {
			factor = 1
		}
		if factor <= 0 {
			r.problem(prefix+".factor", obj["factor"], "must be positive")
		}
		partial, ok := o.float("partial_rotary_factor", false)
		if !ok {
			partial = 1
		}
		if partial <= 0 || partial > 1 {
			r.problem(prefix+".partial_rotary_factor", obj["partial_rotary_factor"], "must be in (0, 1]")
		}
		out.Factor, out.PartialRotaryFactor = factor, partial
	case "longrope", "mrope", "deepseek_yarn", "telechat3-yarn":
		r.problem(prefix, rawObject(obj), "rope scaling type %q is not supported (supported: default, linear, dynamic, yarn, llama3, proportional)", typ)
		return nil
	default:
		r.problem(prefix, rawObject(obj), "unknown rope scaling type %q (supported: default, linear, dynamic, yarn, llama3, proportional)", typ)
		return nil
	}

	for k, v := range obj {
		if !containsString(allowed, k) {
			r.problem(prefix+"."+k, v, "not read by rope scaling type %q", typ)
		}
	}
	return out
}

type nestedReader struct {
	r      *reader
	prefix string
	obj    map[string]json.RawMessage
}

func (o nestedReader) key(k string) string { return o.prefix + "." + k }

func (o nestedReader) float(k string, required bool) (float64, bool) {
	raw, ok := o.obj[k]
	if !ok {
		if required {
			o.r.problem(o.key(k), nil, "required by rope scaling")
		}
		return 0, false
	}
	o.r.consume(o.key(k))
	v, err := parseFloat(raw)
	if err != nil {
		o.r.problem(o.key(k), raw, "expected a number")
		return 0, false
	}
	return v, true
}

func (o nestedReader) floatOr(k string, def float64) float64 {
	if v, ok := o.float(k, false); ok {
		return v
	}
	return def
}

func (o nestedReader) integer(k string, def int) int {
	raw, ok := o.obj[k]
	if !ok {
		return def
	}
	o.r.consume(o.key(k))
	v, err := parseInt(raw)
	if err != nil {
		o.r.problem(o.key(k), raw, "expected an integer")
		return def
	}
	return v
}

func containsString(list []string, s string) bool {
	for _, v := range list {
		if v == s {
			return true
		}
	}
	return false
}

func ropeScalingsEqual(a, b *RopeScaling) bool {
	if a == nil || b == nil {
		return a == b
	}
	return *a == *b
}

func formatRopeScaling(s *RopeScaling) string {
	if s == nil {
		return "null"
	}
	return fmt.Sprintf("%s(factor=%v)", s.Type, s.Factor)
}

func rawObject(obj map[string]json.RawMessage) []byte {
	b, _ := json.Marshal(obj)
	return b
}

func thetaFromRaw(raw json.RawMessage) float64 {
	v, _ := parseFloat(raw)
	return v
}
