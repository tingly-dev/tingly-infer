package tokenizerbench

import (
	"errors"
	"fmt"
	"runtime"
	"time"
)

// Codec is one in-process tokenizer backend: encode one case (through
// EncodeSegments for segment cases when the backend supports it) and decode
// ids back to text. addBOS/addSpecial are always false for the corpus.
type Codec interface {
	Encode(c Case) ([]int, error)
	Decode(ids []int) (string, error)
}

// MeasureConfig controls the repetitions and calibration of one measurement.
type MeasureConfig struct {
	Warmups  int
	Reps     int
	TargetNs int64
	MaxOps   int
}

// DefaultMeasureConfig returns the default measurement settings: two warmup
// passes, seven recorded repetitions, and enough operations per repetition to
// run for roughly 20 ms (capped at 4096 operations).
func DefaultMeasureConfig() MeasureConfig {
	return MeasureConfig{Warmups: 2, Reps: 7, TargetNs: 20_000_000, MaxOps: 4096}
}

// Validate checks the measurement settings.
func (c MeasureConfig) Validate() error {
	if c.Warmups < 0 {
		return errors.New("warmups must be >= 0")
	}
	if c.Reps < 1 {
		return errors.New("reps must be >= 1")
	}
	if c.TargetNs < 1 {
		return errors.New("target nanoseconds must be >= 1")
	}
	if c.MaxOps < 1 {
		return errors.New("max ops must be >= 1")
	}
	return nil
}

// CalibrateOps picks how many operations should run in one timed loop so the
// repetition lasts about targetNs, clamped to [1, maxOps]. nsPerOp <= 0 is
// treated as one nanosecond so a coarse clock never yields zero iterations.
func CalibrateOps(nsPerOp float64, targetNs int64, maxOps int) int {
	if nsPerOp < 1 {
		nsPerOp = 1
	}
	n := int(float64(targetNs) / nsPerOp)
	if n < 1 {
		return 1
	}
	if n > maxOps {
		return maxOps
	}
	return n
}

// sink prevents the compiler from discarding benchmarked results.
var sink int

// Measure runs warmups, calibration and the recorded repetitions for one
// backend on every corpus case. It uses time.Now and runtime.ReadMemStats for
// timings and Go allocation accounting (allocs/op, bytes/op).
func Measure(name, kind, version, allocSource string, codec Codec, corpus *Corpus, cfg MeasureConfig) (BackendResult, error) {
	if err := cfg.Validate(); err != nil {
		return BackendResult{}, err
	}
	if corpus == nil || codec == nil {
		return BackendResult{}, errors.New("measure: corpus and codec are required")
	}
	result := BackendResult{
		Name:        name,
		Kind:        kind,
		Version:     version,
		Status:      StatusOK,
		AllocSource: allocSource,
	}
	out := make([]CaseResult, 0, len(corpus.Cases))
	for _, tc := range corpus.Cases {
		cr, err := measureCase(codec, tc, cfg, allocSource != "")
		if err != nil {
			return BackendResult{}, fmt.Errorf("%s: %s: %w", name, tc.ID, err)
		}
		out = append(out, cr)
	}
	result.Cases = out
	SummarizeBackend(&result, corpus)
	return result, nil
}

func measureCase(codec Codec, tc Case, cfg MeasureConfig, recordAllocs bool) (CaseResult, error) {
	kind := "text"
	if tc.IsSegments() {
		kind = "segments"
	}
	cr := CaseResult{
		ID:         tc.ID,
		Bucket:     tc.Bucket,
		Kind:       kind,
		InputBytes: tc.InputBytes(),
	}

	ids, err := codec.Encode(tc)
	if err != nil {
		return CaseResult{}, fmt.Errorf("encode: %w", err)
	}
	if len(ids) == 0 {
		return CaseResult{}, errors.New("encode returned no tokens")
	}
	decoded, err := codec.Decode(ids)
	if err != nil {
		return CaseResult{}, fmt.Errorf("decode: %w", err)
	}
	cr.Tokens = len(ids)
	cr.EncodeSHA256 = HashIDs(ids)
	cr.DecodedBytes = len(decoded)
	cr.DecodeSHA256 = HashText(decoded)

	for i := 0; i < cfg.Warmups; i++ {
		got, err := codec.Encode(tc)
		if err != nil {
			return CaseResult{}, fmt.Errorf("warmup encode: %w", err)
		}
		sink += len(got)
		text, err := codec.Decode(ids)
		if err != nil {
			return CaseResult{}, fmt.Errorf("warmup decode: %w", err)
		}
		sink += len(text)
	}

	encOps := cfg.MaxOps
	{
		start := time.Now()
		got, err := codec.Encode(tc)
		if err != nil {
			return CaseResult{}, fmt.Errorf("calibrate encode: %w", err)
		}
		sink += len(got)
		encOps = CalibrateOps(float64(time.Since(start).Nanoseconds()), cfg.TargetNs, cfg.MaxOps)
	}
	decOps := cfg.MaxOps
	{
		start := time.Now()
		text, err := codec.Decode(ids)
		if err != nil {
			return CaseResult{}, fmt.Errorf("calibrate decode: %w", err)
		}
		sink += len(text)
		decOps = CalibrateOps(float64(time.Since(start).Nanoseconds()), cfg.TargetNs, cfg.MaxOps)
	}

	enc, err := measureOp(cfg.Reps, encOps, len(ids), recordAllocs, func() error {
		got, err := codec.Encode(tc)
		if err == nil {
			sink += len(got)
		}
		return err
	})
	if err != nil {
		return CaseResult{}, fmt.Errorf("encode loop: %w", err)
	}
	dec, err := measureOp(cfg.Reps, decOps, len(ids), recordAllocs, func() error {
		text, err := codec.Decode(ids)
		if err == nil {
			sink += len(text)
		}
		return err
	})
	if err != nil {
		return CaseResult{}, fmt.Errorf("decode loop: %w", err)
	}
	cr.Encode = enc
	cr.Decode = dec
	return cr, nil
}

func measureOp(reps, opsPerRep, tokensPerOp int, recordAllocs bool, fn func() error) (Metrics, error) {
	m := Metrics{OpsPerRep: opsPerRep, TokensPerOp: tokensPerOp}
	nsPerOp := make([]float64, 0, reps)
	nsPerToken := make([]float64, 0, reps)
	tokensPerSec := make([]float64, 0, reps)
	allocsPerOp := make([]float64, 0, reps)
	allocBytesPerOp := make([]float64, 0, reps)
	m.Reps = make([]Rep, 0, reps)

	runtime.GC()
	for r := 0; r < reps; r++ {
		var before runtime.MemStats
		if recordAllocs {
			runtime.ReadMemStats(&before)
		}
		start := time.Now()
		for i := 0; i < opsPerRep; i++ {
			if err := fn(); err != nil {
				return Metrics{}, err
			}
		}
		elapsed := time.Since(start)
		var after runtime.MemStats
		if recordAllocs {
			runtime.ReadMemStats(&after)
		}
		nsOp := float64(elapsed.Nanoseconds()) / float64(opsPerRep)
		nsTok := nsOp / float64(tokensPerOp)
		tps := float64(tokensPerOp) / (nsOp / 1e9)
		rep := Rep{Ops: opsPerRep, NsPerOp: nsOp, NsPerToken: nsTok, TokensPerSecond: tps}
		if recordAllocs {
			rep.AllocsPerOp = float64(after.Mallocs-before.Mallocs) / float64(opsPerRep)
			rep.AllocBytesPerOp = float64(after.TotalAlloc-before.TotalAlloc) / float64(opsPerRep)
			allocsPerOp = append(allocsPerOp, rep.AllocsPerOp)
			allocBytesPerOp = append(allocBytesPerOp, rep.AllocBytesPerOp)
		}
		nsPerOp = append(nsPerOp, nsOp)
		nsPerToken = append(nsPerToken, nsTok)
		tokensPerSec = append(tokensPerSec, tps)
		m.Reps = append(m.Reps, rep)
	}
	m.NsPerOp = NewStat(nsPerOp)
	m.NsPerToken = NewStat(nsPerToken)
	m.TokensPerSecond = NewStat(tokensPerSec)
	if recordAllocs && len(allocsPerOp) > 0 {
		a := NewStat(allocsPerOp)
		b := NewStat(allocBytesPerOp)
		m.AllocsPerOp = &a
		m.AllocBytesPerOp = &b
	}
	return m, nil
}
