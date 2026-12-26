package vdevice

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"slices"

	"go.yaml.in/yaml/v3"
)

// Measurement kinds of a Calibration.
const (
	MeasureDecode = "decode" // generation speed at a context position
	MeasureTTFT   = "ttft"   // time to first token for a prompt (prefill plus one token)
	MeasureLoad   = "load"   // model load time
)

// Calibration is a set of real measurements of one device (or a node's
// CPU) running one model, from which the device's efficiency and the node's
// disk speed are fitted. It is the input of `tingly-infer vdevice
// calibrate`; eval-perf reports convert into it.
type Calibration struct {
	// Scenario is the base profile or scenario file the measurements are
	// fitted against: its peak bandwidth and compute stay, the efficiency
	// moves.
	Scenario string `json:"scenario" yaml:"scenario"`
	// Node and Device select what was measured: an accelerator's engine name
	// or CPU (empty means CPU). Node empty means the first node.
	Node   string `json:"node,omitempty" yaml:"node,omitempty"`
	Device string `json:"device,omitempty" yaml:"device,omitempty"`
	// Model is the GGUF the measurements ran (only its header is read).
	Model string `json:"model,omitempty" yaml:"model,omitempty"`
	// Source says where the numbers come from (a report path, a machine).
	Source       string        `json:"source,omitempty" yaml:"source,omitempty"`
	Measurements []Measurement `json:"measurements" yaml:"measurements"`
}

// Measurement is one observed number. Decode gives TokensPerSecond at
// context position Tokens; TTFT gives Ms for a prompt of Tokens; Load gives
// Ms.
type Measurement struct {
	Kind            string  `json:"kind" yaml:"kind"`
	Tokens          int     `json:"tokens,omitempty" yaml:"tokens,omitempty"`
	TokensPerSecond float64 `json:"tokensPerSecond,omitempty" yaml:"tokensPerSecond,omitempty"`
	Ms              float64 `json:"ms,omitempty" yaml:"ms,omitempty"`
}

// LoadCalibration parses a calibration file (YAML or JSON, strict).
func LoadCalibration(path string) (Calibration, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Calibration{}, fmt.Errorf("vdevice: %w", err)
	}
	var c Calibration
	dec := yaml.NewDecoder(bytes.NewReader(data))
	dec.KnownFields(true)
	if err := dec.Decode(&c); err != nil {
		return Calibration{}, fmt.Errorf("vdevice: calibration %s: %w", path, err)
	}
	return c, c.Validate()
}

// Validate checks the measurements.
func (c Calibration) Validate() error {
	if c.Scenario == "" {
		return errors.New("vdevice: calibration needs a base scenario")
	}
	if len(c.Measurements) == 0 {
		return errors.New("vdevice: calibration has no measurements")
	}
	for i, m := range c.Measurements {
		ok := false
		switch m.Kind {
		case MeasureDecode:
			ok = m.TokensPerSecond > 0 && m.Tokens >= 0
		case MeasureTTFT:
			ok = m.Ms > 0 && m.Tokens > 0
		case MeasureLoad:
			ok = m.Ms > 0
		}
		if !ok || !finite(m.TokensPerSecond) || !finite(m.Ms) {
			return fmt.Errorf("vdevice: measurement %d (%s): decode needs tokensPerSecond, ttft needs tokens and ms, load needs ms (kinds: %s)", i, m.Kind,
				fmt.Sprint(slices.Sorted(slices.Values([]string{MeasureDecode, MeasureTTFT, MeasureLoad}))))
		}
	}
	return nil
}
