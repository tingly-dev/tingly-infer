package evalperf

import (
	"fmt"
	"math"
	"strings"

	"github.com/tingly-dev/tingly-infer/internal/bench"
)

// FormatTable renders the report for a terminal. Every metric lists its
// median, observed min/max and repetition count; the JSON carries the same
// numbers plus all raw samples.
func FormatTable(r Report) string {
	var b strings.Builder
	fmt.Fprintf(&b, "local performance eval  model=%s  id=%s  engine=%s  engine_version=%s  quant=%s\n",
		r.Model.Name, r.Model.ID, r.Fingerprint.Engine, orDash(r.Fingerprint.EngineVersion), r.Fingerprint.Quant)
	fmt.Fprintf(&b, "runtime=%s  os=%s  date=%s\n",
		r.Fingerprint.RuntimeVersion, r.Fingerprint.OS, r.Fingerprint.Date)
	fmt.Fprintf(&b, "cpu=%s  cores=%d  ram_mib=%d  gpu=%s  loadavg=%s -> %s  shared_host=%t\n",
		r.Fingerprint.Hardware.CPUModel, r.Fingerprint.Hardware.Cores, r.Fingerprint.Hardware.RAMBytes>>20,
		orDash(r.Fingerprint.Hardware.GPU),
		loadString(r.Fingerprint.Hardware.LoadAvgStart), loadString(r.Fingerprint.Hardware.LoadAvgEnd),
		r.Fingerprint.Hardware.SharedHost)
	if cfg := canonical(r.Fingerprint.Config); cfg != "" && cfg != "null" {
		fmt.Fprintf(&b, "config=%s\n", cfg)
	}
	for _, note := range r.Notes {
		fmt.Fprintf(&b, "note: %s\n", note)
	}
	b.WriteByte('\n')

	rows := make([][]string, 0, len(r.Metrics()))
	for _, m := range r.Metrics() {
		rows = append(rows, []string{
			m.Name,
			m.Unit,
			formatStat(m.Value),
			fmt.Sprintf("%d", m.Value.N),
			fmt.Sprintf("%.0f%%", m.Tolerance),
		})
	}
	writeTable(&b, []string{"metric", "unit", "median (min-max)", "n", "tol"}, rows)
	return b.String()
}

// FormatComparison renders fingerprint warnings followed by per-dimension
// deltas and pass/improve/regress verdicts.
func FormatComparison(c Comparison) string {
	var b strings.Builder
	for _, w := range c.Warnings {
		fmt.Fprintf(&b, "warning: fingerprint mismatch: %s\n", w)
	}
	if len(c.Warnings) > 0 {
		b.WriteString("warning: comparing anyway; treat deltas as approximate\n")
	}
	if len(c.Warnings) > 0 {
		b.WriteByte('\n')
	}
	rows := make([][]string, 0, len(c.Rows))
	var pass, improve, regress, na int
	for _, row := range c.Rows {
		base, cur := "-", "-"
		if row.Baseline.N > 0 {
			base = formatNumber(row.Baseline.Median)
		}
		if row.Current.N > 0 {
			cur = formatNumber(row.Current.Median)
		}
		change := "n/a"
		if row.ChangeValid {
			change = fmt.Sprintf("%+.1f%%", row.ChangePercent)
		}
		verdict := row.Verdict
		if row.Note != "" {
			verdict += " (" + row.Note + ")"
		}
		switch row.Verdict {
		case VerdictPass:
			pass++
		case VerdictImprove:
			improve++
		case VerdictRegress:
			regress++
		default:
			na++
		}
		rows = append(rows, []string{
			row.Name, row.Unit, base, cur, change,
			fmt.Sprintf("%.0f%%", row.Tolerance), verdict,
		})
	}
	writeTable(&b, []string{"metric", "unit", "baseline", "current", "change", "tol", "verdict"}, rows)
	fmt.Fprintf(&b, "\nsummary: %d pass, %d improve, %d regress, %d n/a\n", pass, improve, regress, na)
	return b.String()
}

func formatStat(s bench.Stat) string {
	if s.N == 0 {
		return "-"
	}
	if s.N == 1 && s.Min == s.Max {
		return formatNumber(s.Median)
	}
	return fmt.Sprintf("%s (%s-%s)", formatNumber(s.Median), formatNumber(s.Min), formatNumber(s.Max))
}

func formatNumber(v float64) string {
	switch a := math.Abs(v); {
	case a == 0:
		return "0"
	case a >= 1000:
		return fmt.Sprintf("%.0f", v)
	case a >= 100:
		return fmt.Sprintf("%.1f", v)
	case a >= 1:
		return fmt.Sprintf("%.2f", v)
	default:
		return fmt.Sprintf("%.3f", v)
	}
}

func orDash(s string) string {
	if s == "" {
		return "-"
	}
	return s
}

func loadString(load []float64) string {
	if len(load) < 3 {
		return "-"
	}
	return fmt.Sprintf("%.2f/%.2f/%.2f", load[0], load[1], load[2])
}

func writeTable(b *strings.Builder, header []string, rows [][]string) {
	widths := make([]int, len(header))
	for i, h := range header {
		widths[i] = len(h)
	}
	for _, row := range rows {
		for i, cell := range row {
			if i < len(widths) && len(cell) > widths[i] {
				widths[i] = len(cell)
			}
		}
	}
	writeRow := func(row []string) {
		for i, cell := range row {
			if i > 0 {
				b.WriteString("  ")
			}
			b.WriteString(cell)
			if i < len(row)-1 {
				b.WriteString(strings.Repeat(" ", widths[i]-len(cell)))
			}
		}
		b.WriteByte('\n')
	}
	writeRow(header)
	for _, row := range rows {
		writeRow(row)
	}
}
