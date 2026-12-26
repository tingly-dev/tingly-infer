package placement

import (
	"bufio"
	"bytes"
	"context"
	"os"
	"os/exec"
	"regexp"
	"strconv"
	"strings"
	"time"
)

// nvidiaTopoTimeout bounds nvidia-smi topo -m.
const nvidiaTopoTimeout = 3 * time.Second

// ProbeNVLinks reads the NVIDIA link matrix (nvidia-smi topo -m) and returns
// one Link per GPU pair under llama.cpp's CUDA device names. It returns nil
// when nvidia-smi is missing or fails, or when CUDA_VISIBLE_DEVICES uses
// UUIDs. Like setup's pre-install probe it assumes nvidia-smi index order
// is CUDA order, which holds for identical cards (CUDA's fastest-first order
// ties break by PCI bus id) and therefore for every group the split-mode
// rules would run tensor-parallel.
func ProbeNVLinks() []Link {
	path, err := exec.LookPath("nvidia-smi")
	if err != nil {
		return nil
	}
	ctx, cancel := context.WithTimeout(context.Background(), nvidiaTopoTimeout)
	defer cancel()
	out, err := exec.CommandContext(ctx, path, "topo", "-m").Output()
	if err != nil {
		return nil
	}
	return ParseNvidiaTopo(out, os.Getenv("CUDA_VISIBLE_DEVICES"))
}

var ansi = regexp.MustCompile("\x1b\\[[0-9;]*m")

// ParseNvidiaTopo parses nvidia-smi topo -m output. NV<n> cells become
// nvlink links with n bonded links; PIX, PXB, PHB, NODE and SYS become pcie.
// visible is CUDA_VISIBLE_DEVICES: a numeric list renumbers and filters the
// GPUs as CUDA sees them, other non-empty values disable the mapping.
func ParseNvidiaTopo(out []byte, visible string) []Link {
	cuda := map[int]int{} // nvidia-smi index -> CUDA index
	if v := strings.TrimSpace(visible); v != "" {
		for i, f := range strings.Split(v, ",") {
			n, err := strconv.Atoi(strings.TrimSpace(f))
			if err != nil || n < 0 {
				return nil
			}
			cuda[n] = i
		}
	}
	name := func(smi int) (string, bool) {
		if len(cuda) == 0 {
			return "CUDA" + strconv.Itoa(smi), true
		}
		i, ok := cuda[smi]
		return "CUDA" + strconv.Itoa(i), ok
	}
	var cols []int // header column -> GPU index, -1 for other columns
	var links []Link
	sc := bufio.NewScanner(bytes.NewReader(ansi.ReplaceAll(out, nil)))
	for sc.Scan() {
		f := strings.Fields(sc.Text())
		if len(f) == 0 {
			continue
		}
		if cols == nil {
			if !strings.HasPrefix(f[0], "GPU") {
				continue
			}
			for _, h := range f {
				n, err := strconv.Atoi(strings.TrimPrefix(h, "GPU"))
				if !strings.HasPrefix(h, "GPU") || err != nil {
					break // CPU Affinity and later columns
				}
				cols = append(cols, n)
			}
			continue
		}
		row, err := strconv.Atoi(strings.TrimPrefix(f[0], "GPU"))
		if !strings.HasPrefix(f[0], "GPU") || err != nil {
			continue
		}
		for c, g := range cols {
			if c+1 >= len(f) || g <= row {
				continue
			}
			a, okA := name(row)
			b, okB := name(g)
			if !okA || !okB {
				continue
			}
			cell := f[c+1]
			switch {
			case strings.HasPrefix(cell, "NV"):
				n, _ := strconv.Atoi(cell[2:])
				// About 25 GB/s per direction per NVLink 3 link [inferred].
				links = append(links, Link{A: a, B: b, Kind: LinkNVLink, Bandwidth: float64(max(n, 1)) * 25e9})
			case cell == "PIX" || cell == "PXB" || cell == "PHB" || cell == "NODE" || cell == "SYS":
				links = append(links, Link{A: a, B: b, Kind: LinkPCIe})
			}
		}
	}
	return links
}
