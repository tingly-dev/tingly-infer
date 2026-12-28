package bench

import (
	"bytes"
	"encoding/json"
	"os"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
)

func TestBenchPairs(t *testing.T) {
	path, lib := os.Getenv("TINGLY_SMOL_Q4"), testassets.Getenv("YZMA_LIB")
	if path == "" || lib == "" {
		testassets.Skip(t, "set TINGLY_SMOL_Q4 and YZMA_LIB")
	}
	r, err := infer.Open(path, infer.CPUOptions{Library: lib, Context: 512, PrefixSlots: 1})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	var b bytes.Buffer
	if err := Single(&b, r, time.Second, 1, 4, time.Minute, "test"); err != nil {
		t.Fatal(err)
	}
	lines := bytes.Split(bytes.TrimSpace(b.Bytes()), []byte("\n"))
	if len(lines) != 2 || bytes.Contains(b.Bytes(), []byte(prompt)) || bytes.Contains(b.Bytes(), []byte(path)) {
		t.Fatal("expected two content-free samples")
	}
	var rows [2]record
	for i, line := range lines {
		if err := json.Unmarshal(line, &rows[i]); err != nil {
			t.Fatal(err)
		}
		row := rows[i]
		if row.Iteration != 1 || row.LoadMS != 1000 || row.Sample.Prefill <= 0 || row.Model.ID != r.ID() || row.Sample.Cached+row.Sample.Written != row.Sample.Prompt {
			t.Fatal(row)
		}
	}
	if rows[0].Phase != "cold" || rows[0].Sample.Cached != 0 || rows[1].Phase != "warm" || rows[1].Sample.Cached <= 0 || rows[0].TextSHA != rows[1].TextSHA {
		t.Fatal(rows)
	}
}
