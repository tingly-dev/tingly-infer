package runtime

import (
	"encoding/binary"
	"testing"
)

func TestParseStatmRSS(t *testing.T) {
	cases := []struct {
		name     string
		data     string
		pageSize uint64
		want     uint64
	}{
		{"resident pages", "1000 250 10 0 0 0 0\n", 16384, 250 * 16384},
		{"tabs and CRLF", "100\t42\t0\t0\t0\t0\t0\r\n", 4096, 42 * 4096},
		{"missing resident", "1000\n", 4096, 0},
		{"malformed resident", "1000 x\n", 4096, 0},
		{"zero page size", "1000 250\n", 0, 0},
		{"overflow", "1000 18446744073709551615\n", 4096, 0},
	}
	for _, tc := range cases {
		if got := parseStatmRSS(tc.data, tc.pageSize); got != tc.want {
			t.Errorf("%s: parseStatmRSS(%q, %d) = %d, want %d", tc.name, tc.data, tc.pageSize, got, tc.want)
		}
	}
}

func TestParseRusageResidentSize(t *testing.T) {
	// ABI constants from macOS <sys/resource.h>: RUSAGE_INFO_V2 is flavor 2,
	// resident_size is the seventh uint64 after the 16-byte UUID (offset 64),
	// and sizeof(rusage_info_v2) is 160 bytes.
	if rusageInfoV2 != 2 || rusageInfoV2ResidentOffset != 64 || rusageInfoV2Size != 160 {
		t.Fatalf("rusage_info_v2 ABI mismatch: flavor=%d offset=%d size=%d, want 2/64/160",
			rusageInfoV2, rusageInfoV2ResidentOffset, rusageInfoV2Size)
	}
	buf := make([]byte, rusageInfoV2Size)
	// Write the resident size directly at the documented offset and put a
	// distinct value in ri_phys_footprint so picking the wrong field fails.
	binary.NativeEndian.PutUint64(buf[64:], 3<<30)
	binary.NativeEndian.PutUint64(buf[72:], 7<<30)
	if got := parseRusageResidentSize(buf); got != 3<<30 {
		t.Fatalf("parseRusageResidentSize = %d, want %d", got, uint64(3<<30))
	}
	for _, n := range []int{0, 8, 64, 71} {
		if got := parseRusageResidentSize(buf[:n]); got != 0 {
			t.Errorf("short buffer (%d bytes): got %d, want 0", n, got)
		}
	}
}
