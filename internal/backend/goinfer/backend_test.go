package goinfer

import "testing"

func TestCheckBackend(t *testing.T) {
	for _, tc := range []struct {
		actual   string
		resident bool
		capacity int
		ok       bool
	}{
		{"cpu", false, 0, false}, {"cuda", false, 2048, false}, {"cuda", true, 1024, false}, {"cuda", true, 2048, true},
	} {
		err := checkBackend("cuda", 2048, tc.actual, tc.resident, tc.capacity)
		if (err == nil) != tc.ok {
			t.Errorf("%+v: %v", tc, err)
		}
	}
}
