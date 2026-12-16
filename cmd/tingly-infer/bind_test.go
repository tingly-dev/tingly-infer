package main

import "testing"

func TestBindHostHelpers(t *testing.T) {
	for _, tc := range []struct {
		host       string
		advertised string
		isLoopback bool
	}{
		{"127.0.0.1", "127.0.0.1", true},
		{"::1", "::1", true},
		{"localhost", "localhost", true},
		{"0.0.0.0", "127.0.0.1", false},
		{"::", "127.0.0.1", false},
		{"192.168.1.10", "192.168.1.10", false},
		{"example.invalid", "example.invalid", false},
	} {
		if got := advertisedHost(tc.host); got != tc.advertised {
			t.Errorf("advertisedHost(%q) = %q, want %q", tc.host, got, tc.advertised)
		}
		if got := loopbackHost(tc.host); got != tc.isLoopback {
			t.Errorf("loopbackHost(%q) = %v, want %v", tc.host, got, tc.isLoopback)
		}
	}
}
