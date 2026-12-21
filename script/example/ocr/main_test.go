package main

import "testing"

func TestMediaType(t *testing.T) {
	for _, tc := range []struct {
		path, want string
		ok         bool
	}{
		{"receipt.png", "image/png", true},
		{"photo.JPG", "image/jpeg", true},
		{"scan.jpeg", "image/jpeg", true},
		{"anim.gif", "image/gif", true},
		{"page.webp", "", false},
		{"noext", "", false},
	} {
		got, err := mediaType(tc.path)
		if tc.ok {
			if err != nil || got != tc.want {
				t.Errorf("mediaType(%q) = %q, %v; want %q", tc.path, got, err, tc.want)
			}
			continue
		}
		if err == nil {
			t.Errorf("mediaType(%q) = %q; want an error", tc.path, got)
		}
	}
}
