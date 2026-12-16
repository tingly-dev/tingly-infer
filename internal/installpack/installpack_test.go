package installpack

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

func names(t *testing.T, dir string) []string {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	var out []string
	for _, entry := range entries {
		out = append(out, entry.Name())
	}
	return out
}

func TestMoveAsideRenamesDirectory(t *testing.T) {
	parent := t.TempDir()
	dir := filepath.Join(parent, "linux-amd64-cpu")
	if err := os.MkdirAll(dir, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "libllama.so"), []byte("lib"), 0644); err != nil {
		t.Fatal(err)
	}
	now := time.Date(2026, 12, 16, 9, 30, 0, 0, time.UTC)
	backup, removed, err := MoveAside(dir, now)
	if err != nil {
		t.Fatal(err)
	}
	if want := filepath.Join(parent, "linux-amd64-cpu.invalid-20261216T093000Z"); backup != want {
		t.Fatalf("backup = %q, want %q", backup, want)
	}
	if len(removed) != 0 {
		t.Fatalf("removed = %v", removed)
	}
	if _, err := os.Lstat(dir); !os.IsNotExist(err) {
		t.Fatalf("directory still present: %v", err)
	}
	if data, err := os.ReadFile(filepath.Join(backup, "libllama.so")); err != nil || string(data) != "lib" {
		t.Fatalf("backup content = %q, %v", data, err)
	}
}

func TestMoveAsideKeepsTwoNewest(t *testing.T) {
	parent := t.TempDir()
	dir := filepath.Join(parent, "target")
	if err := os.MkdirAll(dir, 0755); err != nil {
		t.Fatal(err)
	}
	old := []string{
		filepath.Join(parent, "target.invalid-20200101T000000Z"),
		filepath.Join(parent, "target.invalid-20200102T000000Z"),
	}
	for _, path := range old {
		if err := os.MkdirAll(path, 0755); err != nil {
			t.Fatal(err)
		}
	}
	now := time.Date(2026, 12, 16, 9, 30, 0, 0, time.UTC)
	backup, removed, err := MoveAside(dir, now)
	if err != nil {
		t.Fatal(err)
	}
	if len(removed) != 1 || removed[0] != old[0] {
		t.Fatalf("removed = %v, want [%s]", removed, old[0])
	}
	got := names(t, parent)
	if len(got) != 2 {
		t.Fatalf("entries = %v, want two backups", got)
	}
	if _, err := os.Lstat(old[1]); err != nil {
		t.Fatalf("second-oldest backup removed: %v", err)
	}
	if _, err := os.Lstat(backup); err != nil {
		t.Fatalf("new backup missing: %v", err)
	}
}

func TestMoveAsideAvoidsSameSecondCollision(t *testing.T) {
	parent := t.TempDir()
	dir := filepath.Join(parent, "target")
	if err := os.MkdirAll(dir, 0755); err != nil {
		t.Fatal(err)
	}
	now := time.Date(2026, 12, 16, 9, 30, 0, 0, time.UTC)
	first := filepath.Join(parent, "target.invalid-20261216T093000Z")
	if err := os.MkdirAll(first, 0755); err != nil {
		t.Fatal(err)
	}
	backup, _, err := MoveAside(dir, now)
	if err != nil {
		t.Fatal(err)
	}
	if want := first + "-02"; backup != want {
		t.Fatalf("backup = %q, want %q", backup, want)
	}
	if _, err := os.Lstat(first); err != nil {
		t.Fatalf("first backup lost: %v", err)
	}
}

func TestMoveAsideProtectsFreshBackupWhenClockMovesBack(t *testing.T) {
	parent := t.TempDir()
	dir := filepath.Join(parent, "target")
	if err := os.MkdirAll(dir, 0755); err != nil {
		t.Fatal(err)
	}
	future := []string{
		filepath.Join(parent, "target.invalid-20270101T000000Z"),
		filepath.Join(parent, "target.invalid-20270102T000000Z"),
	}
	for _, path := range future {
		if err := os.MkdirAll(path, 0755); err != nil {
			t.Fatal(err)
		}
	}
	now := time.Date(2026, 12, 16, 9, 30, 0, 0, time.UTC)
	backup, removed, err := MoveAside(dir, now)
	if err != nil {
		t.Fatal(err)
	}
	if len(removed) != 1 || removed[0] != future[0] {
		t.Fatalf("removed = %v, want [%s]", removed, future[0])
	}
	if _, err := os.Lstat(backup); err != nil {
		t.Fatalf("fresh backup was pruned: %v", err)
	}
	if _, err := os.Lstat(future[1]); err != nil {
		t.Fatalf("newest future backup removed: %v", err)
	}
}

func TestRepairEnabled(t *testing.T) {
	for _, tc := range []struct {
		name     string
		noRepair bool
		env      string
		want     bool
		ok       bool
	}{
		{"default", false, "", true, true},
		{"flag", true, "", false, true},
		{"env-true", false, "1", false, true},
		{"env-false", false, "0", true, true},
		{"flag-wins-over-false-env", true, "0", false, true},
		{"malformed-env", false, "yes", false, false},
		{"malformed-env-with-flag", true, "yes", false, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("TEST_INSTALLPACK_REPAIR", tc.env)
			got, err := RepairEnabled(tc.noRepair, "TEST_INSTALLPACK_REPAIR")
			if (err == nil) != tc.ok {
				t.Fatalf("err = %v, want ok = %v", err, tc.ok)
			}
			if err == nil && got != tc.want {
				t.Fatalf("got = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestEnvTrue(t *testing.T) {
	for _, tc := range []struct {
		value string
		want  bool
		ok    bool
	}{
		{"", false, true},
		{"1", true, true},
		{"true", true, true},
		{"0", false, true},
		{"false", false, true},
		{"yes", false, false},
	} {
		t.Run(tc.value, func(t *testing.T) {
			t.Setenv("TEST_INSTALLPACK_ENV", tc.value)
			got, err := EnvTrue("TEST_INSTALLPACK_ENV")
			if (err == nil) != tc.ok {
				t.Fatalf("err = %v, want ok = %v", err, tc.ok)
			}
			if err == nil && got != tc.want {
				t.Fatalf("got = %v, want %v", got, tc.want)
			}
		})
	}
}
