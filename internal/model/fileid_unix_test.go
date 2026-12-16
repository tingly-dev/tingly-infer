//go:build unix

package model

import (
	"os"
	"syscall"
	"testing"
	"time"
)

// statInfo carries a chosen Stat_t so the identity helper can be tested without
// a filesystem that reports a zero inode.
type statInfo struct {
	sys *syscall.Stat_t
}

func (s statInfo) Name() string       { return "fake" }
func (s statInfo) Size() int64        { return 1 }
func (s statInfo) Mode() os.FileMode  { return 0 }
func (s statInfo) ModTime() time.Time { return time.Time{} }
func (s statInfo) IsDir() bool        { return false }
func (s statInfo) Sys() any           { return s.sys }

func TestFileIdentityRejectsZeroInode(t *testing.T) {
	if _, _, ok := fileIdentity("fake", statInfo{sys: &syscall.Stat_t{}}); ok {
		t.Fatal("zero inode accepted as a usable identity")
	}
	dev, ino, ok := fileIdentity("fake", statInfo{sys: &syscall.Stat_t{Dev: 7, Ino: 42}})
	if !ok || dev != 7 || ino != 42 {
		t.Fatalf("identity: dev=%d ino=%d ok=%v", dev, ino, ok)
	}
}
