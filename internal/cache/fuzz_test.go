package cache

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// FuzzOffloadFile replaces a spilled KV file with tampered, truncated or
// extended bytes before it is restored. Anything but the exact original must
// fail closed: Restore is never reached and the request runs cold.
func FuzzOffloadFile(f *testing.F) {
	f.Add(uint8(0), []byte{}, uint16(0))
	f.Add(uint8(1), []byte{1}, uint16(70))
	f.Add(uint8(2), []byte{}, uint16(6))
	f.Add(uint8(3), []byte("TIKV1\x00"), uint16(0))
	f.Add(uint8(4), []byte("garbage"), uint16(100))
	root := filepath.Join(f.TempDir(), "kv")
	f.Fuzz(func(t *testing.T, mode uint8, patch []byte, at uint16) {
		tier, err := NewTier(OffloadConfig{HostBytes: 100, DiskBytes: 1 << 20, Dir: root, Fingerprint: "model-a"})
		if err != nil {
			t.Fatal(err)
		}
		defer tier.Close()
		kv := &offKV{pad: 64}
		kv.tokens = seq(1, 8)
		r := tier.reserve(&cacheEntry{session: kv}, "", time.Now().Add(time.Minute))
		tier.put(r, kv)
		tier.drain()
		if r.at != onDisk {
			t.Fatal("entry did not spill")
		}
		orig, err := os.ReadFile(r.path)
		if err != nil {
			t.Fatal(err)
		}
		raw := bytes.Clone(orig)
		i := int(at) % (len(raw) + 1)
		switch mode % 5 {
		case 0: // replace the whole file
			raw = patch
		case 1: // overwrite bytes in place
			copy(raw[i:], patch)
		case 2: // truncate
			raw = raw[:i]
		case 3: // insert
			raw = append(raw[:i:i], append(patch, orig[i:]...)...)
		case 4: // append
			raw = append(raw, patch...)
		}
		if err := os.WriteFile(r.path, raw, 0o600); err != nil {
			t.Fatal(err)
		}
		fresh := &offKV{}
		err = tier.load(tier.claim(r), fresh)
		if bytes.Equal(raw, orig) {
			if err != nil || !fresh.restored {
				t.Fatal("untouched file failed to restore", err)
			}
			return
		}
		if err == nil || fresh.restored || len(fresh.tokens) != 0 {
			t.Fatalf("tampered file restored (mode %d)", mode%5)
		}
		if s := tier.Stats(); s.RestoreFailures != 1 || s.Restores != 0 {
			t.Fatal(s)
		}
	})
}
