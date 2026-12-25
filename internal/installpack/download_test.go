package installpack

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func sumOf(b []byte) string { return fmt.Sprintf("%x", sha256.Sum256(b)) }

// rangeServer serves payload, honoring Range requests and optionally failing
// the first response partway through.
type rangeServer struct {
	payload   []byte
	hits      atomic.Int32
	failFirst bool
	blockOnce chan struct{}
}

func (s *rangeServer) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	hit := s.hits.Add(1)
	start := 0
	if v := r.Header.Get("Range"); v != "" {
		start, _ = strconv.Atoi(strings.TrimSuffix(strings.TrimPrefix(v, "bytes="), "-"))
	}
	if s.blockOnce != nil && hit == 1 {
		w.Header().Set("Content-Length", strconv.Itoa(len(s.payload)))
		w.WriteHeader(http.StatusOK)
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
		select {
		case <-s.blockOnce:
		case <-r.Context().Done():
		}
		return
	}
	body := s.payload[start:]
	if start > 0 {
		w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", start, len(s.payload)-1, len(s.payload)))
		w.Header().Set("Content-Length", strconv.Itoa(len(body)))
		w.WriteHeader(http.StatusPartialContent)
	} else {
		w.Header().Set("Content-Length", strconv.Itoa(len(body)))
		w.WriteHeader(http.StatusOK)
	}
	if s.failFirst && hit == 1 && len(body) > 10 {
		w.Write(body[:len(body)/2])
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
		// Returning with a shorter body than Content-Length makes the server
		// close the connection, which the client sees as an unexpected EOF.
		return
	}
	w.Write(body)
}

func TestDownloadCacheVerifyAndOffline(t *testing.T) {
	payload := []byte(strings.Repeat("pack", 64))
	rs := &rangeServer{payload: payload}
	srv := httptest.NewServer(rs)
	defer srv.Close()
	dir := t.TempDir()
	path := filepath.Join(dir, "test.zip")
	sum := sumOf(payload)

	// A wrong file in place is replaced, and a verified copy avoids network.
	if err := os.WriteFile(path, []byte("partial"), 0o600); err != nil {
		t.Fatal(err)
	}
	fromCache, err := Download(context.Background(), srv.Client(), srv.URL, path, "test.zip", int64(len(payload)), sum, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	if fromCache {
		t.Fatal("reported cache hit for an unverified file")
	}
	if data, err := os.ReadFile(path); err != nil || string(data) != string(payload) {
		t.Fatal(data, err)
	}
	var calls int
	fromCache, err = Download(context.Background(), srv.Client(), "http://127.0.0.1:1/unreachable", path, "test.zip", int64(len(payload)), sum, false, func(done, total int64) {
		calls++
		if done != int64(len(payload)) || total != int64(len(payload)) {
			t.Fatalf("progress = %d/%d", done, total)
		}
	})
	if err != nil || !fromCache || calls != 1 {
		t.Fatalf("cache hit: fromCache=%v calls=%d err=%v", fromCache, calls, err)
	}

	// Bad pins are rejected and never replace the verified archive.
	for _, bad := range []struct {
		size int64
		sum  string
	}{
		{int64(len(payload)) - 1, sum},
		{int64(len(payload)) + 1, sum},
		{int64(len(payload)), sumOf([]byte("next"))},
	} {
		if _, err := Download(context.Background(), srv.Client(), srv.URL, path, "test.zip", bad.size, bad.sum, false, nil); err == nil {
			t.Fatalf("accepted size=%d sum=%s", bad.size, bad.sum)
		}
	}
	if data, err := os.ReadFile(path); err != nil || string(data) != string(payload) {
		t.Fatal("failed verification damaged the cached archive")
	}

	// Offline refuses a missing archive without touching the network.
	missing := filepath.Join(dir, "missing.zip")
	before := rs.hits.Load()
	_, err = Download(context.Background(), srv.Client(), srv.URL, missing, "missing.zip", int64(len(payload)), sum, true, nil)
	if !errors.Is(err, ErrOffline) {
		t.Fatalf("offline error = %v", err)
	}
	if rs.hits.Load() != before {
		t.Fatal("offline download made a network request")
	}
}

func TestDownloadResumesRangeAndProgress(t *testing.T) {
	payload := []byte(strings.Repeat("0123456789", 300<<10)) // ~3 MiB
	sum := sumOf(payload)
	rs := &rangeServer{payload: payload}
	srv := httptest.NewServer(rs)
	defer srv.Close()
	dir := t.TempDir()
	path := filepath.Join(dir, "model.bin")
	// Pre-seed a partial file as an interrupted run would leave it.
	const have = 700000
	if err := os.WriteFile(path+".part", payload[:have], 0o644); err != nil {
		t.Fatal(err)
	}
	var updates []progressUpdate
	_, err := Download(context.Background(), srv.Client(), srv.URL, path, "model.bin", int64(len(payload)), sum, false, func(done, total int64) {
		updates = append(updates, progressUpdate{done, total})
	})
	if err != nil {
		t.Fatal(err)
	}
	if data, err := os.ReadFile(path); err != nil || string(data) != string(payload) {
		t.Fatal("resumed file differs", err)
	}
	if _, err := os.Stat(path + ".part"); !os.IsNotExist(err) {
		t.Fatal(".part left behind")
	}
	if len(updates) < 2 {
		t.Fatalf("got %d progress update(s), want at least 2", len(updates))
	}
	last := updates[len(updates)-1]
	if last.done != int64(len(payload)) || last.total != int64(len(payload)) {
		t.Fatalf("final progress = %d/%d", last.done, last.total)
	}
	for i := 1; i < len(updates); i++ {
		if updates[i].done < updates[i-1].done {
			t.Fatalf("progress went backwards: %v", updates)
		}
	}
}

func TestDownloadShortBodyResumes(t *testing.T) {
	payload := []byte(strings.Repeat("abcdefgh", 64<<10))
	sum := sumOf(payload)
	rs := &rangeServer{payload: payload, failFirst: true}
	srv := httptest.NewServer(rs)
	defer srv.Close()
	path := filepath.Join(t.TempDir(), "short.bin")
	if _, err := Download(context.Background(), srv.Client(), srv.URL, path, "short.bin", int64(len(payload)), sum, false, nil); err != nil {
		t.Fatal(err)
	}
	if data, err := os.ReadFile(path); err != nil || string(data) != string(payload) {
		t.Fatal("short response was not resumed", err)
	}
	if rs.hits.Load() < 2 {
		t.Fatalf("server hits = %d, want a resumed second request", rs.hits.Load())
	}
}

func TestDownloadCancelKeepsPartialForResume(t *testing.T) {
	payload := []byte(strings.Repeat("xyz", 256<<10))
	sum := sumOf(payload)
	rs := &rangeServer{payload: payload, blockOnce: make(chan struct{})}
	srv := httptest.NewServer(rs)
	defer srv.Close()
	path := filepath.Join(t.TempDir(), "cancel.bin")
	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()
	_, err := Download(ctx, srv.Client(), srv.URL, path, "cancel.bin", int64(len(payload)), sum, false, nil)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("error = %v, want deadline", err)
	}
	// The second call resumes without blocking.
	close(rs.blockOnce)
	if _, err := Download(context.Background(), srv.Client(), srv.URL, path, "cancel.bin", int64(len(payload)), sum, false, nil); err != nil {
		t.Fatal(err)
	}
	if data, err := os.ReadFile(path); err != nil || string(data) != string(payload) {
		t.Fatal("file after resume differs", err)
	}
}

type progressUpdate struct{ done, total int64 }

func TestInstallStagedAndRepair(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "lib", "v1", "linux-amd64-cpu")
	stage := func(_ context.Context, s string) error {
		return os.WriteFile(filepath.Join(s, "libok.so"), []byte("ok"), 0o644)
	}
	seal := func(s string) error { return os.WriteFile(filepath.Join(s, "receipt"), []byte("sealed"), 0o644) }
	verify := func(d string) error {
		data, err := os.ReadFile(filepath.Join(d, "receipt"))
		if err != nil {
			return err
		}
		if string(data) != "sealed" {
			return errors.New("bad receipt")
		}
		return nil
	}
	state, err := Install(context.Background(), InstallOptions{Dir: dir, Stage: stage, Seal: seal, Verify: verify})
	if err != nil || state != StateInstalled {
		t.Fatalf("state=%q err=%v", state, err)
	}
	state, err = Install(context.Background(), InstallOptions{Dir: dir, Stage: stage, Seal: seal, Verify: verify})
	if err != nil || state != StatePresent {
		t.Fatalf("second state=%q err=%v", state, err)
	}
	// Damage then repair: the broken copy is rotated aside.
	if err := os.WriteFile(filepath.Join(dir, "receipt"), []byte("bad"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Install(context.Background(), InstallOptions{Dir: dir, Stage: stage, Seal: seal, Verify: verify, NoRepair: true}); err == nil {
		t.Fatal("NoRepair accepted a damaged installation")
	}
	state, err = Install(context.Background(), InstallOptions{Dir: dir, Stage: stage, Seal: seal, Verify: verify})
	if err != nil || state != StateInstalled {
		t.Fatalf("repair state=%q err=%v", state, err)
	}
	entries, _ := os.ReadDir(filepath.Dir(dir))
	var backups int
	for _, e := range entries {
		if strings.HasPrefix(e.Name(), "linux-amd64-cpu.invalid-") {
			backups++
		}
	}
	if backups != 1 {
		t.Fatalf("backups = %d, want 1", backups)
	}
}

// TestDownloadConcurrentSameArchive proves two callers racing on the same
// archive share one download and both observe verified bytes.
func TestDownloadConcurrentSameArchive(t *testing.T) {
	payload := []byte(strings.Repeat("concurrent-pack", 1<<10))
	sum := sumOf(payload)
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		time.Sleep(50 * time.Millisecond)
		_, _ = w.Write(payload)
	}))
	defer srv.Close()
	path := filepath.Join(t.TempDir(), "shared.zip")
	const callers = 4
	errs := make(chan error, callers)
	start := make(chan struct{})
	for range callers {
		go func() {
			<-start
			_, err := Download(context.Background(), srv.Client(), srv.URL, path, "shared.zip", int64(len(payload)), sum, false, nil)
			errs <- err
		}()
	}
	close(start)
	for range callers {
		if err := <-errs; err != nil {
			t.Fatalf("concurrent download: %v", err)
		}
	}
	if data, err := os.ReadFile(path); err != nil || string(data) != string(payload) {
		t.Fatal("published archive differs", err)
	}
	if hits.Load() != 1 {
		t.Fatalf("server hits = %d, want one shared download", hits.Load())
	}
	if _, err := os.Stat(path + ".lock"); !os.IsNotExist(err) {
		t.Fatal("lock file left behind")
	}
}

// TestInstallConcurrentSameTarget proves concurrent installs of one runtime
// directory serialize; one stages and the other observes the installed copy.
func TestInstallConcurrentSameTarget(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "lib", "v1", "linux-amd64-cpu")
	var staged atomic.Int32
	opt := InstallOptions{
		Dir: dir,
		Stage: func(_ context.Context, s string) error {
			staged.Add(1)
			time.Sleep(30 * time.Millisecond)
			return os.WriteFile(filepath.Join(s, "libok.so"), []byte("ok"), 0o644)
		},
		Seal: func(s string) error { return os.WriteFile(filepath.Join(s, "receipt"), []byte("sealed"), 0o644) },
		Verify: func(d string) error {
			data, err := os.ReadFile(filepath.Join(d, "receipt"))
			if err != nil {
				return err
			}
			if string(data) != "sealed" {
				return errors.New("bad receipt")
			}
			return nil
		},
	}
	const callers = 4
	start := make(chan struct{})
	results := make(chan struct {
		state string
		err   error
	}, callers)
	for range callers {
		go func() {
			<-start
			state, err := Install(context.Background(), opt)
			results <- struct {
				state string
				err   error
			}{state, err}
		}()
	}
	close(start)
	states := map[string]int{}
	for range callers {
		r := <-results
		if r.err != nil {
			t.Fatalf("concurrent install: %v", r.err)
		}
		states[r.state]++
	}
	if states[StateInstalled] != 1 || states[StatePresent] != callers-1 {
		t.Fatalf("states = %v", states)
	}
	if staged.Load() != 1 {
		t.Fatalf("staged %d time(s), want 1", staged.Load())
	}
}
