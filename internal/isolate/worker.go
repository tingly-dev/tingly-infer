package isolate

import (
	"context"
	"crypto/rand"
	"crypto/subtle"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"sync"
	"sync/atomic"
	"time"
)

// Config describes one supervised worker. Zero durations select defaults.
type Config struct {
	Command []string // program and arguments
	Env     []string // added to the host environment
	// HangTimeout kills a child that answers no ping, or leaves a watched
	// call without any event or progress, for this long.
	HangTimeout time.Duration
	// LoadTimeout bounds the handshake and Init of every start.
	LoadTimeout time.Duration
	// MaxBackoff caps the delay between restart attempts.
	MaxBackoff time.Duration
	// Init prepares a new child, for example by loading the model. It runs
	// on the first start and after every restart.
	Init func(ctx context.Context, c *Client) error
	// Status receives status snapshots from pongs, and nil when the child
	// that produced the previous snapshots is gone.
	Status func([]byte)
	Stderr io.Writer // child stdout and stderr, default os.Stderr
}

const (
	DefaultHangTimeout = 2 * time.Minute
	DefaultLoadTimeout = 10 * time.Minute
	DefaultMaxBackoff  = 30 * time.Second
	firstBackoff       = 100 * time.Millisecond
	// stableUptime resets the backoff: a child that ran this long before
	// crashing restarts after the first delay again.
	stableUptime = 30 * time.Second
	stopGrace    = 10 * time.Second
)

// Worker states.
const (
	StateReady      = "ready"
	StateRestarting = "restarting"
	StateClosed     = "closed"
)

// Stats counts lifecycle events since Start. LastExit holds the exit status
// or hang reason of the most recent lost child, never request content.
type Stats struct {
	State           string `json:"state"`
	PID             int    `json:"pid,omitempty"`
	Crashes         uint64 `json:"crashes"`
	Hangs           uint64 `json:"hangs"`
	Kills           uint64 `json:"kills"`
	Restarts        uint64 `json:"restarts"`
	RestartFailures uint64 `json:"restart_failures"`
	LastExit        string `json:"last_exit,omitempty"`
}

// Worker supervises one child process and restarts it after a crash or
// hang until Close.
type Worker struct {
	cfg     Config
	ctx     context.Context // canceled by Close, aborts starts and backoff
	stop    context.CancelFunc
	done    chan struct{}
	mu      sync.Mutex
	proc    *process
	changed chan struct{}
	attempt uint64 // failed restart attempts, wakes waiters
	lastErr error
	stats   Stats
	closed  bool
}

type process struct {
	cmd     *exec.Cmd
	conn    *Conn
	client  *Client
	started time.Time
	exited  chan struct{}
	reason  string // why the child exited, set before exited closes
	hung    bool
	hang    atomic.Pointer[string]
}

func (p *process) kill() { p.cmd.Process.Kill() }

// Start spawns and initializes the first child. A failure there is returned
// and nothing keeps running; later failures restart the child.
func Start(cfg Config) (*Worker, error) {
	if len(cfg.Command) == 0 {
		return nil, errors.New("worker command required")
	}
	if cfg.HangTimeout <= 0 {
		cfg.HangTimeout = DefaultHangTimeout
	}
	if cfg.LoadTimeout <= 0 {
		cfg.LoadTimeout = DefaultLoadTimeout
	}
	if cfg.MaxBackoff <= 0 {
		cfg.MaxBackoff = DefaultMaxBackoff
	}
	if cfg.Stderr == nil {
		cfg.Stderr = os.Stderr
	}
	ctx, stop := context.WithCancel(context.Background())
	w := &Worker{cfg: cfg, ctx: ctx, stop: stop, done: make(chan struct{}), changed: make(chan struct{})}
	p, err := w.spawn()
	if err != nil {
		stop()
		close(w.done)
		return nil, err
	}
	w.mu.Lock()
	w.proc, w.stats.State = p, StateReady
	w.mu.Unlock()
	go w.supervise(p)
	return w, nil
}

func (w *Worker) signal() {
	close(w.changed)
	w.changed = make(chan struct{})
}

// spawn starts a child, checks its token and runs Init. Whenever the child
// exits, its calls fail with ErrLost, or ErrClosed after Close.
func (w *Worker) spawn() (*process, error) {
	var raw [32]byte
	if _, err := rand.Read(raw[:]); err != nil {
		return nil, err
	}
	token := hex.EncodeToString(raw[:])
	childIn, hostOut, err := os.Pipe()
	if err != nil {
		return nil, err
	}
	hostIn, childOut, err := os.Pipe()
	if err != nil {
		childIn.Close()
		hostOut.Close()
		return nil, err
	}
	cmd := exec.Command(w.cfg.Command[0], w.cfg.Command[1:]...)
	cmd.Env = append(append(os.Environ(), w.cfg.Env...), EnvToken+"="+token)
	cmd.Stdout, cmd.Stderr = w.cfg.Stderr, w.cfg.Stderr
	attach(cmd, childIn, childOut)
	err = cmd.Start()
	// The child holds its own copies; the host keeps only its ends.
	childIn.Close()
	childOut.Close()
	if err != nil {
		hostIn.Close()
		hostOut.Close()
		return nil, fmt.Errorf("start worker: %w", err)
	}
	p := &process{cmd: cmd, conn: NewConn(hostIn, hostOut), started: time.Now(), exited: make(chan struct{})}
	p.client = newClient(p.conn, w.cfg.Status, func(error) { p.kill() })
	go func() {
		err := cmd.Wait()
		p.reason = fmt.Sprintf("worker exited: %v", err)
		if err == nil {
			p.reason = "worker exited with status 0"
		}
		if h := p.hang.Load(); h != nil {
			p.reason, p.hung = *h+", killed", true
		}
		p.conn.Close()
		// Count the loss before failing calls, so a caller that sees the
		// error also sees it in Stats.
		base := ErrLost
		w.mu.Lock()
		if w.closed {
			base = ErrClosed
		}
		w.lose(p)
		w.mu.Unlock()
		p.client.fail(fmt.Errorf("%w: %s", base, p.reason))
		close(p.exited)
	}()
	ctx, cancel := context.WithTimeout(w.ctx, w.cfg.LoadTimeout)
	defer cancel()
	ready := make(chan struct{})
	defer close(ready)
	go func() {
		// Load calls cannot be interrupted inside native code: kill instead.
		select {
		case <-ctx.Done():
			// spawn closes ready before its deferred cancel runs.
			select {
			case <-ready:
			default:
				p.kill()
			}
		case <-ready:
		}
	}()
	abort := func(err error) (*process, error) {
		p.kill()
		<-p.exited
		return nil, fmt.Errorf("%w (%s)", err, p.reason)
	}
	select {
	case f := <-p.client.hello:
		if f == nil || f.Op != OpHello || subtle.ConstantTimeCompare([]byte(f.Token), []byte(token)) != 1 {
			return abort(errors.New("worker handshake failed"))
		}
	case <-ctx.Done():
		return abort(fmt.Errorf("worker handshake: %w", ctx.Err()))
	}
	go w.watch(p)
	if w.cfg.Init != nil {
		if err := w.cfg.Init(ctx, p.client); err != nil {
			if ctx.Err() != nil {
				err = fmt.Errorf("worker start: %w", ctx.Err())
			}
			return abort(err)
		}
	}
	return p, nil
}

// lose requires mu. It counts the exit of the published child p. A child
// that exits before it is published is counted by supervise instead.
func (w *Worker) lose(p *process) {
	if w.closed || w.proc != p {
		return
	}
	if p.hung {
		w.stats.Hangs++
	} else {
		w.stats.Crashes++
	}
	w.stats.LastExit, w.stats.State, w.proc = p.reason, StateRestarting, nil
	w.signal()
}

// watch pings the child and kills it when it stops answering or a watched
// call makes no progress for HangTimeout.
func (w *Worker) watch(p *process) {
	limit := w.cfg.HangTimeout
	every := min(limit/4, 5*time.Second)
	t := time.NewTicker(every)
	defer t.Stop()
	for {
		select {
		case <-p.exited:
			return
		case now := <-t.C:
			reason := ""
			switch {
			case p.client.Silent(now) > limit:
				reason = fmt.Sprintf("worker hung: no answer for %s", limit)
			case p.client.Stalled(now, limit):
				reason = fmt.Sprintf("worker hung: request without progress for %s", limit)
			}
			if reason != "" {
				p.hang.Store(&reason)
				w.mu.Lock()
				w.stats.Kills++
				w.mu.Unlock()
				p.kill()
				return
			}
			p.client.Ping()
		}
	}
}

// supervise waits for the current child to exit and starts a new one with
// exponential backoff. The exit itself already failed the child's calls.
func (w *Worker) supervise(p *process) {
	defer close(w.done)
	failures := 0
	for {
		<-p.exited
		w.mu.Lock()
		closed := w.closed
		w.lose(p) // only if it exited before it was published
		w.mu.Unlock()
		if closed {
			return
		}
		if w.cfg.Status != nil {
			w.cfg.Status(nil)
		}
		if time.Since(p.started) >= stableUptime {
			failures = 0
		}
		for {
			delay := min(w.cfg.MaxBackoff, firstBackoff<<min(failures, 20))
			failures++
			select {
			case <-time.After(delay):
			case <-w.ctx.Done():
				return
			}
			next, err := w.spawn()
			w.mu.Lock()
			if w.closed {
				w.mu.Unlock()
				if next != nil {
					w.terminate(next)
				}
				return
			}
			if err != nil {
				w.stats.RestartFailures++
				w.attempt++
				w.lastErr = fmt.Errorf("%w: restart failed: %v", ErrLost, err)
				w.signal()
				w.mu.Unlock()
				continue
			}
			w.stats.Restarts++
			w.stats.State, w.proc = StateReady, next
			w.signal()
			w.mu.Unlock()
			p = next
			break
		}
	}
}

// Client returns the client of a ready child, waiting while it restarts.
// A failed restart attempt during the wait returns an ErrLost error.
func (w *Worker) Client(ctx context.Context) (*Client, error) {
	w.mu.Lock()
	seen := w.attempt
	for {
		switch {
		case w.closed:
			w.mu.Unlock()
			return nil, ErrClosed
		case w.proc != nil:
			c := w.proc.client
			w.mu.Unlock()
			return c, nil
		case w.attempt != seen:
			err := w.lastErr
			w.mu.Unlock()
			return nil, err
		}
		ch := w.changed
		w.mu.Unlock()
		select {
		case <-ch:
		case <-ctx.Done():
			return nil, ctx.Err()
		}
		w.mu.Lock()
	}
}

// Current returns the client of a ready child without waiting, or nil.
func (w *Worker) Current() *Client {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.proc == nil || w.closed {
		return nil
	}
	return w.proc.client
}

func (w *Worker) Stats() Stats {
	w.mu.Lock()
	defer w.mu.Unlock()
	s := w.stats
	if w.proc != nil {
		s.PID = w.proc.cmd.Process.Pid
	}
	return s
}

// Kill terminates the current child as if it had crashed. Tests, operators
// and a shutdown whose grace expired use it to force recovery. The
// supervisor counts the exit as a crash as well; Kills records the intent.
func (w *Worker) Kill() {
	w.mu.Lock()
	p := w.proc
	if p != nil {
		w.stats.Kills++
	}
	w.mu.Unlock()
	if p != nil {
		p.kill()
	}
}

// terminate closes the channel so the child releases its model and exits,
// and kills it after a grace period.
func (w *Worker) terminate(p *process) {
	p.conn.CloseWrite()
	select {
	case <-p.exited:
	case <-time.After(stopGrace):
		w.mu.Lock()
		w.stats.Kills++
		w.mu.Unlock()
		p.kill()
		<-p.exited
	}
}

// Close stops the child and the supervisor. Calls still running fail with
// ErrClosed; the runtime drains requests before closing.
func (w *Worker) Close() error {
	w.mu.Lock()
	if w.closed {
		w.mu.Unlock()
		return nil
	}
	w.closed = true
	w.stats.State = StateClosed
	p := w.proc
	w.proc = nil
	w.signal()
	w.mu.Unlock()
	w.stop()
	if p != nil {
		w.terminate(p)
	}
	<-w.done
	return nil
}
