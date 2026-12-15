package isolate

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"time"
)

// Client is the host side of one child connection. Calls are multiplexed by
// ID. Each call queues its frames without bound, so a slow callback of one
// request never blocks the reader and the other requests on the same child.
type Client struct {
	conn   *Conn
	status func([]byte)
	broken func(error) // reader failure; the supervisor kills the process
	hello  chan *Frame // receives the first frame, nil if the channel failed first
	last   atomic.Int64

	mu    sync.Mutex
	next  uint64
	calls map[uint64]*call
	err   error
}

type call struct {
	mu    sync.Mutex
	queue []*Frame
	err   error
	wake  chan struct{}
	last  atomic.Int64 // unix nanoseconds of the latest frame
	watch bool
}

func (c *call) push(f *Frame, err error) {
	c.mu.Lock()
	if f != nil {
		c.queue = append(c.queue, f)
	}
	if err != nil && c.err == nil {
		c.err = err
	}
	c.mu.Unlock()
	c.last.Store(time.Now().UnixNano())
	select {
	case c.wake <- struct{}{}:
	default:
	}
}

func (c *call) take() ([]*Frame, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	q := c.queue
	c.queue = nil
	return q, c.err
}

// newClient starts reading conn. status receives the snapshot of every pong.
// broken runs if the channel fails; nil fails pending calls at once.
func newClient(conn *Conn, status func([]byte), broken func(error)) *Client {
	c := &Client{conn: conn, status: status, broken: broken, hello: make(chan *Frame, 1), calls: map[uint64]*call{}}
	c.last.Store(time.Now().UnixNano())
	go c.read()
	return c
}

// Kill terminates the child connection, unblocking any call that is still in
// progress. A forced shutdown uses it while Init is loading the model, before
// the supervisor has published a Worker.
func (c *Client) Kill() {
	if c.broken != nil {
		c.broken(fmt.Errorf("killed by host"))
	}
}

func (c *Client) read() {
	first := true
	for {
		f, err := c.conn.Recv()
		if first {
			first = false
			c.hello <- f
			if err == nil {
				continue
			}
		}
		if err != nil {
			err = fmt.Errorf("%w: channel: %v", ErrLost, err)
			if c.broken != nil {
				c.broken(err)
			} else {
				c.fail(err)
			}
			return
		}
		c.last.Store(time.Now().UnixNano())
		switch f.Op {
		case OpPong:
			if c.status != nil && f.Body != nil {
				c.status(f.Body)
			}
		case OpEvent, OpDone:
			c.mu.Lock()
			cl := c.calls[f.ID]
			c.mu.Unlock()
			if cl != nil {
				cl.push(f, nil)
			}
		}
	}
}

// fail ends every pending and future call with err.
func (c *Client) fail(err error) {
	c.mu.Lock()
	if c.err == nil {
		c.err = err
	}
	calls := c.calls
	c.calls = map[uint64]*call{}
	c.mu.Unlock()
	for _, cl := range calls {
		cl.push(nil, err)
	}
}

// Ping asks for a pong. Errors surface through the reader.
func (c *Client) Ping() { c.conn.Send(&Frame{Op: OpPing}) }

// Silent reports how long ago the child last sent any frame.
func (c *Client) Silent(now time.Time) time.Duration {
	return now.Sub(time.Unix(0, c.last.Load()))
}

// Stalled reports whether a watched call has received no frame for limit.
func (c *Client) Stalled(now time.Time, limit time.Duration) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	for _, cl := range c.calls {
		if cl.watch && now.Sub(time.Unix(0, cl.last.Load())) > limit {
			return true
		}
	}
	return false
}

// Call sends f and returns the child's OpDone frame. Events go to on in
// order. A watched call counts toward the hang watchdog; the child proves
// progress with events. Cancelling ctx forwards a cancel frame and still
// waits for the child to finish, so the caller's admission slot stays held
// until the child has stopped. If on fails, the call is cancelled and Call
// returns that error.
func (c *Client) Call(ctx context.Context, f *Frame, watch bool, on func(*Event) error) (*Frame, error) {
	cl := &call{wake: make(chan struct{}, 1), watch: watch}
	cl.last.Store(time.Now().UnixNano())
	c.mu.Lock()
	if c.err != nil {
		err := c.err
		c.mu.Unlock()
		return nil, err
	}
	c.next++
	id := c.next
	c.calls[id] = cl
	c.mu.Unlock()
	defer func() {
		c.mu.Lock()
		delete(c.calls, id)
		c.mu.Unlock()
	}()
	f.ID, f.Op = id, OpCall
	if err := c.conn.Send(f); err != nil {
		err = fmt.Errorf("%w: send: %v", ErrLost, err)
		if c.broken != nil {
			c.broken(err)
		} else {
			c.fail(err)
		}
	}
	var failed error
	canceled := false
	cancel := func() {
		if !canceled {
			canceled = true
			c.conn.Send(&Frame{ID: id, Op: OpCancel})
		}
	}
	done := ctx.Done()
	for {
		select {
		case <-cl.wake:
		case <-done:
			done = nil
			cancel()
			continue
		}
		frames, lost := cl.take()
		for _, fr := range frames {
			switch fr.Op {
			case OpEvent:
				if fr.Event == nil || fr.Event.Kind == EventProgress || failed != nil || on == nil {
					continue
				}
				if err := on(fr.Event); err != nil {
					failed = err
					cancel()
				}
			case OpDone:
				if failed != nil {
					return fr, failed
				}
				return fr, nil
			}
		}
		if lost != nil {
			if failed != nil {
				return nil, failed
			}
			return nil, lost
		}
	}
}
