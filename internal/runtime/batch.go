package runtime

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"sync"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	applog "github.com/tingly-dev/tingly-infer/internal/log"
	"github.com/tingly-dev/tingly-infer/internal/observe"
)

// defaultBatchTokens sizes one chunk when the model has batching disabled and
// therefore no CPUOptions.BatchTokens of its own.
const defaultBatchTokens = DefaultBatchTokens

// BatchChat runs independent requests through the same admission, policy and
// dynamic-batch path as Chat. Results always come back in input order; a
// failing item carries its error in BatchResult.Err and never fails the rest.
// Items run in the background class, so an interactive Chat keeps a slot.
//
// At most one BatchOptions value is accepted. The overall deadline comes from
// the context or BatchOptions.Deadline; per-item timeouts come from
// BatchRequest.Timeout or BatchOptions.ItemTimeout. Callbacks run before
// BatchChat returns, so they must not close the runtime or manager.
func (r *Runtime) BatchChat(ctx context.Context, reqs []contracts.BatchRequest, options ...contracts.BatchOptions) ([]contracts.BatchResult, error) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	if r.closed {
		return nil, ErrClosed
	}
	return runBatch(ctx, r.ep, reqs, options...)
}

// BatchChat is the manager equivalent. The batch leases one replica for its
// whole run, so a model is loaded at most once and its KV stays local.
func (m *Manager) BatchChat(ctx context.Context, id string, reqs []contracts.BatchRequest, options ...contracts.BatchOptions) ([]contracts.BatchResult, error) {
	for attempt := 0; ; attempt++ {
		m.mu.Lock()
		svc, closed := m.models[id], m.closed
		m.mu.Unlock()
		if closed {
			return nil, ErrClosed
		}
		if svc == nil {
			return nil, fmt.Errorf("unknown model %q", id)
		}
		if svc.image != nil {
			return nil, fmt.Errorf("%w: model %q generates images", ErrUnsupported, id)
		}
		if svc.speech != nil {
			return nil, fmt.Errorf("%w: model %q transcribes audio", ErrUnsupported, id)
		}
		if svc.info.EmbeddingOnly {
			return nil, fmt.Errorf("%w: model %q serves embeddings only", ErrUnsupported, id)
		}
		// Reject an all-invalid batch before a cold start can evict a healthy
		// model, exactly as Manager.serve probes before acquireRoute. Items
		// that pass still fail independently in ep.run.
		opts := svc.config.Options
		probe := endpoint{policy: opts.Policy, caps: Capabilities{Streaming: true, Tools: svc.info.Tools, Thinking: svc.info.Thinking, Vision: svc.info.Vision, Audio: svc.info.Audio}}
		var firstErr error
		valid := 0
		for _, req := range reqs {
			if err := probe.check(req.Messages, req.Options, false, false); err != nil {
				if firstErr == nil {
					firstErr = err
				}
				continue
			}
			valid++
		}
		if len(reqs) > 0 && valid == 0 {
			return nil, firstErr
		}
		// The batch leases one replica for all items, so record that decision
		// once and seed every item's trace with it.
		ctx, batchTrace := observe.Begin(ctx, "")
		e, ep, err := m.acquireRoute(ctx, svc, -1, cache.PrefixKey{}, cache.Identity{}, "")
		if errors.Is(err, errRetired) && attempt < 3 {
			continue
		}
		if err != nil {
			if !errors.Is(err, ErrBusy) && !errors.Is(err, ErrClosed) && ctx.Err() == nil {
				err = fmt.Errorf("%w: %w", contracts.ErrBackend, err)
			}
			return nil, err
		}
		defer m.release(e)
		replica, route := batchTrace.RouteInfo()
		ctx = observe.WithRouteSeed(ctx, replica, route, batchTrace.LoadWaitTime())
		return runBatch(ctx, ep, reqs, options...)
	}
}

// runBatch keeps scheduling policy free of transport concerns.
func runBatch(ctx context.Context, ep *endpoint, reqs []contracts.BatchRequest, options ...contracts.BatchOptions) ([]contracts.BatchResult, error) {
	if len(options) > 1 {
		return nil, errors.New("at most one BatchOptions value")
	}
	var opts contracts.BatchOptions
	if len(options) == 1 {
		opts = options[0]
	}
	if opts.Deadline < 0 || opts.ItemTimeout < 0 || opts.Concurrency < 0 {
		return nil, errors.New("batch options must be nonnegative")
	}
	results := make([]contracts.BatchResult, len(reqs))
	for i, req := range reqs {
		results[i] = contracts.BatchResult{ID: req.ID, Index: i}
		switch {
		case req.Timeout < 0:
			return nil, errors.New("batch item timeout must be nonnegative")
		}
	}
	if len(reqs) == 0 {
		return results, nil
	}
	if opts.Deadline > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, opts.Deadline)
		defer cancel()
	}

	// Every item is admitted in the background class. The requested priority
	// keeps ordering meaning inside the batch without competing with Chat.
	run := make([]contracts.BatchRequest, len(reqs))
	copy(run, reqs)
	for i := range run {
		if run[i].Options.Priority > contracts.PriorityBackground {
			run[i].Options.Priority = contracts.PriorityBackground
		}
	}
	order := make([]int, len(reqs))
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(i, j int) bool {
		return reqs[order[i]].Options.Priority > reqs[order[j]].Options.Priority
	})

	limit := opts.Concurrency
	parallel := 1
	if ep.admission != nil {
		// Background work may never hold every slot. Sizing chunks by the
		// background capacity keeps a waiter from queuing behind its own chunk.
		parallel = ep.admission.Parallel()
		if parallel > 1 {
			parallel = ep.admission.Background()
		}
	}
	if limit <= 0 || limit > parallel {
		limit = parallel
	}
	chunks := batchChunks(order, reqs, ep.batchTokens, limit)

	state := batchState{results: results, done: make([]bool, len(reqs))}
	runCtx, abort := context.WithCancel(ctx)
	defer abort()
	var (
		cbMu      sync.Mutex
		streamErr error
	)

	for _, chunk := range chunks {
		var wg sync.WaitGroup
		for _, idx := range chunk {
			wg.Add(1)
			go func() {
				defer wg.Done()
				req := run[idx]
				id := observe.CleanRequestID(req.ID)
				if id == "" {
					id = observe.NewRequestID()
				}
				itemCtx := applog.Detach(observe.Detach(observe.WithRequestID(runCtx, id)))
				timeout := req.Timeout
				if timeout == 0 {
					timeout = opts.ItemTimeout
				}
				if timeout > 0 {
					var cancel context.CancelFunc
					itemCtx, cancel = context.WithTimeout(itemCtx, timeout)
					defer cancel()
				}
				res, err := ep.run(itemCtx, req.Messages, req.Options, nil, contracts.SessionRequest{})
				// Record and deliver under one lock: finish decides which
				// input positions are ready, and handing that set to another
				// goroutine before its callbacks would let a later item's
				// result overtake an earlier one.
				cbMu.Lock()
				defer cbMu.Unlock()
				ready, completed := state.finish(idx, res, err)
				if streamErr != nil {
					return
				}
				if opts.OnProgress != nil {
					opts.OnProgress(completed, len(reqs))
				}
				if opts.OnResult != nil {
					for _, result := range ready {
						if err := opts.OnResult(result); err != nil {
							streamErr = err
							abort()
							return
						}
					}
				}
			}()
		}
		wg.Wait()
		if runCtx.Err() != nil || streamErr != nil {
			break
		}
	}

	if streamErr != nil {
		fillPending(&state, streamErr)
		return results, streamErr
	}
	if err := ctx.Err(); err != nil && state.completed < len(reqs) {
		fillPending(&state, err)
		return results, err
	}
	return results, nil
}

// batchState serializes result writes and tracks input-order streaming.
type batchState struct {
	mu        sync.Mutex
	results   []contracts.BatchResult
	done      []bool
	next      int
	completed int
}

// finish records one item and returns results that became streamable, in
// input order. The caller owns callback serialization.
func (s *batchState) finish(idx int, res contracts.Result, err error) ([]contracts.BatchResult, int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.results[idx].Result, s.results[idx].Err = res, err
	s.done[idx] = true
	s.completed++
	var ready []contracts.BatchResult
	for s.next < len(s.results) && s.done[s.next] {
		ready = append(ready, s.results[s.next])
		s.next++
	}
	return ready, s.completed
}

// fillPending marks items that never ran. Existing item errors are kept.
func fillPending(s *batchState, err error) {
	if err == nil {
		return
	}
	for i := range s.done {
		if !s.done[i] && s.results[i].Err == nil {
			s.results[i].Err = err
		}
	}
}

// batchChunks groups priority-ordered items into runs that fit both the
// approximate prompt-token budget and the parallel slot count. One oversized
// item still gets a chunk of its own because requests cannot be split.
func batchChunks(order []int, reqs []contracts.BatchRequest, budget, limit int) [][]int {
	if budget <= 0 {
		budget = defaultBatchTokens
	}
	if limit < 1 {
		limit = 1
	}
	var chunks [][]int
	var chunk []int
	tokens := 0
	for _, idx := range order {
		est := estimateTokens(reqs[idx].Messages)
		if len(chunk) > 0 && (len(chunk) >= limit || tokens+est > budget) {
			chunks = append(chunks, chunk)
			chunk, tokens = nil, 0
		}
		chunk = append(chunk, idx)
		tokens += est
	}
	if len(chunk) > 0 {
		chunks = append(chunks, chunk)
	}
	return chunks
}

// estimateTokens is a deliberately cheap approximation, not a tokenizer. It
// only needs to keep one chunk's prefill work near CPUOptions.BatchTokens.
func estimateTokens(msgs []contracts.Message) int {
	bytes := 0
	for _, msg := range msgs {
		bytes += len(msg.Content) + len(msg.ToolCallID) + 8
		for _, call := range msg.ToolCalls {
			bytes += len(call.Function.Name) + len(call.Function.Arguments) + 8
		}
		for _, block := range msg.Blocks {
			bytes += estimateBlock(block)
		}
	}
	return max(1, (bytes+3)/4)
}

func estimateBlock(b contracts.Block) int {
	n := len(b.Text) + len(b.Thinking) + len(b.Signature) + len(b.Data) +
		len(b.ID) + len(b.Name) + len(b.Input) + len(b.ToolUseID) + 8
	if b.Source != nil {
		n += len(b.Source.Data) + len(b.Source.URL)
	}
	for _, child := range b.Content {
		n += estimateBlock(child)
	}
	return n
}
