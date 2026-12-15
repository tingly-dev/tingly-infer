package contracts

import "time"

// BatchRequest is one independent item in a batch. ID is copied verbatim to the
// matching result and never used for routing. Options.Priority only orders items
// inside this batch: higher values are scheduled first and ties keep input
// order. A batch forces every item into the background admission class, so the
// requested value never competes with interactive traffic.
// Timeout overrides BatchOptions.ItemTimeout when it is positive.
type BatchRequest struct {
	ID       string
	Messages []Message
	Options  ChatOptions
	Timeout  time.Duration
}

// BatchResult is the outcome for one input position. Err is item-local: one
// failed item never fails the rest of the batch. A nil Err means Result is
// valid. Results always come back in input order, regardless of completion.
type BatchResult struct {
	ID     string
	Index  int
	Result Result
	Err    error
}

// BatchOptions configures one batch run. The zero value processes the batch in
// the background class with the model's parallel slots and no per-item timeout.
type BatchOptions struct {
	// Deadline bounds the whole batch. Zero relies on the caller's context.
	Deadline time.Duration
	// ItemTimeout is the default per-item limit. Zero disables it.
	ItemTimeout time.Duration
	// Concurrency caps simultaneously running items. Zero uses the
	// background capacity: parallel-1 when parallel > 1, otherwise 1. Items
	// are still grouped into token-budget chunks.
	Concurrency int
	// OnProgress runs with completed and total after each item finishes. Calls
	// are serialized but their order across items is unspecified.
	OnProgress func(completed, total int)
	// OnResult receives finished items in input order, so it can emit an
	// ordered stream. Returning an error cancels outstanding items and stops
	// the batch. Calls are serialized with OnProgress.
	OnResult func(BatchResult) error
}

// Priority classes for admission. The zero value is normal. Batch items are
// forced to at most PriorityBackground so interactive requests keep a slot.
const (
	PriorityBackground = -1
	PriorityNormal     = 0
)
