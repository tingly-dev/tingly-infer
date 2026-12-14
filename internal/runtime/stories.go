package runtime

import (
	"context"

	"github.com/tingly-dev/tingly-infer/internal/backend/stories"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
)

const ModelID = stories.ModelID
const window = stories.Window

type Model stories.Model

func Load(weights, tokenizer string) (*Model, error) {
	m, err := stories.Load(weights, tokenizer)
	return (*Model)(m), err
}

func (m *Model) Generate(ctx context.Context, prompt string, limit int) (contracts.Result, error) {
	return (*stories.Model)(m).Generate(ctx, prompt, limit)
}
