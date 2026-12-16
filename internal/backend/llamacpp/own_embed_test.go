package llamacpp

import (
	"testing"

	llamabind "github.com/tingly-dev/tingly-infer/llama"
)

func TestOwnPoolingType(t *testing.T) {
	for name, want := range map[string]llamabind.PoolingType{
		"mean": llamabind.PoolingTypeMean,
		"cls":  llamabind.PoolingTypeCls,
		"last": llamabind.PoolingTypeLast,
		"":     llamabind.PoolingTypeUnspecified,
		"rank": llamabind.PoolingTypeUnspecified,
	} {
		if got := ownPoolingType(name); got != want {
			t.Fatalf("ownPoolingType(%q) = %v, want %v", name, got, want)
		}
	}
}
