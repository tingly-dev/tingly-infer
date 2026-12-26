package llamacpp

import (
	"slices"
	"testing"
)

// TestUnique keeps one entry per stable ID, preferring the vendor backend to
// Vulkan, and keeps devices without an ID.
func TestUnique(t *testing.T) {
	in := []Device{
		{ID: "local/ggml/0000:01:00.0", Name: "Vulkan0", Backend: "Vulkan"},
		{ID: "local/ggml/0000:02:00.0", Name: "Vulkan1", Backend: "Vulkan"},
		{ID: "local/ggml/0000:01:00.0", Name: "CUDA0", Backend: "CUDA"},
		{Name: "fake"},
		{ID: "local/ggml/0000:02:00.0", Name: "Vulkan9", Backend: "Vulkan"},
	}
	var names []string
	for _, d := range Unique(in) {
		names = append(names, d.Name)
	}
	if want := []string{"CUDA0", "Vulkan1", "fake"}; !slices.Equal(names, want) {
		t.Fatalf("Unique = %v, want %v", names, want)
	}
}
