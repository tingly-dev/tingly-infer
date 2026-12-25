//go:build !darwin

package mlxpack

import "fmt"

// loadPair is only reachable on macOS; other hosts verify files and digests.
func loadPair(string) (string, error) {
	return "", fmt.Errorf("loading the MLX runtime is macOS-only")
}
