//go:build !darwin

package apple

func runMain(fn func() int) int { return fn() }
