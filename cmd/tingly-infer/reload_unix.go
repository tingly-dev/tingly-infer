//go:build unix

package main

import (
	"context"
	"os"
	"os/signal"
	"syscall"

	"github.com/tingly-dev/tingly-infer"
	applog "github.com/tingly-dev/tingly-infer/internal/log"
)

func init() { watchReload, watchService = watchDirectory, watchConfig }

// watchConfig reloads the YAML service configuration on SIGHUP. Large
// warm-ups may exceed the request timeout, so a signal reload has no deadline,
// but shutdown cancels it, which rejects the reload.
func watchConfig(s *serviceReloader) func() {
	changes := make(chan os.Signal, 1)
	signal.Notify(changes, syscall.SIGHUP)
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		for range changes {
			s.logReload(ctx)
		}
	}()
	return func() { signal.Stop(changes); cancel(); close(changes); <-done }
}

func watchDirectory(models *infer.Directory) func() {
	changes := make(chan os.Signal, 1)
	signal.Notify(changes, syscall.SIGHUP)
	done := make(chan struct{})
	go func() {
		defer close(done)
		for range changes {
			if err := models.Reload(); err != nil {
				applog.Warn(context.Background(), "reload_rejected", "error", err)
				continue
			}
			applog.Info(context.Background(), "reloaded", "models", models.IDs())
		}
	}()
	return func() { signal.Stop(changes); close(changes); <-done }
}
