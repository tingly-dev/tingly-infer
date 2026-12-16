package runtime

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	applog "github.com/tingly-dev/tingly-infer/internal/log"
	"github.com/tingly-dev/tingly-infer/internal/model"
)

// Directory serves a local set of models. Its directory is controlled
// by the operator, never by a request. Publish files by atomic rename.
type Directory struct {
	pinned  bool
	path    string
	opts    CPUOptions
	change  sync.Mutex // serialize loads and shutdown, without blocking inference
	mu      sync.Mutex
	current *snapshot
}

type snapshot struct {
	routes  map[string]*endpoint
	handler http.Handler
	active  sync.WaitGroup
}

func OpenDirectory(path string) (*Directory, error) {
	return OpenDirectoryWithOptions(path, CPUOptions{})
}

func OpenDirectoryWithOptions(path string, opts CPUOptions) (*Directory, error) {
	return openDirectory(path, opts, false)
}
func OpenPinnedDirectory(path string, opts CPUOptions) (*Directory, error) {
	return openDirectory(path, opts, true)
}
func openDirectory(path string, opts CPUOptions, pinned bool) (*Directory, error) {
	if len(opts.Adapters) > 0 {
		return nil, errors.New("adapters require per-model configuration, not a model directory")
	}
	d := &Directory{path: path, opts: opts, pinned: pinned}
	routes, err := scanModels(path, nil, opts, pinned)
	if err != nil {
		return nil, err
	}
	d.current = &snapshot{routes: routes, handler: modelHandler(routes)}
	return d, nil
}

func scanModels(path string, old map[string]*endpoint, opts CPUOptions, pinned bool) (map[string]*endpoint, error) {
	entries, err := os.ReadDir(path)
	if err != nil {
		return nil, err
	}
	// Hash the projector once per scan. Every model that uses it gets the same
	// component and identity, and strict admission checks the weights entry.
	var projector *model.ProjectorInfo
	if opts.MMProj != "" {
		info, err := model.ResolveProjectorCached(opts.MMProj, opts.digestCache)
		if err != nil {
			return nil, projectorError(fmt.Errorf("projector %s: %w", opts.MMProj, err))
		}
		projector = &info
	}
	reusable := maps.Clone(old)
	paths := map[string]string{}
	specs := map[string]model.Spec{}
	live := make(map[string]*model.Spec, len(old))
	for _, ep := range old {
		live[ep.spec.SHA256] = &ep.spec
	}
	for _, entry := range entries {
		if !strings.EqualFold(filepath.Ext(entry.Name()), ".gguf") {
			continue
		}
		if !entry.Type().IsRegular() {
			return nil, fmt.Errorf("expected regular GGUF file: %s", entry.Name())
		}
		file := filepath.Join(path, entry.Name())
		// The projector is a component, not a checkpoint of its own.
		if projector != nil && samePath(file, opts.MMProj) {
			continue
		}
		spec, err := model.ResolveConfigured(file, pinned, live, opts.resolveOptions())
		if err != nil {
			return nil, err
		}
		if projector != nil {
			if spec, err = model.DeclareProjector(spec, *projector, opts.MMProj, pinned); err != nil {
				return nil, projectorError(err)
			}
		} else if spec.Projector.SHA256 != "" {
			spec = model.WithoutProjector(spec)
		}
		id := spec.ID
		if ep := old[id]; ep != nil && ep.spec.SHA256 != spec.SHA256 {
			return nil, fmt.Errorf("model ID collision for %s", id)
		}
		if _, duplicate := paths[id]; duplicate {
			return nil, fmt.Errorf("duplicate checkpoint for %s", id)
		}
		if ep := old[id]; ep != nil {
			// The same weights under a different projector would keep the ID
			// while silently changing behavior and KV identity.
			if ep.spec.Identity != spec.Identity {
				return nil, fmt.Errorf("%s: projector changed for %s while its weights are unchanged", file, id)
			}
			if ep.spec.TemplateSHA != spec.TemplateSHA {
				delete(reusable, id)
			}
		}
		paths[id] = file
		specs[id] = spec
	}
	return prepareRoutes(paths, reusable, func(path, id string) (*endpoint, error) {
		return loadEndpoint(path, specs[id], opts)
	})
}

// samePath reports whether two configured paths name the same file. It
// follows symlinks and hardlinks, so an equivalent spelling still skips the
// configured projector inside the scanned directory.
func samePath(a, b string) bool {
	aa, err := os.Stat(a)
	if err != nil {
		return false
	}
	bb, err := os.Stat(b)
	return err == nil && os.SameFile(aa, bb)
}

func prepareRoutes(paths map[string]string, old map[string]*endpoint, load func(string, string) (*endpoint, error)) (map[string]*endpoint, error) {
	if len(paths) == 0 {
		return nil, errors.New("model directory contains no GGUF files")
	}
	next := make(map[string]*endpoint, len(paths))
	for _, id := range slices.Sorted(maps.Keys(paths)) {
		// scanModels checked the full digest. Keep both the
		// model and its admission slot so a reload cannot bypass the busy limit.
		if old[id] != nil {
			next[id] = old[id]
			continue
		}
		ep, err := load(paths[id], id)
		if err != nil {
			return nil, errors.Join(fmt.Errorf("load %s: %w", id, err), closeRemoved(next, old))
		}
		next[id] = ep
	}
	return next, nil
}

func closeRemoved(routes, keep map[string]*endpoint) error {
	var err error
	for id, ep := range routes {
		if keep[id] != ep {
			err = errors.Join(err, ep.close())
		}
	}
	return err
}

func (d *Directory) IDs() []string {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.current == nil {
		return nil
	}
	return slices.Sorted(maps.Keys(d.current.routes))
}

func (d *Directory) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	d.mu.Lock()
	current := d.current
	if current != nil {
		current.active.Add(1)
	}
	d.mu.Unlock()
	if current == nil {
		http.Error(w, "inference stopped", http.StatusServiceUnavailable)
		return
	}
	defer current.active.Done()
	current.handler.ServeHTTP(w, r)
}

// Reload keeps the old snapshot on any validation or loading failure.
// New requests can use the next snapshot while earlier streams drain.
func (d *Directory) Reload() error {
	d.change.Lock()
	defer d.change.Unlock()
	old := d.current
	if old == nil {
		return os.ErrClosed
	}
	routes, err := scanModels(d.path, old.routes, d.opts, d.pinned)
	if err != nil {
		return err
	}
	if err := d.replace(&snapshot{routes: routes, handler: modelHandler(routes)}); err != nil {
		applog.Warn(context.Background(), "reload_retire_failed", "error", err)
	}
	return nil
}

// replace is called with change held. Once the swap completes, no request
// can add another reference to the old snapshot.
func (d *Directory) replace(next *snapshot) error {
	d.mu.Lock()
	old := d.current
	d.current = next
	d.mu.Unlock()
	if old == nil {
		return nil
	}
	old.active.Wait()
	var keep map[string]*endpoint
	if next != nil {
		keep = next.routes
	}
	return closeRemoved(old.routes, keep)
}

func (d *Directory) Close() error {
	d.change.Lock()
	defer d.change.Unlock()
	return d.replace(nil)
}

// TerminateWorkers kills the isolated backend processes of the current
// snapshot and of any reload that is still loading. It is used when a
// shutdown grace expires; it returns how many were killed. In-process models
// are left to process exit.
func (d *Directory) TerminateWorkers() int {
	if d.opts.Isolation != nil {
		if n := d.opts.Isolation.terminateWorkers(); n > 0 {
			return n
		}
	}
	d.mu.Lock()
	var kills []func()
	if d.current != nil {
		for _, e := range d.current.routes {
			if e.remote != nil {
				kills = append(kills, e.remote.worker.Kill)
			}
		}
	}
	d.mu.Unlock()
	for _, kill := range kills {
		kill()
	}
	return len(kills)
}

// Status returns a copy of the current model set and per-model counters.
func (d *Directory) Status() map[string]Status {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.current == nil {
		return nil
	}
	return snapshotStatus(d.current.routes)
}

func snapshotStatus(routes map[string]*endpoint) map[string]Status {
	status := make(map[string]Status, len(routes))
	for id, e := range routes {
		status[id] = e.status()
	}
	return status
}
