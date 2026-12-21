package runtime

import (
	"path/filepath"
	"strings"
)

// localPaths returns the filesystem locations one service was configured
// with. They are used only to keep /healthz free of the operator's layout.
func (s *service) localPaths() []string {
	var paths []string
	add := func(p string) {
		if p == "" {
			return
		}
		paths = append(paths, p)
		// A sibling read (for example a discovered chat_template.jinja next
		// to the weights) names the same directory. Only the spelled-out
		// directory with its separator is added, so a relative configuration
		// cannot make a short string like "." rewrite unrelated text, and a
		// neighbouring name that merely shares a prefix stays untouched.
		if dir := filepath.Dir(p); filepath.IsAbs(dir) {
			paths = append(paths, dir+string(filepath.Separator))
		}
	}
	add(s.config.Path)
	add(s.config.Options.MMProj)
	add(s.config.Options.Library)
	add(s.config.Options.OffloadDir)
	add(s.config.Options.Template.File)
	if iso := s.config.Options.Isolation; iso != nil && len(iso.Command) > 0 {
		add(iso.Command[0])
	}
	for _, a := range s.config.Options.Adapters {
		add(a.Path)
	}
	if m := s.config.Image; m != nil {
		for _, p := range []string{m.Diffusion, m.TextEncoder, m.Vision, m.VAE, m.Library} {
			add(p)
		}
	}
	if m := s.config.Speech; m != nil {
		add(m.Path)
		add(m.Library)
	}
	if s.speech != nil {
		add(s.speech.Path)
		add(s.speech.Library)
	}
	if s.image != nil {
		for _, f := range s.image.Files {
			add(f.Path)
		}
	}
	return paths
}

// redactPaths removes configured local paths from a status message. /healthz
// is an operator diagnostic, but with no API key configured it is reachable
// by every local process, so it must not disclose where weights live.
func redactPaths(msg string, paths []string) string {
	for _, p := range paths {
		msg = strings.ReplaceAll(msg, p, "<path>")
	}
	return msg
}
