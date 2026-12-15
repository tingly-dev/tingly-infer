// Package hubtest serves a minimal Hugging Face Hub API for tests. It lets a
// test point HF_ENDPOINT at a local server and exercise the real download path
// without touching the network.
package hubtest

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"strings"
	"sync/atomic"
)

// Hub is an in-memory repository. Every request it serves is counted, so a
// test can prove that an offline cache hit made no network calls.
type Hub struct {
	Repo  string
	SHA   string
	Files map[string][]byte
	Hits  atomic.Int64
}

// New returns a hub for repo (org/name) holding files keyed by their path
// inside the repository. The snapshot SHA is fixed and does not need to be a
// real commit.
func New(repo string, files map[string]string) *Hub {
	m := make(map[string][]byte, len(files))
	for name, body := range files {
		m[name] = []byte(body)
	}
	return &Hub{Repo: repo, SHA: "0123456789abcdef0123456789abcdef01234567", Files: m}
}

func (h *Hub) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	h.Hits.Add(1)
	repoPrefix := "/" + h.Repo + "/"
	switch {
	case strings.HasPrefix(r.URL.Path, "/api/models/"+h.Repo+"/revision/"):
		json.NewEncoder(w).Encode(map[string]string{"sha": h.SHA})
	case strings.HasPrefix(r.URL.Path, "/api/models/"+h.Repo+"/tree/"):
		out := make([]map[string]any, 0, len(h.Files))
		for name, body := range h.Files {
			sum := sha256.Sum256(body)
			out = append(out, map[string]any{
				"type": "file", "path": name, "size": len(body),
				"lfs": map[string]any{"oid": hex.EncodeToString(sum[:]), "size": len(body)},
			})
		}
		json.NewEncoder(w).Encode(out)
	case strings.HasPrefix(r.URL.Path, repoPrefix+"resolve/"+h.SHA+"/"):
		name := strings.TrimPrefix(r.URL.Path, repoPrefix+"resolve/"+h.SHA+"/")
		body, ok := h.Files[name]
		if !ok {
			http.NotFound(w, r)
			return
		}
		w.Write(body)
	default:
		http.NotFound(w, r)
	}
}
