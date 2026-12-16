package main

import (
	"encoding/json"
	"errors"
	"io"
	"log"
	"net/http"
	"strings"

	"github.com/tingly-dev/tingly-infer"
)

// adminBodyLimit bounds an operator request. The bodies only carry model
// IDs, scopes, identities and one session handle.
const adminBodyLimit = 64 << 10

// cacheAdminBackend is the operator cache surface shared by Runtime,
// Directory and Manager. It is an interface so the HTTP handlers can be
// tested with a fake without loading a model.
type cacheAdminBackend interface {
	FlushCache(infer.CacheFlushOptions) ([]infer.CacheFlushReport, error)
	ForgetCache(model string, id infer.Identity) ([]infer.CacheForgetReport, error)
	ForgetCacheSession(model, owner, key string, id infer.Identity) (infer.CacheForgetReport, error)
	CacheSessions(model string) ([]infer.CacheSession, error)
}

// identityBody mirrors infer.Identity for a JSON request body.
type identityBody struct {
	Tenant  string `json:"tenant"`
	User    string `json:"user"`
	Session string `json:"session"`
}

func (b *identityBody) identity() (infer.Identity, error) {
	if b == nil {
		return infer.Identity{}, nil
	}
	id := infer.Identity{Tenant: b.Tenant, User: b.User, Session: b.Session}
	if err := id.Validate(); err != nil {
		return infer.Identity{}, err
	}
	return id, nil
}

// flushBody is POST /admin/cache/flush. Prefixes and Offloaded default to
// true; sending both as false is rejected.
type flushBody struct {
	Model     string        `json:"model"`
	Scope     string        `json:"scope"`
	Identity  *identityBody `json:"identity"`
	Prefixes  *bool         `json:"prefixes"`
	Offloaded *bool         `json:"offloaded"`
}

// forgetBody is POST /admin/cache/forget. Exactly one of Identity and
// Session selects the operation. Session.Owner names a native owner; when it
// is omitted the handle belongs to the HTTP credential namespace of the
// caller, exactly like the handles the inference endpoints publish.
type forgetBody struct {
	Model    string        `json:"model"`
	Identity *identityBody `json:"identity"`
	Session  *sessionBody  `json:"session"`
}

type sessionBody struct {
	Owner string `json:"owner"`
	Key   string `json:"key"`
}

type cacheAdminHandler struct {
	backend cacheAdminBackend
}

// withCacheAdmin mounts the operator cache endpoints in front of the model
// handler. Callers wrap it in RequireBearer/TrustIdentity, so the endpoints
// exist only for the TINGLY_INFER_API_KEY holder, like /admin/reload.
func withCacheAdmin(next http.Handler, backend cacheAdminBackend) http.Handler {
	h := &cacheAdminHandler{backend: backend}
	mux := http.NewServeMux()
	// Path-only patterns let the handler answer 405 with Allow for a wrong
	// method instead of falling through to the model handler.
	mux.Handle("/admin/cache/flush", h)
	mux.Handle("/admin/cache/forget", h)
	mux.Handle("/admin/sessions", h)
	mux.Handle("/", next)
	return mux
}

func (h *cacheAdminHandler) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	allow := "POST"
	if r.URL.Path == "/admin/sessions" {
		allow = "GET"
	}
	if r.Method != allow {
		w.Header().Set("Allow", allow)
		adminError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	switch r.URL.Path {
	case "/admin/cache/flush":
		h.flush(w, r)
	case "/admin/cache/forget":
		h.forget(w, r)
	case "/admin/sessions":
		h.sessions(w, r)
	default:
		http.NotFound(w, r)
	}
}

func decodeAdmin(w http.ResponseWriter, r *http.Request, v any) error {
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, adminBodyLimit))
	dec.DisallowUnknownFields()
	if err := dec.Decode(v); err != nil {
		return err
	}
	if err := dec.Decode(new(any)); !errors.Is(err, io.EOF) {
		return errors.New("unexpected data after the JSON body")
	}
	return nil
}

func adminError(w http.ResponseWriter, status int, message string) {
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(map[string]any{
		"error": map[string]string{"type": "invalid_request_error", "message": message},
	})
}

// writeAdminErr maps cache errors to operator status codes. An unknown
// identity forget is a 200 (idempotent); an unknown session handle is a 404
// because a handle is a capability that either exists or does not.
func writeAdminErr(w http.ResponseWriter, err error) {
	status := http.StatusInternalServerError
	switch {
	case errors.Is(err, infer.ErrUnknownModel), errors.Is(err, infer.ErrStale):
		status = http.StatusNotFound
	case errors.Is(err, infer.ErrIdentity):
		status = http.StatusBadRequest
	case errors.Is(err, infer.ErrBusy):
		status = http.StatusConflict
	case errors.Is(err, infer.ErrClosed):
		status = http.StatusServiceUnavailable
	}
	adminError(w, status, err.Error())
}

func (h *cacheAdminHandler) flush(w http.ResponseWriter, r *http.Request) {
	var body flushBody
	if err := decodeAdmin(w, r, &body); err != nil && !errors.Is(err, io.EOF) {
		adminError(w, http.StatusBadRequest, "invalid JSON: "+err.Error())
		return
	}
	id, err := body.Identity.identity()
	if err != nil {
		adminError(w, http.StatusBadRequest, "identity: "+err.Error())
		return
	}
	prefixes := body.Prefixes == nil || *body.Prefixes
	offloaded := body.Offloaded == nil || *body.Offloaded
	if !prefixes && !offloaded {
		adminError(w, http.StatusBadRequest, "prefixes and offloaded are both false")
		return
	}
	reports, err := h.backend.FlushCache(infer.CacheFlushOptions{
		Model: body.Model, Scope: body.Scope, Identity: id, Prefixes: prefixes, Offloaded: offloaded,
	})
	actor := infer.Actor(r.Context())
	if err != nil {
		log.Printf("tingly-infer admin action=cache-flush actor=%s model=%q scope=%t identity=%t err=%q", actor, body.Model, body.Scope != "", !id.IsZero(), err)
		writeAdminErr(w, err)
		return
	}
	entries, inflight, off := 0, 0, 0
	unsupported := 0
	for _, rep := range reports {
		entries += rep.Entries
		inflight += rep.Inflight
		off += rep.Offloaded
		if rep.Unsupported {
			unsupported++
		}
	}
	log.Printf("tingly-infer admin action=cache-flush actor=%s model=%q scope=%t identity=%t prefixes=%t offloaded=%t entries=%d inflight=%d offloaded_entries=%d unsupported=%d", actor, body.Model, body.Scope != "", !id.IsZero(), prefixes, offloaded, entries, inflight, off, unsupported)
	if reports == nil {
		reports = []infer.CacheFlushReport{}
	}
	json.NewEncoder(w).Encode(map[string]any{
		"reports": reports, "entries": entries, "inflight": inflight, "offloaded": off, "unsupported": unsupported,
	})
}

func (h *cacheAdminHandler) forget(w http.ResponseWriter, r *http.Request) {
	var body forgetBody
	if err := decodeAdmin(w, r, &body); err != nil {
		adminError(w, http.StatusBadRequest, "invalid JSON: "+err.Error())
		return
	}
	id, err := body.Identity.identity()
	if err != nil {
		adminError(w, http.StatusBadRequest, "identity: "+err.Error())
		return
	}
	actor := infer.Actor(r.Context())
	switch {
	case body.Identity != nil && body.Session == nil:
		if id.IsZero() {
			adminError(w, http.StatusBadRequest, "identity is empty")
			return
		}
		reports, err := h.backend.ForgetCache(body.Model, id)
		if err != nil {
			log.Printf("tingly-infer admin action=cache-forget-identity actor=%s model=%q identity=true err=%q", actor, body.Model, err)
			writeAdminErr(w, err)
			return
		}
		sessions, prefixes, inflight, off := 0, 0, 0, 0
		for _, rep := range reports {
			sessions += rep.Sessions
			prefixes += rep.PrefixEntries
			inflight += rep.Inflight
			off += rep.Offloaded
		}
		log.Printf("tingly-infer admin action=cache-forget-identity actor=%s model=%q sessions=%d prefix_entries=%d inflight=%d offloaded=%d", actor, body.Model, sessions, prefixes, inflight, off)
		if reports == nil {
			reports = []infer.CacheForgetReport{}
		}
		json.NewEncoder(w).Encode(map[string]any{
			"reports": reports, "sessions": sessions, "prefix_entries": prefixes, "inflight": inflight, "offloaded": off,
		})
	case body.Session != nil:
		if strings.TrimSpace(body.Session.Key) == "" {
			adminError(w, http.StatusBadRequest, "session.key is required")
			return
		}
		owner, kind := "http:"+r.Header.Get("Authorization"), "http"
		if body.Session.Owner != "" {
			owner, kind = "native:"+body.Session.Owner, "native"
		}
		rep, err := h.backend.ForgetCacheSession(body.Model, owner, body.Session.Key, id)
		if err != nil {
			log.Printf("tingly-infer admin action=cache-forget-session actor=%s model=%q owner=%s identity=%t err=%q", actor, body.Model, kind, !id.IsZero(), err)
			writeAdminErr(w, err)
			return
		}
		log.Printf("tingly-infer admin action=cache-forget-session actor=%s model=%q owner=%s identity=%t sessions=%d offloaded=%d", actor, body.Model, kind, !id.IsZero(), rep.Sessions, rep.Offloaded)
		json.NewEncoder(w).Encode(map[string]any{
			"reports": []infer.CacheForgetReport{rep}, "sessions": rep.Sessions, "prefix_entries": rep.PrefixEntries, "inflight": rep.Inflight, "offloaded": rep.Offloaded,
		})
	default:
		adminError(w, http.StatusBadRequest, "send identity or session")
	}
}

func (h *cacheAdminHandler) sessions(w http.ResponseWriter, r *http.Request) {
	model := r.URL.Query().Get("model")
	list, err := h.backend.CacheSessions(model)
	actor := infer.Actor(r.Context())
	if err != nil {
		log.Printf("tingly-infer admin action=cache-sessions actor=%s model=%q err=%q", actor, model, err)
		writeAdminErr(w, err)
		return
	}
	log.Printf("tingly-infer admin action=cache-sessions actor=%s model=%q count=%d", actor, model, len(list))
	if list == nil {
		list = []infer.CacheSession{}
	}
	json.NewEncoder(w).Encode(map[string]any{"sessions": list, "count": len(list)})
}
