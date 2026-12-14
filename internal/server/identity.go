package server

import (
	"context"
	"net/http"

	"github.com/tingly-dev/tingly-infer/internal/cache"
)

// Identity headers are honoured only behind TrustIdentity. Without it the
// worker rejects them, so a client cannot believe it is isolated when it is not.
const (
	TenantHeader      = "X-Tingly-Infer-Tenant"
	UserHeader        = "X-Tingly-Infer-User"
	UserSessionHeader = "X-Tingly-Infer-User-Session"
	identityRejection = "identity headers require a worker started with trusted identity"
)

var identityHeaders = []string{TenantHeader, UserHeader, UserSessionHeader}

type identityKey struct{}

// WithIdentity attaches a trusted identity to a request context. Only
// middleware that has already authenticated the caller may use it.
func WithIdentity(ctx context.Context, id cache.Identity) context.Context {
	return context.WithValue(ctx, identityKey{}, id)
}

func identityFrom(ctx context.Context) cache.Identity {
	id, _ := ctx.Value(identityKey{}).(cache.Identity)
	return id
}

// TrustIdentity requires the worker bearer credential, then moves the
// identity headers into the request context. Only the gateway holding that
// credential can therefore assign end users; anyone else is rejected.
func TrustIdentity(next http.Handler, key string) http.Handler {
	return RequireBearer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var vals [3]string
		for i, h := range identityHeaders {
			v := r.Header.Values(h)
			if len(v) > 1 {
				respond(w, 400, map[string]any{"error": map[string]string{"type": "invalid_request_error", "message": "repeated " + h}})
				return
			}
			if len(v) == 1 {
				vals[i] = v[0]
			}
		}
		id := cache.Identity{Tenant: vals[0], User: vals[1], Session: vals[2]}
		if err := id.Validate(); err != nil {
			respond(w, 400, map[string]any{"error": map[string]string{"type": "invalid_request_error", "message": "identity header too long"}})
			return
		}
		r = r.Clone(WithIdentity(r.Context(), id))
		for _, h := range identityHeaders {
			r.Header.Del(h)
		}
		next.ServeHTTP(w, r)
	}), key)
}

// untrustedIdentity reports identity headers that no trusted layer consumed.
func untrustedIdentity(r *http.Request) bool {
	for _, h := range identityHeaders {
		if len(r.Header.Values(h)) > 0 {
			return true
		}
	}
	return false
}
