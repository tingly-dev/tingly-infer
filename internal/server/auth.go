package server

import (
	"context"
	"crypto/sha256"
	"crypto/subtle"
	"net/http"
)

type trustedKey struct{}

// withTrusted marks a request whose caller the worker has authenticated. Only
// such a caller may supply its own request id or identity headers.
func withTrusted(ctx context.Context) context.Context {
	return context.WithValue(ctx, trustedKey{}, true)
}

func trusted(ctx context.Context) bool {
	v, _ := ctx.Value(trustedKey{}).(bool)
	return v
}

// RequireBearer protects all worker routes, including discovery and health.
// Keep the worker on loopback even when a provider credential is configured.
func RequireBearer(next http.Handler, key string) http.Handler {
	expected := sha256.Sum256([]byte("Bearer " + key))
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		auth := r.Header.Values("Authorization")
		got := sha256.Sum256([]byte(r.Header.Get("Authorization")))
		if key == "" || len(auth) != 1 || subtle.ConstantTimeCompare(expected[:], got[:]) != 1 {
			w.Header().Set("WWW-Authenticate", "Bearer")
			respond(w, http.StatusUnauthorized, errorBody(http.StatusUnauthorized, "invalid inference credential", "", "invalid_api_key"))
			return
		}
		next.ServeHTTP(w, r.WithContext(withTrusted(r.Context())))
	})
}
