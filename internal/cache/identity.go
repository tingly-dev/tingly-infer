package cache

import (
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"strings"
)

// Identity is the trusted end-user boundary of one request. Only the embedding
// host (or a worker behind its own credential check) may set it; Infer never
// derives it from message content, protocol fields or client headers.
//
// Tenant, User and Session form a hierarchy. Explicit session handles and
// automatic prefix entries created under one identity never match another, so
// two end users behind the same provider credential cannot share KV. Leave
// Session empty to let one user reuse prefixes across conversations. A zero
// Identity keeps the earlier behaviour: the credential or Scope alone decides.
type Identity struct {
	Tenant, User, Session string
}

// MaxIdentityField bounds each Identity field accepted from a transport.
const MaxIdentityField = 256

var ErrIdentity = errors.New("invalid identity")

// IsZero reports whether no field carries a value. Blank fields count as unset.
func (id Identity) IsZero() bool {
	return strings.TrimSpace(id.Tenant) == "" && strings.TrimSpace(id.User) == "" && strings.TrimSpace(id.Session) == ""
}

// depth is the number of leading hierarchy levels a selector names.
func (id Identity) depth() int {
	switch {
	case strings.TrimSpace(id.Session) != "":
		return 3
	case strings.TrimSpace(id.User) != "":
		return 2
	case strings.TrimSpace(id.Tenant) != "":
		return 1
	}
	return 0
}

// normal maps blank fields to "", so a whitespace value never forms a
// separate bucket from an omitted one.
func (id Identity) normal() Identity {
	for _, f := range []*string{&id.Tenant, &id.User, &id.Session} {
		if strings.TrimSpace(*f) == "" {
			*f = ""
		}
	}
	return id
}

// path returns digests of tenant, tenant+user and tenant+user+session.
func (id Identity) path() (p [3][32]byte) {
	if id.IsZero() {
		return
	}
	id = id.normal()
	p[0] = digest("tenant", id.Tenant)
	p[1] = digest("user", id.Tenant, id.User)
	p[2] = digest("session", id.Tenant, id.User, id.Session)
	return
}

// digest hashes length-prefixed parts so field boundaries stay unambiguous.
func digest(parts ...string) [32]byte {
	h := sha256.New()
	var n [8]byte
	for _, s := range parts {
		binary.BigEndian.PutUint64(n[:], uint64(len(s)))
		h.Write(n[:])
		h.Write([]byte(s))
	}
	var out [32]byte
	h.Sum(out[:0])
	return out
}

// bind derives the matching key for a namespace and identity.
func bind(kind, namespace string, id Identity) [32]byte {
	if id.IsZero() {
		return digest(kind, namespace)
	}
	id = id.normal()
	return digest(kind, namespace, id.Tenant, id.User, id.Session)
}

// Validate bounds identity values received from a transport.
func (id Identity) Validate() error {
	for _, v := range []string{id.Tenant, id.User, id.Session} {
		if len(v) > MaxIdentityField {
			return ErrIdentity
		}
	}
	return nil
}
