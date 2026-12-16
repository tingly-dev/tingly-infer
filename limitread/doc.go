// Package limitread reads untrusted files with a byte ceiling so a corrupted
// or hostile file cannot make the process allocate without bound. It is pure
// Go and depends only on the standard library.
//
// # Basic use
//
//	b, err := limitread.File("config.json", 8<<20)
//
// File reads at most max+1 bytes, so the allocation follows the limit rather
// than the file's actual size, and reports an error once the file is larger
// than max.
package limitread
