package bundle

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"time"
)

// Export writes one deterministic bundle to w. Payload entries are streamed in
// destination order and hashed while they are copied, so every file is read
// once. The manifest is written last because it records those digests.
//
// On error the caller should discard the output; Export may already have
// written part of the stream.
func Export(w io.Writer, plan Plan) (*Manifest, error) {
	files, links, total, err := planEntries(plan)
	if err != nil {
		return nil, err
	}
	entries := append(files, links...)
	m := &Manifest{
		Schema:      Schema,
		Tool:        "tingly-infer",
		ToolVersion: Version(),
		Platform:    plan.Platform,
		Config:      plan.Config.Dest,
		Entries:     entries,
		Packs:       sortedPacks(plan.Packs),
		TotalBytes:  total,
	}

	// One zeroed timestamp for every header keeps the archive reproducible.
	epoch := time.Unix(0, 0).UTC()

	gz := gzip.NewWriter(w)
	gz.Header.ModTime = epoch
	gz.Header.Name = ""
	gz.Header.Comment = ""
	gz.Header.OS = 255
	tw := tar.NewWriter(gz)

	sources := make([]File, 0, len(plan.Files)+1)
	sources = append(sources, plan.Config)
	sources = append(sources, plan.Files...)
	// planEntries sorted a copy; index the sources by destination.
	byDest := make(map[string]File, len(sources))
	for _, f := range sources {
		byDest[f.Dest] = f
	}

	for i := range m.Entries {
		e := &m.Entries[i]
		if e.Type != TypeFile {
			continue
		}
		f := byDest[e.Dest]
		sum, err := writePayload(tw, gz, epoch, f, e)
		if err != nil {
			return nil, fmt.Errorf("bundle: %s: %w", e.Dest, err)
		}
		e.SHA256 = sum
		if err := tw.Flush(); err != nil {
			return nil, err
		}
	}

	m.Components = componentSummary(m.Entries)
	if err := Validate(m); err != nil {
		return nil, err
	}
	data, err := marshalManifest(m)
	if err != nil {
		return nil, err
	}
	if err := tw.WriteHeader(&tar.Header{
		Name: ManifestName, Mode: 0o644, Size: int64(len(data)),
		Typeflag: tar.TypeReg, ModTime: epoch, Uid: 0, Gid: 0,
		Uname: "", Gname: "",
	}); err != nil {
		return nil, err
	}
	if _, err := tw.Write(data); err != nil {
		return nil, err
	}
	if err := tw.Close(); err != nil {
		return nil, err
	}
	if err := gz.Close(); err != nil {
		return nil, err
	}
	return m, nil
}

// writePayload copies one file into the archive and returns its SHA-256. A
// file whose size changes while it is read is rejected rather than silently
// truncated by the fixed tar header.
func writePayload(tw *tar.Writer, gz *gzip.Writer, epoch time.Time, f File, e *Entry) (string, error) {
	var r io.Reader
	var closer io.Closer
	if f.Data != nil {
		r = bytes.NewReader(f.Data)
	} else {
		file, err := os.Open(f.Local)
		if err != nil {
			return "", err
		}
		info, err := file.Stat()
		if err != nil {
			file.Close()
			return "", err
		}
		if !info.Mode().IsRegular() {
			file.Close()
			return "", fmt.Errorf("%s is not a regular file", f.Local)
		}
		if info.Size() != e.Size {
			file.Close()
			return "", fmt.Errorf("%s changed during export (size %d, manifest %d)", f.Local, info.Size(), e.Size)
		}
		r, closer = file, file
	}
	if closer != nil {
		defer closer.Close()
	}
	if err := tw.WriteHeader(&tar.Header{
		Name: e.Path, Mode: int64(e.Mode), Size: e.Size,
		Typeflag: tar.TypeReg, ModTime: epoch, Uid: 0, Gid: 0,
		Uname: "", Gname: "",
	}); err != nil {
		return "", err
	}
	h := sha256.New()
	n, err := io.CopyN(io.MultiWriter(tw, h), r, e.Size)
	if err != nil {
		return "", err
	}
	if n != e.Size {
		return "", fmt.Errorf("short read: got %d of %d bytes", n, e.Size)
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}
