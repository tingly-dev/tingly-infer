package eval

import (
	"encoding/base64"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/media"
	"github.com/tingly-dev/tingly-infer/limitread"
)

var windowsDriveRE = regexp.MustCompile(`^[A-Za-z]:`)

// validateMediaPath checks that a media block path is a clean repository-
// relative path. The same rule runs at load time and again before reading, so
// a suite cannot escape the repository root with ".." or an absolute path.
func validateMediaPath(p string) error {
	if p == "" {
		return errors.New("media block requires path")
	}
	if strings.TrimSpace(p) != p {
		return fmt.Errorf("path %q must not have surrounding whitespace", p)
	}
	if strings.ContainsRune(p, 0) {
		return fmt.Errorf("path %q contains a NUL byte", p)
	}
	if strings.HasPrefix(p, "/") || strings.HasPrefix(p, `\`) || filepath.IsAbs(p) || windowsDriveRE.MatchString(p) {
		return fmt.Errorf("path %q must be relative to the repository root", p)
	}
	if strings.HasSuffix(p, "/") || strings.HasSuffix(p, `\`) {
		return fmt.Errorf("path %q must name a file", p)
	}
	segments := strings.FieldsFunc(p, func(r rune) bool { return r == '/' || r == '\\' })
	if len(segments) == 0 {
		return fmt.Errorf("path %q must name a file", p)
	}
	for _, seg := range segments {
		if seg == "." || seg == ".." {
			return fmt.Errorf("path %q must not contain %q segments", p, seg)
		}
	}
	return nil
}

// loadContentBlocks reads media files and maps YAML content blocks onto
// contracts.Blocks. root is the repository root. Files are read at run time;
// each image or audio block is bounded by the runtime's 8 MiB media limit.
// audioOverride, when non-empty, replaces every audio block's path (the
// models.audio_env hint).
func loadContentBlocks(root string, blocks []ContentBlock, audioOverride string) ([]contracts.Block, error) {
	out := make([]contracts.Block, 0, len(blocks))
	for i, b := range blocks {
		switch b.Type {
		case "text":
			out = append(out, contracts.Block{Type: contracts.BlockText, Text: b.Text})
		case "image", "audio":
			path := b.Path
			if b.Type == "audio" && audioOverride != "" {
				path = audioOverride
			}
			if err := validateMediaPath(path); err != nil {
				return nil, fmt.Errorf("content[%d]: %w", i, err)
			}
			full, err := resolveInsideRoot(root, path)
			if err != nil {
				return nil, fmt.Errorf("content[%d]: %w", i, err)
			}
			maxBytes := int64(media.DefaultMaxImageBytes)
			if b.Type == "audio" {
				maxBytes = int64(media.DefaultMaxAudioBytes)
			}
			info, err := os.Stat(full)
			if err != nil {
				return nil, fmt.Errorf("content[%d]: %w", i, err)
			}
			if !info.Mode().IsRegular() {
				return nil, fmt.Errorf("content[%d]: %s is not a regular file", i, path)
			}
			if err := ensureNoSymlinkEscape(root, full); err != nil {
				return nil, fmt.Errorf("content[%d]: %w", i, err)
			}
			if info.Size() > maxBytes {
				return nil, fmt.Errorf("content[%d]: %s is %d bytes, exceeds %d-byte %s limit", i, path, info.Size(), maxBytes, b.Type)
			}
			data, err := limitread.File(full, maxBytes)
			if err != nil {
				return nil, fmt.Errorf("content[%d]: %w", i, err)
			}
			mediaType, err := mediaTypeForPath(b.Type, path)
			if err != nil {
				return nil, fmt.Errorf("content[%d]: %w", i, err)
			}
			out = append(out, contracts.Block{
				Type:   b.Type,
				Source: &contracts.MediaSource{Type: "base64", MediaType: mediaType, Data: base64.StdEncoding.EncodeToString(data)},
			})
		default:
			return nil, fmt.Errorf("content[%d]: unknown block type %q", i, b.Type)
		}
	}
	return out, nil
}

// resolveInsideRoot joins a validated relative path to root and verifies the
// result stays under root after symlink-free lexical cleaning.
func resolveInsideRoot(root, rel string) (string, error) {
	if strings.TrimSpace(root) == "" {
		return "", errors.New("repository root is empty")
	}
	absRoot, err := filepath.Abs(root)
	if err != nil {
		return "", err
	}
	clean := filepath.Clean(filepath.Join(absRoot, filepath.FromSlash(strings.ReplaceAll(rel, `\`, "/"))))
	inside, err := filepath.Rel(absRoot, clean)
	if err != nil || inside == ".." || strings.HasPrefix(inside, ".."+string(filepath.Separator)) || filepath.IsAbs(inside) {
		return "", fmt.Errorf("path %q escapes the repository root", rel)
	}
	return clean, nil
}

// ensureNoSymlinkEscape resolves symlinks on an existing media file and checks
// the target still lives under the repository root.
func ensureNoSymlinkEscape(root, full string) error {
	realRoot, err := filepath.EvalSymlinks(root)
	if err != nil {
		return nil // root may be virtual in tests; lexical check already ran
	}
	realFile, err := filepath.EvalSymlinks(full)
	if err != nil {
		return err
	}
	inside, err := filepath.Rel(realRoot, realFile)
	if err != nil || inside == ".." || strings.HasPrefix(inside, ".."+string(filepath.Separator)) || filepath.IsAbs(inside) {
		return fmt.Errorf("path %q resolves outside the repository root", full)
	}
	return nil
}

func mediaTypeForPath(kind, p string) (string, error) {
	ext := strings.ToLower(filepath.Ext(p))
	if kind == "image" {
		switch ext {
		case ".png":
			return "image/png", nil
		case ".jpg", ".jpeg":
			return "image/jpeg", nil
		case ".gif":
			return "image/gif", nil
		}
		return "", fmt.Errorf("image path %q must end in .png, .jpg, .jpeg or .gif", p)
	}
	switch ext {
	case ".wav":
		return "audio/wav", nil
	case ".mp3":
		return "audio/mpeg", nil
	}
	return "", fmt.Errorf("audio path %q must end in .wav or .mp3", p)
}

// buildMessages converts a chat case's YAML messages into runtime messages.
// Plain string content stays in Message.Content; block lists are read and
// mapped to Message.Blocks for both the native and HTTP paths.
func buildMessages(root string, msgs []Message, audioOverride string) ([]contracts.Message, error) {
	out := make([]contracts.Message, len(msgs))
	for i, m := range msgs {
		if !m.Content.List {
			out[i] = contracts.Message{Role: m.Role, Content: m.Content.Text}
			continue
		}
		blocks, err := loadContentBlocks(root, m.Content.Blocks, audioOverride)
		if err != nil {
			return nil, fmt.Errorf("messages[%d]: %w", i, err)
		}
		out[i] = contracts.Message{Role: m.Role, Blocks: blocks}
	}
	return out, nil
}

// RepoRoot walks up from start until it finds go.mod and Taskfile.yml, which
// identifies the repository root used for relative media paths.
func RepoRoot(start string) string {
	if start == "" {
		dir, err := os.Getwd()
		if err != nil {
			return "."
		}
		start = dir
	}
	dir, err := filepath.Abs(start)
	if err != nil {
		return start
	}
	for {
		if fileExists(filepath.Join(dir, "go.mod")) && fileExists(filepath.Join(dir, "Taskfile.yml")) {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return start
		}
		dir = parent
	}
}

func fileExists(path string) bool {
	info, err := os.Stat(path)
	return err == nil && info.Mode().IsRegular()
}
