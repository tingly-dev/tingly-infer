package eval

import (
	"encoding/binary"
	"io"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/townsendmerino/aikit/v2/gguf"
)

// maxModelHeaderBytes bounds the prefix read to detect a model kind, matching
// the runtime's image header reader.
const maxModelHeaderBytes = 32 << 20

type imageModelCacheEntry struct {
	size    int64
	modTime time.Time
	image   bool
}

// imageModelCache memoizes the header classification so one run that calls
// ResolveModel once per suite reads each model header only once.
var imageModelCache sync.Map

// isImageModelPath reports whether path looks like an image-generation
// checkpoint rather than a text GGUF. stable-diffusion.cpp single-file GGUFs
// carry no text architecture metadata (or an sd* architecture); safetensors
// files are image components too. Unknown or corrupt headers are left to the
// normal text path so the runtime's parse error is reported instead.
func isImageModelPath(path string) bool {
	st, err := os.Stat(path)
	if err != nil || !st.Mode().IsRegular() {
		return false
	}
	if cached, ok := imageModelCache.Load(path); ok {
		entry := cached.(imageModelCacheEntry)
		if entry.size == st.Size() && entry.modTime.Equal(st.ModTime()) {
			return entry.image
		}
	}
	image := detectImageModelPath(path)
	imageModelCache.Store(path, imageModelCacheEntry{size: st.Size(), modTime: st.ModTime(), image: image})
	return image
}

func detectImageModelPath(path string) bool {
	f, err := os.Open(path)
	if err != nil {
		return false
	}
	defer f.Close()
	var head [8]byte
	n, err := io.ReadFull(f, head[:])
	if err != nil && err != io.ErrUnexpectedEOF {
		return false
	}
	if n < 4 {
		return false
	}
	if string(head[:4]) == "GGUF" {
		st, err := f.Stat()
		if err != nil {
			return false
		}
		size := min(st.Size(), int64(maxModelHeaderBytes))
		if size < 4 {
			return false
		}
		buf := make([]byte, size)
		copy(buf, head[:n])
		if _, err := f.Seek(int64(n), io.SeekStart); err != nil {
			return false
		}
		if int64(n) < size {
			if _, err := io.ReadFull(f, buf[n:]); err != nil {
				return false
			}
		}
		g, err := gguf.OpenGGUFBytes(buf)
		if err != nil {
			return false
		}
		defer g.Close()
		arch, _ := g.Str("general.architecture")
		arch = strings.ToLower(strings.TrimSpace(arch))
		if arch == "" {
			return true
		}
		// stable-diffusion.cpp checkpoints carry sd*/stable-diffusion*
		// architectures, or a diffusion family name in converted files.
		for _, prefix := range []string{
			"sd", "stable-diffusion", "stable_diffusion",
			"flux", "qwen_image", "qwen-image", "z_image", "z-image",
		} {
			if strings.HasPrefix(arch, prefix) {
				return true
			}
		}
		return strings.Contains(arch, "diffusion")
	}
	if n == 8 {
		headerLen := binary.LittleEndian.Uint64(head[:])
		st, err := f.Stat()
		if err != nil || headerLen == 0 || headerLen > 100<<20 || int64(headerLen)+8 > st.Size() {
			return false
		}
		probe := make([]byte, min(headerLen, 64))
		if _, err := io.ReadFull(f, probe); err != nil {
			return false
		}
		return strings.HasPrefix(strings.TrimSpace(string(probe)), "{")
	}
	return false
}
