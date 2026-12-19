// Package media resolves image inputs for the native API and validates them
// before a request reaches a backend. The OpenAI HTTP surface accepts data:
// URIs only; remote URLs are fetched only for trusted native callers.
package media

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/netip"
	"net/url"
	"slices"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
)

const (
	// DefaultMaxImages bounds images per request.
	DefaultMaxImages = 4
	// DefaultMaxImageBytes bounds one decoded image. The values are modest
	// because llama.cpp's mtmd preprocesses pixels, not the compressed bytes.
	DefaultMaxImageBytes = 8 << 20
	// DefaultMaxAudios bounds audio clips per request.
	DefaultMaxAudios = 4
	// DefaultMaxAudioBytes bounds one encoded audio clip (WAV or MP3). The
	// engine decodes it to mono float32 samples and resamples those to the
	// projector's sample rate.
	DefaultMaxAudioBytes = 8 << 20
	// maxURL bounds an image URL before any download starts.
	maxURL = 2048
)

// Policy bounds media resolution. Zero values use the defaults.
type Policy struct {
	// Client overrides the download client. The default client refuses
	// private, loopback, link-local and multicast destinations and follows
	// only http(s) redirects, so a remote URL cannot reach an internal
	// service. It is an in-module seam for tests and trusted callers; the
	// runtime's URL path always uses the restricted default.
	Client        *http.Client
	MaxImages     int
	MaxImageBytes int64
	MaxAudios     int
	MaxAudioBytes int64
}

// DefaultPolicy returns the limits used by the runtime and the HTTP server.
func DefaultPolicy() Policy {
	return Policy{MaxImages: DefaultMaxImages, MaxImageBytes: DefaultMaxImageBytes,
		MaxAudios: DefaultMaxAudios, MaxAudioBytes: DefaultMaxAudioBytes}
}

// maxRedirects bounds an image download redirect chain.
const maxRedirects = 3

// defaultClient fetches image URLs without letting a caller reach the host's
// own network. It resolves the host once and dials the allowed address
// directly, so DNS rebinding cannot move the connection after the check. One
// client is shared so its connection pool is reused across requests.
var defaultFetchClient = newDefaultClient()

func defaultClient() *http.Client { return defaultFetchClient }

func newDefaultClient() *http.Client {
	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.Proxy = nil
	transport.DialContext = dialPublic
	transport.ResponseHeaderTimeout = 10 * time.Second
	return &http.Client{
		Timeout:   15 * time.Second,
		Transport: transport,
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			if len(via) > maxRedirects {
				return errors.New("image URL has too many redirects")
			}
			if req.URL.Scheme != "http" && req.URL.Scheme != "https" {
				return errors.New("image URL redirect must use http or https")
			}
			if req.URL.Host == "" {
				return errors.New("image URL redirect has no host")
			}
			return nil
		},
	}
}

// dialPublic dials only addresses that are not local to the host. Every
// resolved address is checked; a host that resolves to both a public and a
// private address uses the public one.
func dialPublic(ctx context.Context, network, addr string) (net.Conn, error) {
	host, port, err := net.SplitHostPort(addr)
	if err != nil {
		return nil, err
	}
	ips, err := net.DefaultResolver.LookupIPAddr(ctx, host)
	if err != nil {
		return nil, fmt.Errorf("resolve image host: %w", err)
	}
	d := &net.Dialer{Timeout: 5 * time.Second}
	var lastErr error
	for _, ip := range ips {
		a, ok := netip.AddrFromSlice(ip.IP)
		if !ok || !publicAddr(a.Unmap()) {
			continue
		}
		conn, err := d.DialContext(ctx, network, net.JoinHostPort(a.String(), port))
		if err == nil {
			return conn, nil
		}
		lastErr = err
	}
	if lastErr != nil {
		return nil, lastErr
	}
	return nil, fmt.Errorf("image host %q is not a public address", host)
}

// publicAddr reports whether an address is globally routable and outside the
// ranges that name the host itself or a neighbouring private network.
func publicAddr(a netip.Addr) bool {
	if !a.IsValid() || !a.IsGlobalUnicast() || a.IsPrivate() || a.IsLoopback() ||
		a.IsLinkLocalUnicast() || a.IsLinkLocalMulticast() || a.IsMulticast() || a.IsUnspecified() {
		return false
	}
	if a.Is4() {
		b := a.As4()
		switch {
		case b[0] == 0: // 0.0.0.0/8
			return false
		case b[0] == 100 && b[1]&0xc0 == 64: // 100.64.0.0/10 carrier NAT
			return false
		case b[0] == 192 && b[1] == 0 && b[2] == 0: // 192.0.0.0/24 IETF
			return false
		case b[0] == 198 && b[1]&0xfe == 18: // 198.18.0.0/15 benchmarking
			return false
		case b[0] >= 240: // 240.0.0.0/4 reserved and broadcast
			return false
		}
		return true
	}
	// IPv4-embedding IPv6 prefixes would let a translator reach the host's
	// own IPv4 neighbours, so they are not public destinations.
	for _, p := range nonPublicV6 {
		if p.Contains(a) {
			return false
		}
	}
	return true
}

// nonPublicV6 lists IPv6 ranges that tunnel to, translate to or document an
// IPv4 destination instead of routing on their own.
var nonPublicV6 = []netip.Prefix{
	netip.MustParsePrefix("::/96"),          // IPv4-compatible (deprecated)
	netip.MustParsePrefix("64:ff9b::/96"),   // NAT64 well-known prefix
	netip.MustParsePrefix("64:ff9b:1::/48"), // local-use NAT64 (RFC 8215)
	netip.MustParsePrefix("2002::/16"),      // 6to4
	netip.MustParsePrefix("2001::/32"),      // Teredo
	netip.MustParsePrefix("2001:10::/28"),   // ORCHID (deprecated)
	netip.MustParsePrefix("2001:20::/28"),   // ORCHIDv2
	netip.MustParsePrefix("2001:db8::/32"),  // documentation
	netip.MustParsePrefix("100::/64"),       // discard-only
}

func (p Policy) normalized() Policy {
	if p.MaxImages <= 0 {
		p.MaxImages = DefaultMaxImages
	}
	if p.MaxImageBytes <= 0 {
		p.MaxImageBytes = DefaultMaxImageBytes
	}
	if p.MaxAudios <= 0 {
		p.MaxAudios = DefaultMaxAudios
	}
	if p.MaxAudioBytes <= 0 {
		p.MaxAudioBytes = DefaultMaxAudioBytes
	}
	if p.Client == nil {
		p.Client = defaultClient()
	}
	return p
}

// Image is one decoded image in prompt order.
type Image struct {
	MediaType string
	Data      []byte
	Digest    [32]byte
}

// Audio is one decoded audio clip in prompt order. Samples are mono float32
// at Rate hertz; the backend resamples them to the projector's rate.
type Audio struct {
	MediaType string
	Samples   []float32
	Rate      int
	Digest    [32]byte
}

// Stats summarizes the media of a request without downloading remote URLs.
type Stats struct {
	Images     int
	ImageBytes int64
	Audios     int
	AudioBytes int64
	TextBytes  int64
}

// HasImages reports whether any message carries an image block.
func HasImages(messages []contracts.Message) bool {
	return slices.ContainsFunc(messages, func(m contracts.Message) bool {
		return slices.ContainsFunc(m.Blocks, func(b contracts.Block) bool { return b.Type == contracts.BlockImage })
	})
}

// HasAudio reports whether any message carries an audio block.
func HasAudio(messages []contracts.Message) bool {
	return slices.ContainsFunc(messages, func(m contracts.Message) bool {
		return slices.ContainsFunc(m.Blocks, func(b contracts.Block) bool { return b.Type == contracts.BlockAudio })
	})
}

// Check validates image placement, sources and sizes. It never fetches a
// remote URL, so a caller can reject a request before admission or download.
func Check(messages []contracts.Message, p Policy) (Stats, error) {
	p = p.normalized()
	var s Stats
	for i, m := range messages {
		s.TextBytes += int64(len(m.Content) + len(m.ToolCallID))
		for _, c := range m.ToolCalls {
			s.TextBytes += int64(len(c.ID) + len(c.Type) + len(c.Function.Name) + len(c.Function.Arguments))
		}
		for _, b := range m.Blocks {
			if b.Type == contracts.BlockToolResult {
				if slices.ContainsFunc(b.Content, func(c contracts.Block) bool {
					return c.Type == contracts.BlockImage || c.Type == contracts.BlockAudio
				}) {
					return s, fmt.Errorf("message %d: tool_result content supports text blocks only", i+1)
				}
			}
			s.TextBytes += blockTextSize(b)
			switch b.Type {
			case contracts.BlockImage:
				if m.Role != "user" {
					return s, fmt.Errorf("message %d: images are only supported in user messages", i+1)
				}
				s.Images++
				if s.Images > p.MaxImages {
					return s, fmt.Errorf("at most %d images per request", p.MaxImages)
				}
				n, err := sourceSize(b.Source, p)
				if err != nil {
					return s, fmt.Errorf("message %d: %w", i+1, err)
				}
				s.ImageBytes += n
			case contracts.BlockAudio:
				if m.Role != "user" {
					return s, fmt.Errorf("message %d: audio is only supported in user messages", i+1)
				}
				s.Audios++
				if s.Audios > p.MaxAudios {
					return s, fmt.Errorf("at most %d audio clips per request", p.MaxAudios)
				}
				n, err := audioSourceSize(b.Source, p)
				if err != nil {
					return s, fmt.Errorf("message %d: %w", i+1, err)
				}
				s.AudioBytes += n
			}
		}
	}
	return s, nil
}

// blockTextSize counts every string that can reach a template. Image data is
// accounted for separately, by decoded size.
func blockTextSize(b contracts.Block) int64 {
	n := int64(len(b.Text) + len(b.Thinking) + len(b.Signature) + len(b.Data) + len(b.Name) + len(b.ID) + len(b.ToolUseID) + len(b.Input))
	for _, c := range b.Content {
		n += blockTextSize(c)
	}
	return n
}

// sourceSize validates the source shape and returns the decoded byte count
// for base64 data. Remote URLs count as zero until they are resolved.
func sourceSize(src *contracts.ImageSource, p Policy) (int64, error) {
	if src == nil {
		return 0, errors.New("image source is required")
	}
	switch src.Type {
	case "base64":
		if _, err := NormalizeType(src.MediaType); err != nil {
			return 0, err
		}
		if len(src.Data) == 0 {
			return 0, errors.New("image data is required")
		}
		if int64(base64.StdEncoding.DecodedLen(len(src.Data))) > p.MaxImageBytes+3 {
			return 0, fmt.Errorf("image exceeds %d bytes", p.MaxImageBytes)
		}
		data, err := decodeBase64(src.Data)
		if err != nil {
			return 0, err
		}
		if int64(len(data)) > p.MaxImageBytes {
			return 0, fmt.Errorf("image exceeds %d bytes", p.MaxImageBytes)
		}
		return int64(len(data)), nil
	case "url":
		if len(src.URL) == 0 {
			return 0, errors.New("image URL is required")
		}
		if len(src.URL) > maxURL {
			return 0, fmt.Errorf("image URL exceeds %d characters", maxURL)
		}
		if strings.HasPrefix(src.URL, "data:") {
			_, data, err := ParseDataURI(src.URL, p)
			if err != nil {
				return 0, err
			}
			return int64(len(data)), nil
		}
		u, err := url.Parse(src.URL)
		if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
			return 0, errors.New("image URL must use http or https")
		}
		return 0, nil
	default:
		return 0, fmt.Errorf("unsupported image source type %q", src.Type)
	}
}

// audioSourceSize validates an audio source and returns its decoded size.
// Audio is base64 only: the OpenAI input_audio form has no URL, and the
// engine does not fetch remote audio.
func audioSourceSize(src *contracts.MediaSource, p Policy) (int64, error) {
	if src == nil {
		return 0, errors.New("audio source is required")
	}
	if src.Type != "base64" {
		return 0, fmt.Errorf("audio source type %q is unsupported; send base64", src.Type)
	}
	if _, err := NormalizeAudioType(src.MediaType); err != nil {
		return 0, err
	}
	if len(src.Data) == 0 {
		return 0, errors.New("audio data is required")
	}
	if int64(base64.StdEncoding.DecodedLen(len(src.Data))) > p.MaxAudioBytes+3 {
		return 0, fmt.Errorf("audio exceeds %d bytes", p.MaxAudioBytes)
	}
	data, err := decodeBase64(src.Data)
	if err != nil {
		return 0, err
	}
	if int64(len(data)) > p.MaxAudioBytes {
		return 0, fmt.Errorf("audio exceeds %d bytes", p.MaxAudioBytes)
	}
	return int64(len(data)), nil
}

// ResolveAudio decodes one base64 audio source into mono float32 samples.
func ResolveAudio(src *contracts.MediaSource, p Policy) (Audio, error) {
	p = p.normalized()
	if src == nil {
		return Audio{}, errors.New("audio source is required")
	}
	if src.Type != "base64" {
		return Audio{}, fmt.Errorf("audio source type %q is unsupported; send base64", src.Type)
	}
	if len(src.Data) == 0 {
		return Audio{}, errors.New("audio data is required")
	}
	mt, err := NormalizeAudioType(src.MediaType)
	if err != nil {
		return Audio{}, err
	}
	data, err := decodeBase64(src.Data)
	if err != nil {
		return Audio{}, err
	}
	if int64(len(data)) > p.MaxAudioBytes {
		return Audio{}, fmt.Errorf("audio exceeds %d bytes", p.MaxAudioBytes)
	}
	var samples []float32
	var rate int
	switch mt {
	case "audio/wav":
		samples, rate, err = DecodeWAV(data)
	case "audio/mpeg":
		samples, rate, err = DecodeMP3(data)
	default:
		return Audio{}, fmt.Errorf("unsupported audio media type %q", mt)
	}
	if err != nil {
		return Audio{}, err
	}
	return Audio{MediaType: mt, Samples: samples, Rate: rate, Digest: digest(mt, data)}, nil
}

// NormalizeAudioType returns a supported audio media type in lower case.
func NormalizeAudioType(mt string) (string, error) {
	if i := strings.IndexByte(mt, ';'); i >= 0 {
		mt = mt[:i]
	}
	mt = strings.ToLower(strings.TrimSpace(mt))
	switch mt {
	case "audio/wav", "audio/x-wav", "audio/wave", "audio/vnd.wave":
		return "audio/wav", nil
	case "audio/mpeg", "audio/mp3":
		return "audio/mpeg", nil
	case "audio/aac", "audio/aacp", "audio/mp4", "audio/m4a", "audio/x-m4a":
		return "", fmt.Errorf("audio media type %q is not supported yet; send audio/wav or audio/mpeg (MP3)", mt)
	default:
		return "", fmt.Errorf("audio media type must be audio/wav or audio/mpeg (MP3), got %q", mt)
	}
}

// Resolve decodes one image source. Base64 and data: URIs are decoded
// locally; http(s) URLs are downloaded by the trusted native path.
func Resolve(src *contracts.ImageSource, p Policy) (Image, error) {
	p = p.normalized()
	if src == nil {
		return Image{}, errors.New("image source is required")
	}
	switch src.Type {
	case "base64":
		if len(src.Data) == 0 {
			return Image{}, errors.New("image data is required")
		}
		mt, err := NormalizeType(src.MediaType)
		if err != nil {
			return Image{}, err
		}
		data, err := decodeBase64(src.Data)
		if err != nil {
			return Image{}, err
		}
		return finish(mt, data, p)
	case "url":
		if len(src.URL) == 0 {
			return Image{}, errors.New("image URL is required")
		}
		if strings.HasPrefix(src.URL, "data:") {
			mt, data, err := ParseDataURI(src.URL, p)
			if err != nil {
				return Image{}, err
			}
			return finish(mt, data, p)
		}
		return fetch(src.URL, p)
	default:
		return Image{}, fmt.Errorf("unsupported image source type %q", src.Type)
	}
}

func fetch(raw string, p Policy) (Image, error) {
	if len(raw) > maxURL {
		return Image{}, fmt.Errorf("image URL exceeds %d characters", maxURL)
	}
	u, err := url.Parse(raw)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return Image{}, errors.New("image URL must use http or https")
	}
	resp, err := p.Client.Get(u.String())
	if err != nil {
		return Image{}, fmt.Errorf("fetch image: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return Image{}, fmt.Errorf("fetch image: %s", resp.Status)
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, p.MaxImageBytes+1))
	if err != nil {
		return Image{}, fmt.Errorf("read image: %w", err)
	}
	if int64(len(data)) > p.MaxImageBytes {
		return Image{}, fmt.Errorf("image exceeds %d bytes", p.MaxImageBytes)
	}
	mt := resp.Header.Get("Content-Type")
	if i := strings.IndexByte(mt, ';'); i >= 0 {
		mt = mt[:i]
	}
	if mt == "" || mt == "application/octet-stream" {
		mt = sniff(data)
	}
	return finish(mt, data, p)
}

// ParseDataURI decodes a data: URI. Only base64 payloads are supported, and
// the decoded size is bounded before allocation.
func ParseDataURI(uri string, p Policy) (string, []byte, error) {
	p = p.normalized()
	if !strings.HasPrefix(uri, "data:") {
		return "", nil, errors.New("not a data: URI")
	}
	header, data, ok := strings.Cut(uri[len("data:"):], ",")
	if !ok {
		return "", nil, errors.New("invalid data: URI")
	}
	parts := strings.Split(header, ";")
	if len(parts) < 2 || !strings.EqualFold(parts[len(parts)-1], "base64") {
		return "", nil, errors.New("image data: URI must use base64")
	}
	mt, err := NormalizeType(parts[0])
	if err != nil {
		return "", nil, err
	}
	if int64(base64.StdEncoding.DecodedLen(len(data))) > p.MaxImageBytes+3 {
		return "", nil, fmt.Errorf("image exceeds %d bytes", p.MaxImageBytes)
	}
	decoded, err := decodeBase64(data)
	if err != nil {
		return "", nil, err
	}
	if int64(len(decoded)) > p.MaxImageBytes {
		return "", nil, fmt.Errorf("image exceeds %d bytes", p.MaxImageBytes)
	}
	return mt, decoded, nil
}

func finish(declared string, data []byte, p Policy) (Image, error) {
	if int64(len(data)) > p.MaxImageBytes {
		return Image{}, fmt.Errorf("image exceeds %d bytes", p.MaxImageBytes)
	}
	actual := sniff(data)
	if actual == "" {
		return Image{}, errors.New("unsupported image data (expected PNG, JPEG or GIF)")
	}
	if declared == "" {
		declared = actual
	}
	declared, err := NormalizeType(declared)
	if err != nil {
		return Image{}, err
	}
	if declared != actual {
		return Image{}, fmt.Errorf("image data is %s, not %s", actual, declared)
	}
	return Image{MediaType: declared, Data: data, Digest: digest(declared, data)}, nil
}

// NormalizeType returns a supported media type in lower case.
func NormalizeType(mt string) (string, error) {
	if i := strings.IndexByte(mt, ';'); i >= 0 {
		mt = mt[:i]
	}
	mt = strings.ToLower(strings.TrimSpace(mt))
	switch mt {
	case "image/png", "image/jpeg", "image/gif":
		return mt, nil
	case "image/webp":
		return "", errors.New("image/webp is not supported by the llama.cpp projector")
	default:
		return "", fmt.Errorf("image media type must be image/png, image/jpeg or image/gif, got %q", mt)
	}
}

func decodeBase64(s string) ([]byte, error) {
	data, err := base64.StdEncoding.DecodeString(s)
	if err == nil {
		return data, nil
	}
	if data, rawErr := base64.RawStdEncoding.DecodeString(s); rawErr == nil {
		return data, nil
	}
	return nil, fmt.Errorf("data is not valid base64: %v", err)
}

func sniff(data []byte) string {
	switch {
	case bytes.HasPrefix(data, []byte("\x89PNG\r\n\x1a\n")):
		return "image/png"
	case bytes.HasPrefix(data, []byte{0xff, 0xd8, 0xff}):
		return "image/jpeg"
	case bytes.HasPrefix(data, []byte("GIF87a")), bytes.HasPrefix(data, []byte("GIF89a")):
		return "image/gif"
	}
	return ""
}

func digest(mt string, data []byte) [32]byte {
	h := sha256.New()
	h.Write([]byte(mt))
	h.Write([]byte{0})
	h.Write(data)
	var sum [32]byte
	copy(sum[:], h.Sum(nil))
	return sum
}
