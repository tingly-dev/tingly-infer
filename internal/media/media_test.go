package media

import (
	"bytes"
	"encoding/base64"
	"image"
	"image/color"
	"image/png"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
)

func pngBytes(t *testing.T) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, 8, 8))
	img.Set(1, 1, color.RGBA{R: 255, A: 255})
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func TestResolveBase64(t *testing.T) {
	data := pngBytes(t)
	img, err := Resolve(&contracts.ImageSource{Type: "base64", MediaType: "image/png", Data: base64.StdEncoding.EncodeToString(data)}, DefaultPolicy())
	if err != nil {
		t.Fatal(err)
	}
	if img.MediaType != "image/png" || !bytes.Equal(img.Data, data) || img.Digest == ([32]byte{}) {
		t.Fatalf("%+v", img)
	}
	// The same bytes resolve to the same digest; a different image does not.
	again, _ := Resolve(&contracts.ImageSource{Type: "base64", MediaType: "image/png", Data: base64.StdEncoding.EncodeToString(data)}, DefaultPolicy())
	if again.Digest != img.Digest {
		t.Fatal("digest is not stable")
	}
}

func TestResolveDataURI(t *testing.T) {
	data := pngBytes(t)
	uri := "data:image/png;base64," + base64.StdEncoding.EncodeToString(data)
	img, err := Resolve(&contracts.ImageSource{Type: "url", URL: uri}, DefaultPolicy())
	if err != nil || img.MediaType != "image/png" || !bytes.Equal(img.Data, data) {
		t.Fatalf("%+v %v", img, err)
	}
}

func TestResolveURL(t *testing.T) {
	data := pngBytes(t)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "image/png")
		w.Write(data)
	}))
	defer srv.Close()
	// A caller that fetches from a local origin supplies its own client; the
	// default client refuses loopback and private addresses (next test).
	p := DefaultPolicy()
	p.Client = srv.Client()
	img, err := Resolve(&contracts.ImageSource{Type: "url", URL: srv.URL + "/red.png"}, p)
	if err != nil || !bytes.Equal(img.Data, data) || img.MediaType != "image/png" {
		t.Fatalf("%+v %v", img, err)
	}
}

func TestDefaultURLFetchRefusesLocalHost(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Error("a local address was contacted")
	}))
	defer srv.Close()
	_, err := Resolve(&contracts.ImageSource{Type: "url", URL: srv.URL + "/red.png"}, DefaultPolicy())
	if err == nil || !strings.Contains(err.Error(), "not a public address") {
		t.Fatalf("got %v, want a public-address refusal", err)
	}
}

func TestPublicAddr(t *testing.T) {
	for _, tc := range []struct {
		addr string
		ok   bool
	}{
		{"8.8.8.8", true}, {"2001:4860:4860::8888", true},
		{"127.0.0.1", false}, {"::1", false}, {"0.0.0.0", false}, {"::", false},
		{"10.1.2.3", false}, {"172.16.0.1", false}, {"192.168.1.1", false},
		{"169.254.169.254", false}, {"fe80::1", false}, {"fd00::1", false},
		{"100.64.0.1", false}, {"192.0.0.1", false}, {"198.18.0.1", false}, {"255.255.255.255", false},
		{"::ffff:127.0.0.1", false}, {"224.0.0.1", false}, {"ff02::1", false},
		{"::127.0.0.1", false}, {"64:ff9b::a00:5", false}, {"64:ff9b:1::a00:5", false},
		{"2002:a00:5::", false}, {"2001:0:4136:e378::1", false}, {"2001:db8::1", false},
		{"100::1", false}, {"2001:20::1", false},
	} {
		a, err := netip.ParseAddr(tc.addr)
		if err != nil {
			t.Fatal(err)
		}
		if got := publicAddr(a.Unmap()); got != tc.ok {
			t.Errorf("publicAddr(%s) = %v, want %v", tc.addr, got, tc.ok)
		}
	}
}

func TestImageRedirectPolicy(t *testing.T) {
	client := defaultClient()
	for _, tc := range []struct {
		url  string
		hops int
		ok   bool
	}{
		{"https://example.com/a.png", 0, true},
		{"http://example.com/a.png", 1, true},
		{"file:///etc/passwd", 0, false},
		{"ftp://example.com/a.png", 0, false},
		{"https:///a.png", 0, false},
	} {
		req, err := http.NewRequest("GET", tc.url, nil)
		if err != nil {
			t.Fatal(err)
		}
		via := make([]*http.Request, tc.hops)
		if err := client.CheckRedirect(req, via); (err == nil) != tc.ok {
			t.Errorf("%s after %d hops: %v", tc.url, tc.hops, err)
		}
	}
	req, _ := http.NewRequest("GET", "https://example.com/next", nil)
	if err := client.CheckRedirect(req, make([]*http.Request, maxRedirects)); err != nil {
		t.Fatalf("refused a redirect chain at the limit: %v", err)
	}
	if err := client.CheckRedirect(req, make([]*http.Request, maxRedirects+1)); err == nil {
		t.Fatal("accepted a redirect chain over the limit")
	}
}

func TestResolveURLSizeLimit(t *testing.T) {
	data := pngBytes(t)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "image/png")
		w.Write(data)
	}))
	defer srv.Close()
	p := Policy{Client: srv.Client(), MaxImageBytes: int64(len(data) - 1)}
	_, err := Resolve(&contracts.ImageSource{Type: "url", URL: srv.URL}, p)
	if err == nil || !strings.Contains(err.Error(), "exceeds") {
		t.Fatalf("got %v", err)
	}
}

func TestResolveRejects(t *testing.T) {
	data := pngBytes(t)
	cases := []struct {
		name string
		src  *contracts.ImageSource
		want string
	}{
		{"nil", nil, "source is required"},
		{"empty base64", &contracts.ImageSource{Type: "base64", MediaType: "image/png"}, "image data is required"},
		{"webp", &contracts.ImageSource{Type: "base64", MediaType: "image/webp", Data: base64.StdEncoding.EncodeToString(data)}, "webp"},
		{"wrong magic", &contracts.ImageSource{Type: "base64", MediaType: "image/png", Data: base64.StdEncoding.EncodeToString([]byte("not an image"))}, "unsupported image data"},
		{"type mismatch", &contracts.ImageSource{Type: "base64", MediaType: "image/jpeg", Data: base64.StdEncoding.EncodeToString(data)}, "image data is image/png"},
		{"bad base64", &contracts.ImageSource{Type: "base64", MediaType: "image/png", Data: "!!!"}, "base64"},
		{"scheme", &contracts.ImageSource{Type: "url", URL: "file:///etc/passwd"}, "http or https"},
		{"unknown", &contracts.ImageSource{Type: "wat"}, "unsupported image source type"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, err := Resolve(c.src, DefaultPolicy())
			if err == nil || !strings.Contains(err.Error(), c.want) {
				t.Fatalf("got %v, want %q", err, c.want)
			}
		})
	}
}

func TestResolveSizeLimit(t *testing.T) {
	data := pngBytes(t)
	p := Policy{MaxImages: 4, MaxImageBytes: int64(len(data) - 1)}
	_, err := Resolve(&contracts.ImageSource{Type: "base64", MediaType: "image/png", Data: base64.StdEncoding.EncodeToString(data)}, p)
	if err == nil || !strings.Contains(err.Error(), "exceeds") {
		t.Fatalf("got %v", err)
	}
	if _, _, err := ParseDataURI("data:image/png;base64,"+base64.StdEncoding.EncodeToString(data), p); err == nil {
		t.Fatal("data URI bypassed the decoded size limit")
	}
}

func TestCheckPlacementAndLimits(t *testing.T) {
	data := base64.StdEncoding.EncodeToString(pngBytes(t))
	img := contracts.Block{Type: contracts.BlockImage, Source: &contracts.ImageSource{Type: "base64", MediaType: "image/png", Data: data}}
	ok := []contracts.Message{{Role: "user", Blocks: []contracts.Block{{Type: contracts.BlockText, Text: "hi"}, img}}}
	if stats, err := Check(ok, DefaultPolicy()); err != nil || stats.Images != 1 || stats.TextBytes != 2 {
		t.Fatalf("%+v %v", stats, err)
	}
	if !HasImages(ok) {
		t.Fatal("HasImages missed an image")
	}
	// Assistant and system messages cannot carry images.
	for _, role := range []string{"assistant", "system"} {
		if _, err := Check([]contracts.Message{{Role: role, Blocks: []contracts.Block{img}}}, DefaultPolicy()); err == nil || !strings.Contains(err.Error(), "user messages") {
			t.Fatalf("%s: %v", role, err)
		}
	}
	// Too many images.
	many := []contracts.Message{{Role: "user", Blocks: []contracts.Block{img, img, img, img, img}}}
	if _, err := Check(many, DefaultPolicy()); err == nil || !strings.Contains(err.Error(), "at most") {
		t.Fatalf("got %v", err)
	}
	// A remote URL is shape-checked, not fetched.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { t.Error("Check fetched a URL") }))
	defer srv.Close()
	remote := []contracts.Message{{Role: "user", Blocks: []contracts.Block{{Type: contracts.BlockImage, Source: &contracts.ImageSource{Type: "url", URL: srv.URL}}}}}
	if _, err := Check(remote, DefaultPolicy()); err != nil {
		t.Fatal(err)
	}
}

func TestCheckTextOnly(t *testing.T) {
	stats, err := Check([]contracts.Message{{Role: "user", Content: "hello"}}, DefaultPolicy())
	if err != nil || stats.Images != 0 || stats.TextBytes != 5 || HasImages(nil) {
		t.Fatalf("%+v %v", stats, err)
	}
}
