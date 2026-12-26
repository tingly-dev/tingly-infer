package main

import (
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer"
	"go.yaml.in/yaml/v3"
)

const service = `apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata:
  name: local
  labels: {env: test}
spec:
  server: {port: 18200, timeout: 2m}
  runtime: {library: ./lib, offloadLayers: -1, batch: false, defaultMaxTokens: 1024, contextOverflow: truncate, kvType: q8_0}
  resources: {maxLoaded: 1}
  routing: {cacheWeight: 3, pinWeight: 1}
  models:
    - id: large
      path: large.gguf
      kvType: q4_0
      adapters:
        - name: tone
          path: adapters/tone.gguf
          sha256: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
      lifecycle: {keepAlive: 3m, preload: true}
      placement:
        devices: [CUDA0, CUDA1]
        split: [3, 2]
        splitMode: row
    - id: small
      path: small.gguf
      placement: {layers: 0}
    - id: pool
      path: small.gguf
      replicas: {count: 2}
    - id: mixed
      path: small.gguf
      placement: {devices: [CUDA0]}
      replicas:
        placements:
          - {}
          - devices: [CUDA1]
          - layers: 0
`

func configFlags() *flag.FlagSet {
	fs := flag.NewFlagSet("test", flag.ContinueOnError)
	kv := new(infer.KVType)
	// Register every flag readServiceConfig may set, so a fixture can use any
	// spec.runtime field without each test adding flags ad hoc.
	fs.Int("port", 0, "")
	fs.Duration("timeout", 0, "")
	fs.Duration("drain-timeout", 0, "")
	fs.Bool("observe", false, "")
	fs.Int("request-ring", 0, "")
	fs.String("lib", "", "")
	fs.String("digest-cache-file", "", "")
	fs.Bool("pinned-only", false, "")
	fs.Int("context", 0, "")
	fs.Int("default-max-tokens", 0, "")
	fs.String("context-overflow", "", "")
	fs.Int("parallel", 0, "")
	fs.Int("queue", 0, "")
	fs.Duration("queue-timeout", 0, "")
	fs.Bool("batch", true, "")
	fs.Int("batch-tokens", 0, "")
	fs.Int("sessions", 0, "")
	fs.Duration("session-ttl", 0, "")
	fs.Int("offload-layers", 0, "")
	fs.Var(kvTypeValue{kv}, "kv-type", "")
	fs.String("isolation", "", "")
	fs.Duration("worker-hang-timeout", 0, "")
	fs.Int("max-loaded", 0, "")
	fs.Duration("reload-wait", 0, "")
	fs.Bool("reload-in-place", false, "")
	fs.Int("route-cache-weight", 0, "")
	fs.Int("route-pin-weight", 0, "")
	fs.Uint64("device-mib", 0, "")
	fs.Uint64("device-context-mib", 0, "")
	fs.String("device-limits", "", "")
	mp := infer.DefaultMemoryPressurePolicy()
	fs.String("memory-pressure", "on", "")
	fs.Float64("memory-pressure-low", mp.LowPercent, "")
	fs.Float64("memory-pressure-high", mp.HighPercent, "")
	fs.Float64("memory-pressure-critical", mp.CriticalPercent, "")
	fs.Duration("memory-pressure-interval", mp.Interval, "")
	fs.Duration("memory-pressure-cooldown", mp.Cooldown, "")
	return fs
}

func TestConfig(t *testing.T) {
	fs := configFlags()
	if err := fs.Parse([]string{"-port", "18100", "-max-loaded", "0"}); err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	path := filepath.Join(dir, "service.yaml")
	if err := os.WriteFile(path, []byte(service), 0600); err != nil {
		t.Fatal(err)
	}
	entries, err := readConfig(path, fs)
	if err != nil {
		t.Fatal(err)
	}
	for k, want := range map[string]string{"port": "18100", "max-loaded": "0", "lib": filepath.Join(dir, "lib"), "offload-layers": "-1", "timeout": "2m0s", "batch": "false", "default-max-tokens": "1024", "context-overflow": "truncate", "route-cache-weight": "3", "route-pin-weight": "1", "kv-type": "q8_0"} {
		if got := fs.Lookup(k).Value.String(); got != want {
			t.Errorf("%s = %s, want %s", k, got, want)
		}
	}
	configs, err := resolveModels(path, entries, infer.CPUOptions{OffloadLayers: -1}, true)
	if err != nil || len(configs) != 4 {
		t.Fatal(configs, err)
	}
	big, small, pool, mixed := configs[0], configs[1], configs[2], configs[3]
	if big.ID != "large" || big.Path != filepath.Join(dir, "large.gguf") || !big.Preload || big.KeepAlive != 3*time.Minute || big.Options.Devices != "CUDA0,CUDA1" || big.Options.Split != "3,2" || big.Options.SplitMode != "row" || !big.PinnedOnly || small.Options.OffloadLayers != 0 || big.Replicas != nil || big.Options.KVType != infer.KVTypeQ4_0 {
		t.Fatal(configs)
	}
	if len(big.Options.Adapters) != 1 || big.Options.Adapters[0].Name != "tone" || big.Options.Adapters[0].Path != filepath.Join(dir, "adapters", "tone.gguf") || len(small.Options.Adapters) != 0 {
		t.Fatalf("adapters: %+v", big.Options.Adapters)
	}
	// Count alone gives automatically placed replicas: no device anywhere.
	if len(pool.Replicas) != 2 || pool.Options.Devices != "" || pool.Replicas[0].Devices != "" || *pool.Replicas[1].OffloadLayers != -1 {
		t.Fatal(pool)
	}
	r := mixed.Replicas
	if len(r) != 3 || r[0].Devices != "CUDA0" || r[1].Devices != "CUDA1" || r[2].Devices != "" || *r[2].OffloadLayers != 0 || *r[1].OffloadLayers != -1 {
		t.Fatal(r)
	}
}

func TestModelRuntimeConfig(t *testing.T) {
	body := `apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata: {name: mixed}
spec:
  runtime: {library: none, context: 2048, parallel: 2, sessions: 2, kvType: q8_0, batchTokens: 256}
  models:
    - id: chat
      path: chat.gguf
      runtime:
        prefixSlots: 1
        kvOffloadMiB: 64
        kvOffloadDiskMiB: 128
        kvOffloadDir: /var/tmp/kv
        batch: true
    - id: embed
      path: embed.gguf
      runtime:
        sessions: 0
        sessionTTL: 0s
        kvType: f16
        parallel: 4
        batch: false
        batchTokens: 512
    - id: disk
      path: disk.gguf
      runtime:
        kvOffloadDiskMiB: 32
        kvOffloadDir: /var/tmp/kv2
    - id: bare
      path: bare.gguf
`
	dir := t.TempDir()
	path := filepath.Join(dir, "service.yaml")
	if err := os.WriteFile(path, []byte(body), 0600); err != nil {
		t.Fatal(err)
	}
	entries, err := readConfig(path, configFlags())
	if err != nil {
		t.Fatal(err)
	}
	configs, err := resolveModels(path, entries, infer.CPUOptions{Context: 2048, Parallel: 2, Sessions: 2, KVType: infer.KVTypeQ8_0, BatchTokens: 256}, false)
	if err != nil {
		t.Fatal(err)
	}
	chat, embed, disk, bare := configs[0].Options, configs[1].Options, configs[2].Options, configs[3].Options
	if chat.Sessions != 2 || chat.Parallel != 2 || chat.PrefixSlots != 1 || chat.OffloadMiB != 64 ||
		chat.OffloadDiskMiB != 128 || chat.OffloadDir != "/var/tmp/kv" || chat.KVType != infer.KVTypeQ8_0 || !chat.Batch {
		t.Fatalf("chat options: %+v", chat)
	}
	if embed.Sessions != 0 || embed.SessionTTL != 0 || embed.Parallel != 4 || embed.BatchTokens != 512 || embed.Batch ||
		embed.KVType != infer.KVTypeF16 || embed.PrefixSlots != 0 || embed.OffloadMiB != 0 {
		t.Fatalf("embed overrides: %+v", embed)
	}
	// A disk override may rely on the inherited host budget; pairing is
	// validated on the layered values, not within the block.
	if disk.OffloadMiB != 0 || disk.OffloadDiskMiB != 32 || disk.OffloadDir != "/var/tmp/kv2" {
		t.Fatalf("disk override: %+v", disk)
	}
	// An omitted runtime block keeps the service default.
	if bare.Sessions != 2 || bare.Parallel != 2 || bare.KVType != infer.KVTypeQ8_0 || bare.BatchTokens != 256 {
		t.Fatalf("inherited options: %+v", bare)
	}
}

func TestInvalidModelRuntime(t *testing.T) {
	base := `apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata: {name: mixed}
spec:
  models:
    - id: bad
      path: bad.gguf
      runtime: {%s}
`
	for _, tc := range []struct{ name, runtime string }{
		{"sessions", "sessions: 9"},
		{"sessions-negative", "sessions: -1"},
		{"prefix-slots", "prefixSlots: 9"},
		{"parallel", "parallel: 0"},
		{"batch-tokens", "batchTokens: 9000"},
		{"session-ttl", "sessionTTL: later"},
		{"kv-type", "kvType: q4_k"},
		{"offload-negative", "kvOffloadMiB: -1"},
		{"relative-dir", "kvOffloadMiB: 64, kvOffloadDiskMiB: 64, kvOffloadDir: relative"},
		{"unknown", "sesssions: 1"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "service.yaml")
			if err := os.WriteFile(path, []byte(fmt.Sprintf(base, tc.runtime)), 0600); err != nil {
				t.Fatal(err)
			}
			if _, err := readConfig(path, configFlags()); err == nil {
				t.Fatalf("accepted runtime %s", tc.runtime)
			}
		})
	}
	image := `apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata: {name: images}
spec:
  models:
    - id: sd
      image: {diffusion: d.gguf, textEncoder: t.gguf, vae: v.safetensors, library: ./lib}
      runtime: {sessions: 1}
`
	path := filepath.Join(t.TempDir(), "service.yaml")
	if err := os.WriteFile(path, []byte(image), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := readConfig(path, configFlags()); err == nil {
		t.Fatal("accepted runtime on an image model")
	}

	// Two spellings of the KV type in one entry are ambiguous.
	conflict := `apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata: {name: conflict}
spec:
  models:
    - id: bad
      path: bad.gguf
      kvType: q4_0
      runtime: {kvType: f16}
`
	if err := os.WriteFile(path, []byte(conflict), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := readConfig(path, configFlags()); err == nil {
		t.Fatal("accepted kvType and runtime.kvType together")
	}
}

// The JSON catalog uses the same override shape, including string durations.
func TestJSONModelRuntime(t *testing.T) {
	path := filepath.Join(t.TempDir(), "models.json")
	body := `[{"id":"q","path":"q.gguf","runtime":{"sessions":1,"session_ttl":"30s","parallel":2}}]`
	if err := os.WriteFile(path, []byte(body), 0600); err != nil {
		t.Fatal(err)
	}
	configs, err := readModels(path, infer.CPUOptions{Context: 512}, false)
	if err != nil {
		t.Fatal(err)
	}
	if len(configs) != 1 || configs[0].Options.Sessions != 1 || configs[0].Options.SessionTTL != 30*time.Second || configs[0].Options.Parallel != 2 {
		t.Fatalf("json runtime override: %+v", configs)
	}
}

func TestDrainConfig(t *testing.T) {
	path := filepath.Join(t.TempDir(), "service.yaml")
	for _, good := range []string{"5s", "0s"} {
		body := strings.Replace(service, "server: {port: 18200, timeout: 2m}", "server: {port: 18200, timeout: 2m, drainTimeout: "+good+"}", 1)
		if err := os.WriteFile(path, []byte(body), 0600); err != nil {
			t.Fatal(err)
		}
		fs := configFlags()
		if _, err := readConfig(path, fs); err != nil {
			t.Fatalf("drainTimeout %s: %v", good, err)
		}
		if got := fs.Lookup("drain-timeout").Value.String(); got != good {
			t.Fatalf("drain-timeout = %s, want %s", got, good)
		}
	}
	for _, bad := range []string{"-1s", "2h"} {
		body := strings.Replace(service, "server: {port: 18200, timeout: 2m}", "server: {port: 18200, timeout: 2m, drainTimeout: "+bad+"}", 1)
		if err := os.WriteFile(path, []byte(body), 0600); err != nil {
			t.Fatal(err)
		}
		if _, err := readConfig(path, configFlags()); err == nil {
			t.Fatalf("accepted drainTimeout %s", bad)
		}
	}
}

func TestInvalidConfig(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.yaml")
	for _, pair := range [][2]string{
		{"v1alpha1", "v2"}, {"InferenceService", "Pod"}, {"name: local", "name: ''"}, {"port: 18200", "port: 90000"}, {"timeout: 2m", "timeout: later"},
		{"batch: false", "batch: false, batch: true"}, {"preload: true", "preLoad: true"}, {"keepAlive: 3m", "keepAlive: -1s"}, {"preload: true", "persistent: true"},
		{"CUDA0, CUDA1", "CUDA0, CUDA0"}, {"[3, 2]", "[1]"}, {"splitMode: row", "splitMode: columns"}, {"{layers: 0}", "{devices: [CUDA0], splitMode: tensor}"}, {"{layers: 0}", "{devices: [CUDA0], splitMode: row}"},
		{"{count: 2}", "{count: 0}"}, {"{count: 2}", "{count: 17}"}, {"placements:", "count: 2\n        placements:"}, {"- devices: [CUDA1]", "- devices: []"}, {"{count: 2}", "{count: 2, extra: 1}"}, {"{count: 2}", "{placements: []}"}, {"[3, 2]", "[0, 1]"}, {"[3, 2]", "[.nan, 2]"}, {"layers: 0}", "layers: 0}\n---\n{}"},
		{"cacheWeight: 3", "cacheWeight: -1"}, {"pinWeight: 1", "pinWeight: -1"}, {"kvType: q4_0", "kvType: q4_k"},
		{"path: adapters/tone.gguf", "path: ''"}, {"sha256: aaaa", "digest: aaaa"}, {"name: tone", "name: tone\n          bogus: 1"}, {"sha256: aaaa", "sha256: xyz"},
		{"port: 18200", "port: 18200, requestRing: -1"},
	} {
		body := strings.Replace(service, pair[0], pair[1], 1)
		if err := os.WriteFile(path, []byte(body), 0600); err != nil {
			t.Fatal(err)
		}
		if _, err := readConfig(path, configFlags()); err == nil {
			t.Errorf("accepted %v", pair)
		}
	}
}

func TestMemoryPressureConfig(t *testing.T) {
	write := func(body string) string {
		path := filepath.Join(t.TempDir(), "service.yaml")
		if err := os.WriteFile(path, []byte(body), 0600); err != nil {
			t.Fatal(err)
		}
		return path
	}
	const header = "apiVersion: infer.tingly.dev/v1alpha1\nkind: InferenceService\nmetadata: {name: p}\nspec:\n"
	const model = "  models:\n    - {id: m, path: m.gguf}\n"
	// Mapping thresholds reach the matching flags.
	fs := configFlags()
	path := write(header + "  runtime:\n    memoryPressure:\n      lowPercent: 12\n      highPercent: 25\n      criticalPercent: 6\n      interval: 2s\n      cooldown: 45s\n" + model)
	if _, err := readConfig(path, fs); err != nil {
		t.Fatal(err)
	}
	for name, want := range map[string]string{
		"memory-pressure": "on", "memory-pressure-low": "12", "memory-pressure-high": "25",
		"memory-pressure-critical": "6", "memory-pressure-interval": "2s", "memory-pressure-cooldown": "45s",
	} {
		if got := fs.Lookup(name).Value.String(); got != want {
			t.Errorf("%s = %q, want %q", name, got, want)
		}
	}
	// Scalar off disables monitoring regardless of thresholds.
	fs = configFlags()
	if _, err := readConfig(write(header+"  runtime: {memoryPressure: off}\n"+model), fs); err != nil {
		t.Fatal(err)
	}
	if got := fs.Lookup("memory-pressure").Value.String(); got != "off" {
		t.Fatalf("mode = %q", got)
	}
	// Explicit command-line flags still win over the file.
	fs = configFlags()
	if err := fs.Parse([]string{"-memory-pressure-low", "15"}); err != nil {
		t.Fatal(err)
	}
	if _, err := readConfig(write(header+"  runtime: {memoryPressure: {lowPercent: 12}}\n"+model), fs); err != nil {
		t.Fatal(err)
	}
	if got := fs.Lookup("memory-pressure-low").Value.String(); got != "15" {
		t.Fatalf("explicit flag overwritten: %q", got)
	}
	for _, bad := range []string{
		"  runtime: {memoryPressure: sometimes}\n",
		"  runtime: {memoryPressure: {lowPercent: 20, highPercent: 10}}\n",
		"  runtime: {memoryPressure: {lowPercent: -1}}\n",
		"  runtime: {memoryPressure: {criticalPercent: 10}}\n",
		"  runtime: {memoryPressure: {interval: 0s}}\n",
		"  runtime: {memoryPressure: {cooldown: -1s}}\n",
		"  runtime: {memoryPressure: {low: 5}}\n",
		"  runtime: {memoryPressure: {lowPercent: 5, lowPercent: 6}}\n",
	} {
		if _, err := readConfig(write(header+bad+model), configFlags()); err == nil {
			t.Errorf("accepted %q", bad)
		}
	}
	// The policy builder reports bad modes and accepts off.
	svc := &serviceSettings{memoryPressure: "off"}
	if p, err := svc.pressurePolicy(); err != nil || p.Enabled {
		t.Fatalf("off: %+v %v", p, err)
	}
	svc = &serviceSettings{memoryPressure: "off", pressureLow: math.NaN()}
	if _, err := svc.pressurePolicy(); err == nil {
		t.Fatal("accepted non-finite threshold with off")
	}
	fs = configFlags()
	if err := fs.Set("memory-pressure", "off"); err != nil {
		t.Fatal(err)
	}
	if err := fs.Set("memory-pressure-low", "NaN"); err != nil {
		t.Fatal(err)
	}
	if err := validateMemoryPressureFlags(fs); err == nil {
		t.Fatal("accepted non-finite flag with off")
	}
	svc = &serviceSettings{memoryPressure: "bogus"}
	if _, err := svc.pressurePolicy(); err == nil {
		t.Fatal("accepted bogus mode")
	}
	svc = &serviceSettings{memoryPressure: "on", pressureLow: 10, pressureHigh: 20, pressureCritical: 5, pressureInterval: time.Second, pressureCooldown: time.Second}
	if p, err := svc.pressurePolicy(); err != nil || !p.Enabled || p.LowPercent != 10 {
		t.Fatalf("on: %+v %v", p, err)
	}
}

func TestServiceExamples(t *testing.T) {
	for _, file := range []string{"local.yaml", "multi-gpu.yaml", "replicas.yaml", "mixed.yaml"} {
		fs := configFlags()
		path := filepath.Join("..", "..", "config", file)
		entries, err := readConfig(path, fs)
		if err != nil {
			t.Fatal(file, err)
		}
		if _, err := resolveModels(path, entries, infer.CPUOptions{OffloadLayers: -1}, false); err != nil {
			t.Fatal(file, err)
		}
	}
}

func TestIsolationConfig(t *testing.T) {
	body := `apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata: {name: local}
spec:
  runtime: {isolation: worker, workerHangTimeout: 30s}
  models:
    - {id: isolated, path: a.gguf}
    - {id: local, path: b.gguf, isolation: inProcess}
`
	path := filepath.Join(t.TempDir(), "service.yaml")
	if err := os.WriteFile(path, []byte(body), 0600); err != nil {
		t.Fatal(err)
	}
	fs := configFlags()
	entries, err := readConfig(path, fs)
	if err != nil {
		t.Fatal(err)
	}
	hang, err := time.ParseDuration(fs.Lookup("worker-hang-timeout").Value.String())
	if err != nil {
		t.Fatal(err)
	}
	base := infer.CPUOptions{}
	if base.Isolation, err = isolation(fs.Lookup("isolation").Value.String(), hang); err != nil || base.Isolation == nil || base.Isolation.HangTimeout != 30*time.Second {
		t.Fatal(base.Isolation, err)
	}
	configs, err := resolveModels(path, entries, base, false)
	if err != nil || configs[0].Options.Isolation == nil || configs[0].Options.Isolation.HangTimeout != 30*time.Second || configs[1].Options.Isolation != nil {
		t.Fatal(configs, err)
	}
	for _, bad := range []string{"isolation: worker,", "isolation: sandbox,"} {
		if err := os.WriteFile(path, []byte(strings.Replace(body, "isolation: inProcess", strings.TrimSuffix(bad, ","), 1)+"\n"), 0600); err != nil {
			t.Fatal(err)
		}
		_, err := readConfig(path, configFlags())
		if (err == nil) != (bad == "isolation: worker,") {
			t.Errorf("%s: %v", bad, err)
		}
	}
	if _, err := isolation("in-process", time.Second); err == nil {
		t.Error("hang timeout accepted without workers")
	}
}

// An image model may opt into a supervised worker, and the resolved catalog
// is accepted by the Manager. Loading would need the native library; the
// constructor only validates the configuration.
func TestImageIsolationConfig(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{"sd.gguf", "vae.safetensors"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(name), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	body := `apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata: {name: images}
spec:
  models:
    - id: sd-turbo
      isolation: worker
      image:
        diffusion: ./sd.gguf
        vae: ./vae.safetensors
        library: ./sdlib
        defaults: {steps: 1, width: 256, height: 256, cfg: 1}
`
	path := filepath.Join(dir, "service.yaml")
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	entries, err := readConfig(path, configFlags())
	if err != nil {
		t.Fatal(err)
	}
	configs, err := resolveModels(path, entries, infer.CPUOptions{}, false)
	if err != nil {
		t.Fatal(err)
	}
	if len(configs) != 1 || configs[0].Options.Isolation == nil {
		t.Fatalf("isolation not applied: %+v", configs)
	}
	m, err := infer.NewManager(configs, 0)
	if err != nil {
		t.Fatalf("manager rejected an isolated image model: %v", err)
	}
	m.Close()
}

func TestSpeechModelConfig(t *testing.T) {
	body := `apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata: {name: speech}
spec:
  models:
    - id: whisper-small
      lifecycle: {keepAlive: 2m}
      isolation: worker
      speech:
        path: ./ggml-small.bin
        library: ./whisperlib
        threads: 4
        language: en
        beamSize: 2
        maxBytes: 1048576
        maxSeconds: 60
`
	dir := t.TempDir()
	path := filepath.Join(dir, "service.yaml")
	if err := os.WriteFile(path, []byte(body), 0600); err != nil {
		t.Fatal(err)
	}
	entries, err := readConfig(path, configFlags())
	if err != nil {
		t.Fatal(err)
	}
	if entries[0].Speech == nil || entries[0].Path != "" || entries[0].Image != nil {
		t.Fatalf("entry %+v", entries[0])
	}
	configs, err := resolveModels(path, entries, infer.CPUOptions{}, false)
	if err != nil {
		t.Fatal(err)
	}
	sp := configs[0].Speech
	if sp == nil || sp.Path != filepath.Join(dir, "ggml-small.bin") || sp.Library != filepath.Join(dir, "whisperlib") {
		t.Fatalf("speech config %+v", sp)
	}
	if sp.Threads != 4 || sp.Language != "en" || sp.BeamSize != 2 || sp.MaxBytes != 1048576 || sp.MaxSeconds != 60 {
		t.Fatalf("speech fields %+v", sp)
	}
	if configs[0].KeepAlive != 2*time.Minute || configs[0].Options.Isolation == nil {
		t.Fatalf("lifecycle %+v", configs[0])
	}
	// A speech block cannot be combined with a text path or an image block.
	bad := strings.Replace(body, "id: whisper-small", "id: whisper-small\n      path: model.gguf", 1)
	if err := os.WriteFile(path, []byte(bad), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := readConfig(path, configFlags()); err == nil {
		t.Fatal("accepted path alongside a speech block")
	}
	bad = strings.Replace(body, "speech:\n        path: ./ggml-small.bin", "image:\n        diffusion: ./sd.gguf", 1)
	if err := os.WriteFile(path, []byte(bad), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := readConfig(path, configFlags()); err == nil {
		t.Fatal("accepted an image block as speech")
	}
	// whisper runs on the CPU in a worker; a llama.cpp placement is rejected.
	bad = strings.Replace(body, "isolation: worker", "isolation: worker\n      placement: {layers: 2}", 1)
	if err := os.WriteFile(path, []byte(bad), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := resolveModels(path, mustEntries(t, path), infer.CPUOptions{}, false); err == nil {
		t.Fatal("accepted a placement on a speech model")
	}
}

func mustEntries(t *testing.T, path string) []registration {
	t.Helper()
	entries, err := readConfig(path, configFlags())
	if err != nil {
		t.Fatal(err)
	}
	return entries
}

func TestImageModelConfig(t *testing.T) {
	body := `apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata: {name: images}
spec:
  models:
    - id: sd-turbo
      lifecycle: {keepAlive: 1m}
      image:
        diffusion: ./sd.gguf
        vae: ./vae.safetensors
        library: ./sdlib
        threads: 4
        defaults: {steps: 1, width: 256, height: 256, cfg: 1, maxCount: 2}
        extra: {model_args: "qwen_image_zero_cond_t=true"}
`
	dir := t.TempDir()
	path := filepath.Join(dir, "service.yaml")
	if err := os.WriteFile(path, []byte(body), 0600); err != nil {
		t.Fatal(err)
	}
	entries, err := readConfig(path, configFlags())
	if err != nil {
		t.Fatal(err)
	}
	if entries[0].Image == nil || entries[0].Path != "" {
		t.Fatalf("entry %+v", entries[0])
	}
	configs, err := resolveModels(path, entries, infer.CPUOptions{}, false)
	if err != nil {
		t.Fatal(err)
	}
	img := configs[0].Image
	if img == nil || img.Diffusion != filepath.Join(dir, "sd.gguf") || img.VAE != filepath.Join(dir, "vae.safetensors") ||
		img.Library != filepath.Join(dir, "sdlib") || img.Threads != 4 {
		t.Fatalf("image config %+v", img)
	}
	if img.Defaults.Steps != 1 || img.Defaults.Width != 256 || img.Defaults.CFG != 1 || img.Defaults.MaxCount != 2 ||
		img.Extra["model_args"] != "qwen_image_zero_cond_t=true" {
		t.Fatalf("defaults %+v", img.Defaults)
	}
	if configs[0].KeepAlive != time.Minute {
		t.Fatalf("keep alive %v", configs[0].KeepAlive)
	}
	// Setting both a text path and an image block is rejected.
	bad := strings.Replace(body, "id: sd-turbo", "id: sd-turbo\n      kvType: q8_0", 1)
	if err := os.WriteFile(path, []byte(bad), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := readConfig(path, configFlags()); err == nil {
		t.Fatal("accepted kvType on an image model")
	}
	bad = strings.Replace(body, "id: sd-turbo", "id: sd-turbo\n      path: sd.gguf", 1)
	if err := os.WriteFile(path, []byte(bad), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := readConfig(path, configFlags()); err == nil {
		t.Fatal("path and image accepted together")
	}
}

// TestDigestCacheFileConfig resolves spec.runtime.digestCacheFile relative to
// the service file, like every other configured path.
func TestDigestCacheFileConfig(t *testing.T) {
	body := strings.Replace(service, "kvType: q8_0", "kvType: q8_0, digestCacheFile: ./cache/digests.json", 1)
	dir := t.TempDir()
	path := filepath.Join(dir, "service.yaml")
	if err := os.WriteFile(path, []byte(body), 0600); err != nil {
		t.Fatal(err)
	}
	fs := configFlags()
	if _, err := readConfig(path, fs); err != nil {
		t.Fatal(err)
	}
	if got, want := fs.Lookup("digest-cache-file").Value.String(), filepath.Join(dir, "cache", "digests.json"); got != want {
		t.Fatalf("digest-cache-file = %q, want %q", got, want)
	}
}

func TestRequestRingConfig(t *testing.T) {
	body := strings.Replace(service, "port: 18200", "port: 18200, requestRing: 64", 1)
	path := filepath.Join(t.TempDir(), "service.yaml")
	if err := os.WriteFile(path, []byte(body), 0600); err != nil {
		t.Fatal(err)
	}
	fs := configFlags()
	if _, err := readConfig(path, fs); err != nil {
		t.Fatal(err)
	}
	if got := fs.Lookup("request-ring").Value.String(); got != "64" {
		t.Fatalf("request-ring = %s", got)
	}
}

// findConfigFlag proves validate, plan, deploy, pull and reload accept every
// key readServiceConfig may set; the standalone FlagSets use defineServiceFlags.
func TestServiceFlagsAcceptConfig(t *testing.T) {
	fs := flag.NewFlagSet("svc", flag.ContinueOnError)
	var opts infer.CPUOptions
	defineServiceFlags(fs, &opts)
	if fs.Lookup("context-overflow") == nil {
		t.Fatal("defineServiceFlags does not register -context-overflow")
	}
	if err := fs.Set("context-overflow", infer.OverflowTruncate); err != nil || opts.Policy.ContextOverflow != infer.OverflowTruncate {
		t.Fatalf("%v %+v", err, opts.Policy)
	}
}

func TestPlacementSplitModes(t *testing.T) {
	for _, mode := range []string{"layer", "row", "tensor", "auto"} {
		m := mode
		r, err := placementEntry{Devices: []string{"CUDA0", "CUDA1"}, SplitMode: &m}.override()
		if err != nil || r.Mode == nil || *r.Mode != mode {
			t.Fatalf("%s: %v", mode, err)
		}
	}
	auto := "auto"
	if _, err := (placementEntry{Devices: []string{"CUDA0"}, SplitMode: &auto}).override(); err != nil {
		t.Fatal("auto on one device resolves to no split", err)
	}
}

func TestPlacementTensorRules(t *testing.T) {
	var e placementEntry
	if err := yaml.Unmarshal([]byte("cpuExperts: -1\ntensorOverrides:\n  - {pattern: 'blk\\.[0-3]\\.ffn_.*_exps', device: CUDA1}\n"), &e); err != nil {
		t.Fatal(err)
	}
	r, err := e.override()
	if err != nil || *r.CPUExperts != -1 || len(r.TensorOverrides) != 1 || r.TensorOverrides[0].Device != "CUDA1" {
		t.Fatal(r, err)
	}
	var o infer.CPUOptions
	r.apply(&o)
	if o.CPUExperts != -1 || len(o.TensorOverrides) != 1 {
		t.Fatal(o.CPUExperts, o.TensorOverrides)
	}
	bad := -2
	if _, err := (placementEntry{CPUExperts: &bad}).override(); err == nil {
		t.Fatal("cpuExperts -2 accepted")
	}
	if _, err := (placementEntry{TensorOverrides: []infer.TensorOverride{{Pattern: "(", Device: "CPU"}}}).override(); err == nil {
		t.Fatal("bad regex accepted")
	}
}
