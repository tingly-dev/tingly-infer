"""Export mlx-lm forward-step graphs (.mlxfn) without downloading weights.

Conversion time only (see README.md); Infer never runs Python. For each model
(an HF repo id or a local directory) the exporter:

1. resolves config.json and the safetensors *headers* (names, dtypes, shapes),
   from the local HF cache when present, otherwise over HTTPS with Range
   requests (a few KB per shard), or from config.json alone (--source config);
2. builds the mlx-lm model with placeholder arrays of those shapes through
   mlx-lm's own load_model (same class lookup, sanitize and quantization);
3. derives the graph key (architecture, model args, quantization, parameter
   signature, cache kind, MLX version, device, exporter format);
4. traces one fixed-shape step per KV capacity bucket (decode L=1 plus one
   prefill chunk length in the same file) with weights as keyword inputs, so
   a graph never contains weights, and writes graphs/<key>-cap<CAP>-c<L>.mlxfn;
5. records keys, buckets, digests and the source models in manifest.json.

Models with the same key share one graph; graphs already in the manifest (and
on disk with a matching digest) are skipped.

    python -I mlxexport.py --out OUT [--cap 4096 ...] [--chunk 128] \
        [--source header|config] [--device cpu|gpu] [--dry-run] MODEL... [--list FILE]
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib
import importlib.util
import json
import os
import struct
import sys
import tempfile
import time
import types
import urllib.error
import urllib.request
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
from tqdm import tqdm

FORMAT = 1  # bump when the step signature or manifest layout changes
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


# ---------------------------------------------------------------- mlx-lm ----
def _unavailable(*_a, **_k):
    raise RuntimeError("not available in the export environment")


def import_mlx_lm():
    """Import mlx_lm.utils without transformers / huggingface_hub.

    mlx_lm/__init__.py pulls in generation and tokenizers (transformers). The
    exporter only needs the model classes and load_model, so it registers the
    package without running __init__ and stubs the two imports utils makes at
    module level when the real packages are not installed.
    """
    if "mlx_lm" not in sys.modules:
        spec = importlib.util.find_spec("mlx_lm")
        if spec is None:
            sys.exit("mlx-lm is not installed (see script/mlxexport/requirements.lock)")
        pkg = types.ModuleType("mlx_lm")
        pkg.__path__ = list(spec.submodule_search_locations)
        pkg.__file__ = spec.origin
        sys.modules["mlx_lm"] = pkg
    for name, attrs in (
        ("huggingface_hub", {"snapshot_download": _unavailable}),
        ("mlx_lm.tokenizer_utils", {"TokenizerWrapper": object, "load": _unavailable}),
    ):
        try:
            importlib.import_module(name)
        except ImportError:
            stub = types.ModuleType(name)
            stub.__dict__.update(attrs)
            sys.modules[name] = stub
    utils = importlib.import_module("mlx_lm.utils")
    version = importlib.import_module("mlx_lm._version").__version__
    return utils, version


# ------------------------------------------------------------ resolution ----
ST_DTYPES = {
    "F64": mx.float64, "F32": mx.float32, "F16": mx.float16, "BF16": mx.bfloat16,
    "I64": mx.int64, "I32": mx.int32, "I16": mx.int16, "I8": mx.int8,
    "U64": mx.uint64, "U32": mx.uint32, "U16": mx.uint16, "U8": mx.uint8,
    "BOOL": mx.bool_,
}


def hf_cache_roots():
    roots = []
    if v := os.environ.get("HF_HUB_CACHE"):
        roots.append(Path(v))
    if v := os.environ.get("HF_HOME"):
        roots.append(Path(v) / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    return roots


def cached_snapshot(repo: str, revision: str):
    """Snapshot dir of repo in a local HF cache that has config.json, or None."""
    for root in hf_cache_roots():
        base = root / ("models--" + repo.replace("/", "--"))
        ref = base / "refs" / revision
        sha = ref.read_text().strip() if ref.is_file() else revision
        snap = base / "snapshots" / sha
        if (snap / "config.json").is_file():
            return snap, sha
    return None, None


def http_get(url: str, rng: tuple[int, int] | None = None):
    """GET url (bytes rng[0]..rng[1] inclusive). Never reads more than the
    range, even if a server ignores Range and sends the whole file."""
    req = urllib.request.Request(url, headers={"User-Agent": "mlxexport"})
    # Unredirected: the token stays on huggingface.co, never sent to the CDN.
    if tok := os.environ.get("HF_TOKEN"):
        req.add_unredirected_header("Authorization", f"Bearer {tok}")
    if rng:
        req.add_header("Range", f"bytes={rng[0]}-{rng[1]}")
    with urllib.request.urlopen(req, timeout=60) as r:
        if rng is None:
            return r.read(), r.headers
        want = rng[1] - rng[0] + 1
        if r.status != 206 and rng[0] != 0:
            raise RuntimeError(f"{url}: server ignored the Range request")
        body = r.read(want)
        if len(body) != want:
            raise RuntimeError(f"{url}: short read ({len(body)} of {want} bytes)")
        return body, r.headers


def header_from_bytes(read):
    """Parse a safetensors header; read(start, end) returns bytes [start, end]."""
    (n,) = struct.unpack("<Q", read(0, 7))
    if n > 100 << 20:
        raise ValueError(f"safetensors header too large: {n}")
    hdr = json.loads(read(8, 8 + n - 1))
    hdr.pop("__metadata__", None)
    return {k: (v["dtype"], v["shape"]) for k, v in hdr.items()}, 8 + n


def local_header(path: Path):
    with open(path, "rb") as f:
        def read(a, b):
            f.seek(a)
            return f.read(b - a + 1)
        return header_from_bytes(read)


class Source:
    """config.json plus per-shard tensor headers of one model."""

    def __init__(self, name, config, shards, revision, origin, fetched_bytes, path=None):
        self.name, self.config, self.shards, self.path = name, config, shards, path
        self.revision, self.origin, self.fetched_bytes = revision, origin, fetched_bytes


def shard_names(index: dict | None):
    if index is None:
        return ["model.safetensors"]
    return sorted(set(index["weight_map"].values()))


def resolve(spec: str, revision: str, want_headers: bool) -> Source:
    path = Path(spec)
    if path.is_dir():
        return resolve_dir(spec, path, "local", None, want_headers)
    snap, sha = cached_snapshot(spec, revision)
    if snap is not None:
        files = list(snap.glob("model*.safetensors"))
        if not want_headers or files:
            return resolve_dir(spec, snap, "hf-cache", sha, want_headers)
    return resolve_remote(spec, revision, want_headers)


def resolve_dir(name, path: Path, origin, revision, want_headers):
    config = json.loads((path / "config.json").read_text())
    shards = None
    if want_headers:
        files = sorted(path.glob("model*.safetensors"))
        if not files:
            raise FileNotFoundError(f"{path}: no model*.safetensors (use --source config)")
        shards = {f.name: local_header(f)[0] for f in files}
    return Source(name, config, shards, revision, origin, 0, path)


def resolve_remote(repo, revision, want_headers):
    # Pin the commit first so config and every shard header come from it.
    body, _ = http_get(f"{HF_ENDPOINT}/api/models/{repo}/revision/{revision}")
    sha = json.loads(body)["sha"]
    fetched = len(body)
    base = f"{HF_ENDPOINT}/{repo}/resolve/{sha}"
    body, _ = http_get(f"{base}/config.json")
    fetched += len(body)
    config = json.loads(body)
    shards = None
    if want_headers:
        try:
            body, _ = http_get(f"{base}/model.safetensors.index.json")
            fetched += len(body)
            index = json.loads(body)
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
            index = None
        shards = {}
        for name in shard_names(index):
            url = f"{base}/{name}"

            def read(a, b, url=url):
                return http_get(url, (a, b))[0]

            shards[name], n = header_from_bytes(read)
            fetched += n
    return Source(repo, config, shards, sha, "remote", fetched)


# -------------------------------------------------------------- building ----
class _HeaderMx:
    """Stands in for mlx.core inside mlx_lm.utils: load() returns placeholders
    with the header's shapes and dtypes instead of reading tensor data."""

    def __init__(self, shards):
        self.shards = shards

    def __getattr__(self, name):
        return getattr(mx, name)

    def load(self, path, *_a, **_k):
        return {k: placeholder(ST_DTYPES[dt], shape)
                for k, (dt, shape) in self.shards[os.path.basename(path)].items()}


def placeholder(dtype, shape):
    """A zero array of the given shape that allocates one element: the trace
    only needs shapes and dtypes, and broadcast_to keeps memory flat."""
    return mx.broadcast_to(mx.zeros((), dtype=dtype), shape)


def build_from_headers(utils, src: Source):
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "config.json").write_text(json.dumps(src.config))
        for name in src.shards:
            Path(tmp, name).touch()
        real = utils.mx
        utils.mx = _HeaderMx(src.shards)
        try:
            model, config = utils.load_model(Path(tmp), lazy=True, strict=True)
        finally:
            utils.mx = real
    return model, config


def _float_dtype(config, override=None):
    name = override or config.get("torch_dtype") or config.get("dtype") or "float16"
    return getattr(mx, name)


def build_from_config(utils, src: Source, dtype=None):
    """config.json only: rebuild what mlx_lm.convert would have saved. Exact
    for uniform quantization and per-layer overrides recorded in the config;
    the parameter signature in the manifest makes any mismatch visible."""
    config = dict(src.config)
    model_class, args_class = utils._get_classes(config=config)
    model = model_class(args_class.from_dict(config))
    dt = _float_dtype(config, dtype)
    model.update(tree_unflatten([(k, placeholder(dt, v.shape) if mx.issubdtype(v.dtype, mx.floating) else v)
                                 for k, v in tree_flatten(model.parameters())]))
    q = config.get("quantization")
    if q:
        gs = q["group_size"]
        pred = getattr(model, "quant_predicate", None)

        def class_predicate(p, m):
            if p in q:
                return q[p]
            if not hasattr(m, "to_quantized") or m.weight.shape[-1] % gs != 0:
                return False
            return pred(p, m) if pred else True

        nn.quantize(model, group_size=gs, bits=q["bits"], mode=q.get("mode", "affine"),
                    class_predicate=class_predicate)
        # quantize() computes real packed weights from the placeholders; the
        # trace only needs their shapes, so swap in placeholders again.
        model.update(tree_unflatten([(k, placeholder(v.dtype, v.shape))
                                     for k, v in tree_flatten(model.parameters())]))
    model.eval()
    return model, config


# ------------------------------------------------------------- the step ----
class BufferKVCache:
    """mlx-lm cache protocol over a fixed [B, H, CAP, D] buffer. new keys are
    written at the array offset; the mask hides future and unwritten slots.
    One facade per cache kind, not per architecture."""

    def __init__(self, k, v, offset):
        self.keys, self.values, self.offset = k, v, offset

    def update_and_fetch(self, k, v):
        at = self.offset.reshape(1)
        self.keys = mx.slice_update(self.keys, k, at, axes=(2,))
        self.values = mx.slice_update(self.values, v, at, axes=(2,))
        return self.keys, self.values

    def make_mask(self, n, return_array=False, window_size=None):
        if window_size is not None:
            raise NotImplementedError("sliding-window attention needs its own facade")
        q = self.offset + mx.arange(n)[:, None]
        return mx.arange(self.keys.shape[2])[None] <= q


class _ProbeCache:
    """Records the per-layer K/V shape and dtype; nothing is evaluated."""

    def __init__(self):
        self.offset, self.kv = 0, None

    def update_and_fetch(self, k, v):
        self.kv = (tuple(k.shape), tuple(v.shape), k.dtype)
        return k, v

    def make_mask(self, n, return_array=False, window_size=None):
        return None if n == 1 else "causal"


def cache_layout(model):
    if hasattr(model, "make_cache"):
        kinds = {type(c).__name__ for c in model.make_cache()}
        if kinds != {"KVCache"}:
            raise NotImplementedError(f"cache kinds {sorted(kinds)}: only KVCache has an export facade")
    probes = [_ProbeCache() for _ in model.layers]
    model(mx.zeros((1, 1), dtype=mx.int32), cache=probes)  # lazy: shapes only
    layers = []
    for p in probes:
        (b, h, _, dk), (_, _, _, dv), dtype = p.kv
        layers.append({"kv_heads": h, "k_dim": dk, "v_dim": dv})
    return layers, str(probes[0].kv[2]).removeprefix("mlx.core.")


def make_step(model, n_layers):
    def step(tokens, offset, last, *kv, **params):
        model.update(tree_unflatten(list(params.items())))
        caches = [BufferKVCache(kv[2 * i], kv[2 * i + 1], offset) for i in range(n_layers)]
        h = model(tokens, cache=caches)  # [1, L, V]
        out = [mx.take(h[0], last, axis=0)]  # [1, V]; array index, no Slice
        for c in caches:
            out += [c.keys, c.values]
        return tuple(out)
    return step


# ------------------------------------------------------------------ keys ----
def canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


class Plan:
    """Everything known about one model before tracing."""

    def __init__(self, src, model, config, utils, args):
        self.src, self.model = src, model
        model_class, args_class = utils._get_classes(config=config)
        fields = inspect_fields(args_class)
        # Raw config fields the model args read: what the Go side compares.
        # Raw config fields the model args read, as the Go side compares
        # them: fields the config omits are recorded with their default.
        self.match = {
            "model_type": src.config.get("model_type"),
            "config": {k: src.config[k] for k in fields if k in src.config},
            "defaults": {k: p.default for k, p in fields.items()
                         if k not in src.config and p.default is not p.empty},
            "quantization": src.config.get("quantization"),
        }
        model_args = dataclasses.asdict(args_class.from_dict(config))
        self.arch = model_class.__module__.rsplit(".", 1)[-1]
        self.quant = config.get("quantization")
        params = tree_flatten(model.parameters())
        self.params = sorted([k, str(v.dtype).removeprefix("mlx.core."), list(v.shape)] for k, v in params)
        self.params_digest = sha256_bytes(canon(self.params).encode())
        self.layers, self.kv_dtype = cache_layout(model)
        self.key_fields = {
            "format": FORMAT, "arch": self.arch, "model_type": src.config.get("model_type"),
            "model_args": model_args, "quantization": self.quant,
            "params_digest": self.params_digest, "cache": "kv",
            "mlx": mx.__version__, "mlx_lm": args.mlx_lm_version, "device": args.device,
        }
        self.key = sha256_bytes(canon(self.key_fields).encode())[:20]


def inspect_fields(args_class):
    import inspect
    return inspect.signature(args_class).parameters


# ---------------------------------------------------------------- export ----
def export_bucket(plan: Plan, cap: int, chunks, path: Path, device: str):
    model, n = plan.model, len(plan.layers)
    params = dict(tree_flatten(model.parameters()))
    kv_dt = getattr(mx, plan.kv_dtype)
    kv = []
    for layer in plan.layers:
        kv += [placeholder(kv_dt, (1, layer["kv_heads"], cap, layer["k_dim"])),
               placeholder(kv_dt, (1, layer["kv_heads"], cap, layer["v_dim"]))]
    meta = {"format": FORMAT, "key": plan.key, "cap": cap, "chunks": list(chunks)}
    t = time.time()
    with mx.stream(mx.Device(getattr(mx.DeviceType, device))):
        with mx.exporter(str(path), make_step(model, n), metadata=canon(meta)) as ex:
            for L in chunks:
                ex(mx.zeros((1, L), dtype=mx.int32), mx.array(0, dtype=mx.int32),
                   mx.array([0], dtype=mx.int32), *kv, **params)
    model.update(tree_unflatten(list(params.items())))  # the trace rebinds them
    return time.time() - t


def load_manifest(out: Path):
    p = out / "manifest.json"
    if p.is_file():
        return json.loads(p.read_text())
    return {"format": FORMAT, "graphs": {}, "models": {}}


def save_manifest(out: Path, m):
    tmp = out / "manifest.json.tmp"
    tmp.write_text(json.dumps(m, indent=1, sort_keys=True) + "\n")
    tmp.replace(out / "manifest.json")


def have_file(out: Path, entry, cap, chunks):
    for f in entry.get("files", []):
        if f["cap"] == cap and f["chunks"] == chunks:
            p = out / f["path"]
            return p.is_file() and sha256_file(p) == f["sha256"]
    return False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="*", help="HF repo ids or local model directories")
    ap.add_argument("--list", help="file with one model per line (# comments)")
    ap.add_argument("--out", required=True, help="graph store: manifest.json + graphs/")
    ap.add_argument("--cap", type=int, action="append", help="KV capacity bucket (repeatable; default 4096)")
    ap.add_argument("--chunk", type=int, default=128, help="prefill chunk length; decode (1) is always traced")
    ap.add_argument("--source", choices=["header", "config", "weights"], default="header",
                    help="header: config.json + safetensors headers (exact, default); config: config.json "
                         "only; weights: load the real tensors (local only, for validation)")
    ap.add_argument("--dtype", choices=["float16", "bfloat16", "float32"],
                    help="--source config: float dtype of the saved tensors (default: config torch_dtype, "
                         "which mlx-community checkpoints do not always follow)")
    ap.add_argument("--device", choices=["cpu", "gpu"], default="gpu" if mx.metal.is_available() else "cpu")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--dry-run", action="store_true", help="resolve keys and print the plan; write nothing")
    args = ap.parse_args(argv)

    specs = list(args.models)
    if args.list:
        specs += [s.split("#")[0].strip() for s in Path(args.list).read_text().splitlines()]
    specs = [s for s in dict.fromkeys(specs) if s]
    if not specs:
        ap.error("no models")
    caps = sorted(set(args.cap or [4096]))
    chunks = sorted({1, args.chunk})
    if args.device == "gpu" and not mx.metal.is_available():
        ap.error("--device gpu needs a Metal device (graphs are traced for the device they run on)")
    mx.set_default_device(mx.Device(getattr(mx.DeviceType, args.device)))

    utils, args.mlx_lm_version = import_mlx_lm()
    out = Path(args.out)
    manifest = load_manifest(out)
    if manifest.get("format") != FORMAT:
        sys.exit(f"{out}/manifest.json has format {manifest.get('format')}, want {FORMAT}")

    # Phase 1: resolve every model to a key (metadata only).
    plans, failures = {}, []
    for spec in tqdm(specs, desc="resolve", unit="model"):
        try:
            src = resolve(spec, args.revision, args.source != "config")
            if args.source == "weights":
                if src.origin == "remote":
                    raise FileNotFoundError("--source weights needs a local copy")
                model, config = utils.load_model(Path(src.path), lazy=True, strict=True)
            elif args.source == "header":
                model, config = build_from_headers(utils, src)
            else:
                model, config = build_from_config(utils, src, args.dtype)
            plan = Plan(src, model, config, utils, args)
        except Exception as e:  # noqa: BLE001  report and continue the batch
            failures.append((spec, f"{type(e).__name__}: {e}"))
            tqdm.write(f"skip {spec}: {type(e).__name__}: {e}")
            continue
        plans.setdefault(plan.key, []).append(plan)

    # Phase 2: export missing (key, cap) graphs, once per key.
    todo = [(k, c) for k in plans for c in caps
            if not have_file(out, manifest["graphs"].get(k, {}), c, chunks)]
    print(f"{len(specs)} models -> {len(plans)} graph keys; {len(todo)} graph files to export, "
          f"{len(plans) * len(caps) - len(todo)} already present; chunks={chunks} caps={caps} "
          f"device={args.device} mlx={mx.__version__} mlx-lm={args.mlx_lm_version}")
    for key, ps in plans.items():
        for p in ps:
            print(f"  {key}  {p.arch:<12} {p.src.name}  ({p.src.origin}, {p.src.fetched_bytes} B fetched)")
    for spec, err in failures:
        print(f"  FAILED {spec}: {err}")
    if args.dry_run:
        return 1 if failures else 0

    # Record keys, match variants and model mappings before exporting, so an
    # interrupted batch still knows which models map to which key.
    for key, ps in plans.items():
        entry = manifest["graphs"].setdefault(key, {"files": [], "matches": []})
        p0 = ps[0]
        entry.update({"key": key, **p0.key_fields, "kv_dtype": p0.kv_dtype,
                      "layers": p0.layers, "params": p0.params})
        for p in ps:
            # Checkpoints with one key may spell their config differently
            # (a default written out or omitted); each spelling may match.
            if canon(p.match) not in {canon(m) for m in entry["matches"]}:
                entry["matches"].append(json.loads(canon(p.match)))
            manifest["models"][p.src.name] = {"key": key, "revision": p.src.revision,
                                              "source": args.source}
    (out / "graphs").mkdir(parents=True, exist_ok=True)
    save_manifest(out, manifest)

    for key, cap in tqdm(todo, desc="export", unit="graph"):
        plan = plans[key][0]
        name = f"{key}-cap{cap}-c{chunks[-1]}.mlxfn"
        tmp = out / "graphs" / f".{name}"
        secs = export_bucket(plan, cap, chunks, tmp, args.device)
        # .mlxfn bytes are not reproducible (array ids are heap addresses), so
        # the digest guards integrity; identity is the key.
        digest = sha256_file(tmp)
        dst = out / "graphs" / name
        tmp.replace(dst)
        entry = manifest["graphs"][key]
        files = [f for f in entry["files"] if (f["cap"], f["chunks"]) != (cap, chunks)]
        files.append({"cap": cap, "chunks": chunks, "path": f"graphs/{name}", "sha256": digest,
                      "bytes": dst.stat().st_size, "export_seconds": round(secs, 2)})
        entry["files"] = sorted(files, key=lambda f: (f["cap"], f["chunks"]))
        save_manifest(out, manifest)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
