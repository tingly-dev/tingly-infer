"""Capture compact mlx-lm references for the Go graph parity oracle.

Test-data generation only (CI or a developer machine); Infer never runs
Python. For each model this writes one JSON file holding the prompt token ids
and, per decode position, either the full logits (small vocabularies) or the
top-k logits and their indices, plus the argmax and greedy token. The Go
harness (mlx/graph/oracle, driven by script/mlxexport/runner
-tags mlxspike) feeds those ids to a Go step implementation and compares.

    python -I oracle.py --out refs/                 # the default tiny-model list
    python -I oracle.py --out refs/ MODEL...        # HF repo ids or local dirs
    python -I oracle.py --out refs/ --dry-run       # show the plan, download nothing

Model files come from the local HF cache when present (HF_HUB_CACHE,
HF_HOME/hub, ~/.cache/huggingface/hub, plus --cache); otherwise config,
tokenizer and weights are downloaded into the HF cache layout. The weights are
needed here, unlike in mlxexport.py, because mlx-lm runs the real model.

Prompt ids come from tokenizer.json via the optional `tokenizers` package, or
verbatim from --ids. Reference files are tens of KB: logits travel as base64
little-endian float32, indices as uint32.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops it

import numpy as np  # noqa: E402
import mlx.core as mx  # noqa: E402
from tqdm import tqdm  # noqa: E402

from mlxexport import HF_ENDPOINT, hf_cache_roots, import_mlx_lm  # noqa: E402

FORMAT = 1
DEFAULT_LIST = Path(__file__).with_name("oracle-models.txt")
DEFAULT_PROMPT = ("The capital of France is Paris. The capital of Germany is Berlin. "
                  "The capital of Italy is Rome. The capital of Spain is")
# Files mlx-lm's load_model and our tokenizer need. Shard weights are matched
# by model*.safetensors; tokenizer files make the prompt text reproducible.
WANTED = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
          "special_tokens_map.json", "model.safetensors", "model.safetensors.index.json")


# ------------------------------------------------------------- resolution ----
def cache_roots(explicit: str | None):
    roots = []
    if explicit:
        roots.append(Path(explicit))
    roots += hf_cache_roots()
    return list(dict.fromkeys(roots))


def has_weights(snap: Path) -> bool:
    return bool(list(snap.glob("model*.safetensors")))


def snapshots(repo: str, revision: str, roots):
    """Yield (root, snapshot dir, sha) candidates, newest cache first."""
    for root in roots:
        base = root / ("models--" + repo.replace("/", "--"))
        shas = []
        ref = base / "refs" / revision
        if ref.is_file():
            shas.append(ref.read_text().strip())
        shas.append(revision)
        snaps = base / "snapshots"
        if snaps.is_dir():
            shas += sorted((p.name for p in snaps.iterdir()), reverse=True)
        for sha in dict.fromkeys(shas):
            snap = snaps / sha
            if (snap / "config.json").is_file():
                yield root, snap, sha


class Model:
    def __init__(self, spec, path: Path, revision, origin, fetched=0, planned=0):
        self.spec, self.path, self.revision = spec, path, revision
        self.origin, self.fetched, self.planned = origin, fetched, planned


def http(url: str, rng: tuple[int, int] | None = None):
    req = urllib.request.Request(url, headers={"User-Agent": "mlxexport-oracle"})
    if tok := os.environ.get("HF_TOKEN"):
        # Unredirected: the token stays on huggingface.co, never goes to the CDN.
        req.add_unredirected_header("Authorization", f"Bearer {tok}")
    if rng:
        req.add_header("Range", f"bytes={rng[0]}-{rng[1]}")
    return urllib.request.urlopen(req, timeout=120)


def json_get(url: str):
    with http(url) as r:
        return json.loads(r.read())


def remote_tree(repo: str, revision: str):
    """Pin the revision and list its files: (sha, [{path, size, sha256}])."""
    meta = json_get(f"{HF_ENDPOINT}/api/models/{repo}/revision/{revision}")
    sha = meta["sha"]
    url = f"{HF_ENDPOINT}/api/models/{repo}/tree/{sha}?recursive=true"
    entries, seen = [], 0
    while url:  # the tree API paginates
        with http(url) as r:
            page = json.loads(r.read())
            link = r.headers.get("Link", "")
        entries += page
        seen += len(page)
        url = None
        if 'rel="next"' in link:
            part = link.split("<", 1)[1].split(">", 1)[0]
            url = part if part.startswith("http") else HF_ENDPOINT + part
        if seen > 10000:
            raise RuntimeError(f"{repo}: tree API returned too many entries")
    files = []
    for e in entries:
        if e.get("type") != "file":
            continue
        p = e["path"]
        if not wanted(p):
            continue
        lfs = e.get("lfs") or {}
        files.append({"path": p, "size": e.get("size") or lfs.get("size") or 0,
                      "sha256": lfs.get("oid")})
    return sha, files


def wanted(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    if path in WANTED:
        return True
    return "/" not in path and name.startswith("model") and name.endswith(".safetensors")


def download(repo, sha, f, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and (not f["size"] or dst.stat().st_size == f["size"]):
        return 0
    url = f"{HF_ENDPOINT}/{repo}/resolve/{sha}/{f['path']}"
    tmp = dst.with_name(dst.name + ".part")
    h = hashlib.sha256()
    with http(url) as r, open(tmp, "wb") as out, \
            tqdm(total=f["size"] or None, unit="B", unit_scale=True, desc=f["path"], leave=False) as bar:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            h.update(chunk)
            bar.update(len(chunk))
    got = tmp.stat().st_size
    if f["size"] and got != f["size"]:
        tmp.unlink()
        raise RuntimeError(f"{f['path']}: got {got} bytes, expected {f['size']}")
    if f["sha256"] and h.hexdigest() != f["sha256"]:
        tmp.unlink()
        raise RuntimeError(f"{f['path']}: sha256 {h.hexdigest()}, HF says {f['sha256']}")
    tmp.replace(dst)
    return got


def resolve(spec: str, revision: str, roots, dry_run: bool, max_bytes: int) -> Model:
    p = Path(spec)
    if p.is_dir():
        return Model(spec, p, "", "local")
    partial = None
    for root, snap, sha in snapshots(spec, revision, roots):
        if has_weights(snap):
            return Model(spec, snap, sha, "hf-cache")
        partial = partial or (root, snap, sha)
    sha, files = remote_tree(spec, revision)
    planned = sum(f["size"] for f in files if f["path"].endswith(".safetensors"))
    if max_bytes and planned > max_bytes:
        raise RuntimeError(f"{spec}: {planned / 1e9:.2f} GB of weights exceeds --max-model-bytes "
                           f"({max_bytes / 1e9:.2f} GB)")
    if dry_run:
        return Model(spec, None, sha, "download", planned=planned)
    if partial:
        root, snap, _ = partial
    else:
        root = roots[0]
        snap = root / ("models--" + spec.replace("/", "--")) / "snapshots" / sha
        snap.mkdir(parents=True, exist_ok=True)
        ref = root / ("models--" + spec.replace("/", "--")) / "refs" / revision
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_text(sha + "\n")
    fetched = 0
    for f in tqdm(files, desc=f"fetch {spec}", unit="file", leave=False):
        fetched += download(spec, sha, f, snap / f["path"])
    return Model(spec, snap, sha, "download", fetched)


# ---------------------------------------------------------------- capture ----
def prompt_ids(text: str, ids_arg: str | None, model: Model) -> list[int]:
    if ids_arg:
        ids = [int(t) for t in ids_arg.split(",") if t.strip()]
        if not ids:
            raise RuntimeError("--ids is empty")
        return ids
    tok = model.path / "tokenizer.json"
    if not tok.is_file():
        raise RuntimeError(f"{model.path}: no tokenizer.json; pass --ids")
    try:
        from tokenizers import Tokenizer
    except ImportError:
        raise RuntimeError("the tokenizers package is not installed; install it or pass --ids")
    return Tokenizer.from_file(str(tok)).encode(text, add_special_tokens=False).ids


def b64_f32(a) -> str:
    return base64.b64encode(np.asarray(a, dtype="<f4").tobytes()).decode()


def b64_i32(a) -> str:
    return base64.b64encode(np.asarray(a, dtype="<u4").tobytes()).decode()


def capture(model: Model, ids, steps: int, top_k: int, full_vocab_max: int, tol: float,
            prompt_text: str, tokenizer_note: str, device: str) -> dict:
    utils, mlx_lm_version = import_mlx_lm()
    from mlx_lm.models.cache import make_prompt_cache

    net, config = utils.load_model(Path(model.path))
    cache = make_prompt_cache(net)
    first = net(mx.array([ids], dtype=mx.int32), cache=cache)[0, -1, :]
    # The native dtype sets the oracle's tolerance: a bfloat16 step at
    # magnitude 16 is 0.125, wider than the float16-sized default.
    logit_dtype = str(first.dtype).rsplit(".", 1)[-1]  # "mlx.core.bfloat16" -> "bfloat16"
    if logit_dtype not in ("float32", "float16", "bfloat16"):
        raise RuntimeError(f"unexpected logit dtype {first.dtype}")
    logits = [np.array(first.astype(mx.float32))]
    greedy = [int(np.argmax(logits[-1]))]
    for _ in tqdm(range(steps), desc=f"decode {Path(model.spec).name}", unit="step", leave=False):
        l = net(mx.array([[greedy[-1]]], dtype=mx.int32), cache=cache)[0, -1, :].astype(mx.float32)
        logits.append(np.array(l))
        greedy.append(int(np.argmax(logits[-1])))

    vocab = int(logits[0].shape[0])
    for i, l in enumerate(logits):
        if l.shape != (vocab,):
            raise RuntimeError(f"position {i}: logit shape {l.shape}, want {(vocab,)}")
        if not np.isfinite(l).all():
            raise RuntimeError(f"position {i}: non-finite logits")
    ref = {
        "format": FORMAT,
        "model": model.spec,
        "revision": model.revision,
        "prompt_text": prompt_text,
        "prompt": ids,
        "steps": len(logits),
        "vocab_size": vocab,
        "versions": {"mlx": mx.__version__, "mlx_lm": mlx_lm_version,
                     "python": sys.version.split()[0]},
        "arch": type(net).__name__,
        "model_type": config.get("model_type"),
        "quantization": config.get("quantization"),
        "tokenizer": tokenizer_note,
        "device": device,
        "logit_tolerance": tol,
        "logit_dtype": logit_dtype,
        "argmax": greedy,
        "greedy": greedy,
    }
    if vocab <= full_vocab_max:
        ref["reduction"] = {"kind": "full"}
        ref["logits_b64"] = b64_f32(np.stack(logits))
    else:
        k = min(top_k, vocab)
        idx, val = [], []
        for l in logits:
            order = np.argsort(-l, kind="stable")[:k]
            idx.append(order.astype(np.uint32))
            val.append(l[order])
        ref["reduction"] = {"kind": "top-k", "k": k}
        ref["top_indices_b64"] = b64_i32(np.stack(idx))
        ref["top_values_b64"] = b64_f32(np.stack(val))
    return ref


def slug(spec: str) -> str:
    s = spec.replace("/", "--")
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in s)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="*", help="HF repo ids or local model directories")
    ap.add_argument("--list", help=f"file with one model per line (# comments); default {DEFAULT_LIST.name}")
    ap.add_argument("--out", required=True, help="directory for one <model>.json reference per model")
    ap.add_argument("--steps", type=int, default=15, help="decode steps after the prompt (default 15)")
    ap.add_argument("--top-k", type=int, default=64, help="logits kept per step for large vocabularies (default 64)")
    ap.add_argument("--full-vocab-max", type=int, default=1024,
                    help="store every logit when the vocabulary is at most this (default 1024)")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT, help="prompt text (tokenized per model)")
    ap.add_argument("--ids", help="comma-separated prompt token ids; skips tokenization (one model only)")
    ap.add_argument("--cache", help="extra HF cache root to search and write first")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--device", choices=["cpu", "gpu"],
                    default="gpu" if mx.metal.is_available() else "cpu",
                    help="device mlx-lm runs on; must match the graphs under test")
    ap.add_argument("--logit-tolerance", type=float, default=5e-2,
                    help="absolute logit tolerance recorded in the reference (default 5e-2)")
    ap.add_argument("--max-model-bytes", type=int, default=1 << 30,
                    help="refuse to download more weight bytes than this (default 1 GiB; 0 disables)")
    ap.add_argument("--dry-run", action="store_true", help="resolve models and print the plan; write nothing")
    args = ap.parse_args(argv)

    if args.device == "gpu" and not mx.metal.is_available():
        ap.error("--device gpu needs a Metal device")
    mx.set_default_device(mx.Device(getattr(mx.DeviceType, args.device)))

    specs = list(args.models)
    list_path = Path(args.list) if args.list else (DEFAULT_LIST if not specs else None)
    if list_path:
        if not list_path.is_file():
            ap.error(f"{list_path}: not found")
        specs += [s.split("#")[0].strip() for s in list_path.read_text().splitlines()]
    specs = [s for s in dict.fromkeys(specs) if s]
    if not specs:
        ap.error("no models")
    if args.ids and len(specs) > 1:
        ap.error("--ids applies to a single model; tokenization is per model")
    if args.steps < 0 or args.top_k <= 0 or args.full_vocab_max < 0:
        ap.error("negative or zero size argument")

    roots = cache_roots(args.cache)
    out = Path(args.out)
    if not args.dry_run:
        out.mkdir(parents=True, exist_ok=True)
    failures, plans = [], []
    for spec in tqdm(specs, desc="resolve", unit="model"):
        try:
            plans.append((spec, resolve(spec, args.revision, roots, args.dry_run, args.max_model_bytes)))
        except Exception as e:  # noqa: BLE001  report and continue the batch
            failures.append((spec, f"{type(e).__name__}: {e}"))

    for spec, model in plans:
        dst = out / (slug(spec) + ".json")
        if args.dry_run:
            where = model.origin
            if model.origin == "download":
                where = f"download {model.planned / 1e6:.1f} MB"
            print(f"  {spec}\n    {where} sha={model.revision or '-'} -> {dst}")
            continue
        try:
            ids = prompt_ids(args.prompt, args.ids, model)
            note = "ids" if args.ids else "tokenizers"
            ref = capture(model, ids, args.steps, args.top_k, args.full_vocab_max,
                          args.logit_tolerance, args.prompt, note, args.device)
            tmp = dst.with_name(dst.name + ".tmp")
            tmp.write_text(json.dumps(ref, separators=(",", ":")) + "\n")
            tmp.replace(dst)
            size = dst.stat().st_size
            print(f"  {spec}: {ref['steps']} positions, {ref['reduction']['kind']}, "
                  f"{size / 1024:.1f} KB -> {dst}")
        except Exception as e:  # noqa: BLE001
            failures.append((spec, f"{type(e).__name__}: {e}"))
    for spec, err in failures:
        print(f"FAILED {spec}: {err}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
