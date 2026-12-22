#!/usr/bin/env python3
"""Regenerate the tokenizer conformance reference for one model.

This is a test-data generator, not part of the runtime: it uses the Hugging
Face `tokenizers` library and the model's own `tokenizer.json` /
`tokenizer_config.json` to record the reference token ids our Go tokenizer must
reproduce. Run it when the corpus, the model's tokenizer files, or the pinned
`tokenizers` version changes, then review and commit the resulting reference.

Usage:
    python3 script/tokenizer/regen_reference.py \
        --model qwen2.5-0.5b-instruct \
        --model-dir <dir with tokenizer.json + tokenizer_config.json> \
        --out internal/model/testdata/tokenizer/qwen2.5-0.5b-instruct.json

Only tokenizer files are needed (no model weights): `--model-dir` may be a
downloaded HF snapshot containing `tokenizer.json`, `tokenizer_config.json`
and, when the config carries no template, `chat_template.jinja` (the runtime's
fallback). Pass `--repo` and `--revision` to record exact provenance in the
reference; `--source` remains the display label.

Each case records the reference token ids and the HF-decoded text
(`skip_special_tokens=False`) so the Go harness checks both halves. A chat
template that cannot render a case (for example a strict alternating-role
template rejecting tool messages, or a template using non-Jinja extensions) is
recorded under `chat_declined` only with `--allow-chat-decline`; otherwise the
generator fails. The same flag accepts a checkpoint with no chat template at all
(Llama-2, Falcon, OLMo, StarCoder2): every chat case is declined while text ids
and decode are still checked. `bos_token`/`eos_token` written as
`{"content": ...}` AddedToken objects are unwrapped before rendering.

`--require-llama-encoding` marks a family the Go path deliberately declines
(smollm / llama3 pre-tokenizers): the Go conformance test then asserts the
documented llama.cpp-only rejection instead of comparing ids.

Tool replay: a chat case may carry an OpenAI-shaped `tools` list and messages
with assistant `tool_calls`, `tool` results, and `is_error`. The reference for
such a case is the history after the system turn, not the whole prompt: the Go
tool path renders the tool declarations itself (structural JSON, not byte
identical to Jinja's `tojson`), while the replayed history and generation
prompt are compared exactly. `is_error` has no field in any chat template, so
the adapter carries it in the content as `Error: ...` / `Error`; the generator
applies the same rule (contracts.ToolResultContent) so the reference is what
our pipeline must render. Tool-call arguments are parsed to JSON objects before
rendering so the template's `tojson` matches the adapter's raw argument text;
write them with Python's json spacing (`, ` and `: `).

Requires: tokenizers (a pinned version is recorded in the output), jinja2.
"""
import argparse
import base64
import datetime
import hashlib
import json
import os
import platform
import sys

try:
    import jinja2
except ImportError as exc:  # pragma: no cover - operator setup error
    sys.exit(f"missing dependency: {exc}; install jinja2")


def require(module_name):
    """Import a format-specific tokenizer dependency with a clear error."""
    try:
        return __import__(module_name)
    except ImportError as exc:  # pragma: no cover - operator setup error
        sys.exit(f"missing dependency: {exc}; install {module_name}")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def token_content(value):
    """Surface form of an HF special-token config value.

    tokenizer_config.json spells these as a string, an {"content": "..."}
    AddedToken object, or null. Mirrors token_content in tokenizer/json.go so
    templates receive a string, not a dict.
    """
    if isinstance(value, dict):
        return value.get("content", "")
    if isinstance(value, str):
        return value
    return ""


def chat_template(tokenizer_config, model_dir=None):
    template = tokenizer_config.get("chat_template")
    if isinstance(template, list):
        # tokenizer_config.json may hold named templates; the runtime picks
        # "default" (internal/template/source.go), so the reference does too.
        entry = next(
            (item for item in template if isinstance(item, dict) and item.get("name") == "default"),
            template[0] if template else None,
        )
        template = entry.get("template") if isinstance(entry, dict) else None
    if (not isinstance(template, str) or not template) and model_dir:
        # Mirrors tokenizer.readTokenizerConfig: a sibling chat_template.jinja
        # is the fallback when tokenizer_config.json carries no template.
        path = os.path.join(model_dir, "chat_template.jinja")
        if os.path.isfile(path):
            with open(path, encoding="utf-8", newline="") as f:
                template = f.read()
    if not isinstance(template, str) or not template:
        raise SystemExit("tokenizer_config.json has no usable chat_template and no chat_template.jinja")
    return template


def chat_renderer(tokenizer_config, date_string, model_dir=None):
    template = chat_template(tokenizer_config, model_dir)
    # Mirrors the environment transformers uses for apply_chat_template
    # (strip_blocks / trim_blocks), so the reference text matches HF.
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)

    def tojson(obj, *args, **kwargs):
        return json.dumps(obj, ensure_ascii=False, indent=kwargs.get("indent"))

    def strftime_now(fmt):
        if not date_string:
            raise SystemExit(
                "chat template calls strftime_now; pass --date-string (for example 2026-12-15) "
                "so the reference is deterministic"
            )
        return datetime.strptime(date_string, "%Y-%m-%d").strftime(fmt)

    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = lambda message: (_ for _ in ()).throw(
        ValueError(message)
    )
    env.globals["strftime_now"] = strftime_now

    def render(messages, tools=None, enable_thinking=False):
        return env.from_string(template).render(
            messages=messages,
            add_generation_prompt=True,
            bos_token=token_content(tokenizer_config.get("bos_token", "")),
            eos_token=token_content(tokenizer_config.get("eos_token", "")),
            enable_thinking=enable_thinking,
            tools=tools,
        )

    return render


# ToolResultContent mirrors contracts.ToolResultContent in the Go runtime: no
# chat template reads an is_error flag, so the adapter prefixes the content.
def tool_result_content(content, is_error):
    if not is_error:
        return content
    return "Error" if not content else "Error: " + content


def is_tool_replay(case):
    return any(
        message.get("tool_calls") or message.get("role") == "tool"
        for message in case["messages"]
    )


def reference_messages(messages):
    """Map corpus messages to the shape the HF templates consume.

    Tool-call arguments reach the template as parsed JSON objects so its
    `tojson` filter emits the same object text the adapter replays; the
    corpus stores them as OpenAI-shaped JSON strings.
    """
    out = []
    for message in messages:
        entry = {"role": message["role"], "content": message["content"]}
        if message.get("tool_calls"):
            calls = []
            for call in message["tool_calls"]:
                function = dict(call["function"])
                arguments = function.get("arguments", "{}")
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                function["arguments"] = arguments
                calls.append(dict(call, function=function))
            entry["tool_calls"] = calls
        if message.get("tool_call_id"):
            entry["tool_call_id"] = message["tool_call_id"]
        if message.get("name"):
            entry["name"] = message["name"]
        entry["content"] = tool_result_content(entry["content"], message.get("is_error", False))
        out.append(entry)
    return out


def strip_system_turn(rendered):
    """Drop the leading system turn from a tool-replay render.

    The Go tool path owns its tool-declaration formatting, so only the history
    after the system turn is byte-comparable. The corpus tool cases open with a
    system message, which every template renders as its own turn; the turn
    closer differs by family (ChatML <|im_end|> with newline, Llama-3 <|eot_id|>,
    Gemma <end_of_turn>), so the earliest known closer ends the system turn.
    """
    markers = (
        "<|im_end|>\n",
        "<|eot_id|>",
        "<end_of_turn>\n",
        "</s>",
        "<|end|>\n",
        "<|endoftext|>",
    )
    hits = [(rendered.find(marker), marker) for marker in markers if marker in rendered]
    if not hits:
        raise ValueError("tool-replay case: no system turn in the rendered prompt")
    index, marker = min(hits)
    return rendered[index + len(marker):]


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False).ids


def decode(tokenizer, ids):
    # skip_special_tokens=False matches the Go Decode contract: added/special
    # ids render as their literal surface so ids and text are both checked.
    return tokenizer.decode(ids, skip_special_tokens=False)


def dump_reference(ref):
    """One case per line so regenerated files diff cleanly."""
    lines = ["{"]
    for key in ("schema", "model", "generator", "source", "require_llama_encoding", "replay", "chat_declined"):
        lines.append(f'"{key}":{json.dumps(ref[key], ensure_ascii=False, separators=(",", ":"))},')
    for section in ("text", "chat"):
        lines.append(f'"{section}":{{')
        entries = list(ref[section].items())
        for index, (name, value) in enumerate(entries):
            comma = "," if index + 1 < len(entries) else ""
            payload = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            lines.append(f'{json.dumps(name)}:{payload}{comma}')
        lines.append("}" + ("," if section == "text" else ""))
    lines.append("}")
    return "\n".join(lines) + "\n"


# --- tokenizer.model oracles (SentencePiece / tiktoken) ---------------------

TIKTOKEN_PATTERN = (
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}"
    "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
)


def added_tokens_from_config(tokenizer_config):
    """(content, id) pairs from tokenizer_config.added_tokens_decoder, longest first."""
    out = []
    for id_text, entry in (tokenizer_config.get("added_tokens_decoder") or {}).items():
        try:
            token_id = int(id_text)
        except ValueError:
            continue
        content = entry.get("content") if isinstance(entry, dict) else None
        if content:
            out.append((content, token_id))
    out.sort(key=lambda item: (-len(item[0]), item[1]))
    return out


def split_added_tokens(text, added):
    """Longest-match split into ("text", chunk) / ("id", token_id) parts."""
    parts = []
    start = 0
    i = 0
    while i < len(text):
        for content, token_id in added:
            if text.startswith(content, i):
                if start < i:
                    parts.append(("text", text[start:i]))
                parts.append(("id", token_id))
                i += len(content)
                start = i
                break
        else:
            i += 1
    if start < len(text):
        parts.append(("text", text[start:]))
    return parts


def spm_codec(model_dir, tokenizer_config):
    spm = require("sentencepiece")
    model_path = os.path.join(model_dir, "tokenizer.model")
    sp = spm.SentencePieceProcessor(model_file=model_path)
    added = added_tokens_from_config(tokenizer_config)
    added_by_id = {token_id: content for content, token_id in added}

    def encode(text):
        ids = []
        for kind, value in split_added_tokens(text, added):
            if kind == "id":
                ids.append(value)
            elif value:
                ids.extend(sp.encode(value))
        return ids

    control_tokens = {
        sp.id_to_piece(i)
        for i in range(sp.vocab_size())
        if sp.is_control(i) or sp.is_unknown(i) or sp.is_unused(i)
    }

    def pieces_of(ids):
        out = []
        for token_id in ids:
            content = added_by_id.get(token_id)
            out.append(content if content is not None else sp.id_to_piece(token_id))
        return out

    def decode(ids):
        # Decode the piece list as one sequence (so ▁ context spans added
        # tokens, matching the Go Decode), but render SentencePiece control,
        # unknown and unused pieces literally instead of dropping them.
        out = []
        buffer = []
        for token in pieces_of(ids):
            if token in control_tokens:
                out.append(sp.DecodePieces(buffer))
                out.append(token)
                buffer = []
            else:
                buffer.append(token)
        out.append(sp.DecodePieces(buffer))
        return "".join(out)

    return encode, decode, {"sentencepiece": spm.__version__}


def tiktoken_codec(model_dir, tokenizer_config):
    tiktoken = require("tiktoken")
    ranks = {}
    with open(os.path.join(model_dir, "tokenizer.model"), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            token, rank = line.split()
            ranks[base64.b64decode(token)] = int(rank)
    specials = {content: token_id for content, token_id in added_tokens_from_config(tokenizer_config)}
    encoding = tiktoken.Encoding(
        name="reference",
        pat_str=TIKTOKEN_PATTERN,
        mergeable_ranks=ranks,
        special_tokens=specials,
    )
    allowed = set(specials)

    def encode(text):
        return encoding.encode(text, allowed_special=allowed)

    def decode(ids):
        return encoding.decode(ids)

    return encode, decode, {"tiktoken": tiktoken.__version__}


def detect_format(model_dir, requested):
    if requested != "auto":
        return requested
    if os.path.isfile(os.path.join(model_dir, "tokenizer.json")):
        return "json"
    model_path = os.path.join(model_dir, "tokenizer.model")
    if os.path.isfile(model_path):
        with open(model_path, "rb") as f:
            first = f.read(1)
        # A SentencePiece ModelProto starts with field 1 (a piece message).
        return "spm" if first == b"\n" else "tiktoken"
    raise SystemExit("model dir has neither tokenizer.json nor tokenizer.model")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="reference model name")
    parser.add_argument("--model-dir", required=True, help="dir with the HF tokenizer files")
    parser.add_argument(
        "--source",
        help="provenance label for the tokenizer files (default: the model dir's base name); "
        "absolute paths are not recorded",
    )
    parser.add_argument("--repo", help="HF repository id recorded in source.repo")
    parser.add_argument("--revision", help="pinned HF revision (commit SHA) recorded in source.revision")
    parser.add_argument("--corpus", default="internal/model/testdata/tokenizer/corpus.json")
    parser.add_argument(
        "--format",
        choices=("auto", "json", "spm", "tiktoken"),
        default="auto",
        help="tokenizer file format (default: auto-detect tokenizer.json vs tokenizer.model)",
    )
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--date-string",
        help="fixed YYYY-MM-DD for templates that call strftime_now (keeps references deterministic)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the reference to stdout instead of overwriting the committed file",
    )
    parser.add_argument(
        "--require-llama-encoding",
        action="store_true",
        help="family the Go tokenizer deliberately declines (llama.cpp encodes it)",
    )
    parser.add_argument(
        "--allow-chat-decline",
        action="store_true",
        help="record chat cases the model's template cannot render under chat_declined instead of failing",
    )
    args = parser.parse_args()

    corpus = load_json(args.corpus)
    if corpus.get("schema") != 1:
        raise SystemExit(f"unsupported corpus schema {corpus.get('schema')}")

    tokenizer_config_path = f"{args.model_dir}/tokenizer_config.json"
    tokenizer_config = load_json(tokenizer_config_path)
    fmt = detect_format(args.model_dir, args.format)
    tokenizer_json = None
    generator_versions = {}
    if fmt == "json":
        tokenizers = require("tokenizers")
        tokenizer_json = f"{args.model_dir}/tokenizer.json"
        tokenizer = tokenizers.Tokenizer.from_file(tokenizer_json)
        encode_text = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
        decode_ids = lambda ids: tokenizer.decode(ids, skip_special_tokens=False)
        generator_versions["tokenizers"] = tokenizers.__version__
    elif fmt == "spm":
        encode_text, decode_ids, generator_versions = spm_codec(args.model_dir, tokenizer_config)
    elif fmt == "tiktoken":
        encode_text, decode_ids, generator_versions = tiktoken_codec(args.model_dir, tokenizer_config)
    else:
        raise SystemExit(f"unknown tokenizer format {fmt}")
    try:
        template_text = chat_template(tokenizer_config, args.model_dir)
    except SystemExit as exc:
        # Older checkpoints (Llama-2, Falcon, OLMo, StarCoder2) ship no chat
        # template at all. That is a chat-only limitation: text ids and decode
        # are still checked, so record every chat case as declined.
        if not args.allow_chat_decline:
            raise
        template_text = ""
        render_chat = None
        render_error = str(exc)
    else:
        try:
            render_chat = chat_renderer(tokenizer_config, args.date_string, args.model_dir)
            render_error = None
        except SystemExit as exc:
            if not args.allow_chat_decline:
                raise
            render_chat = None
            render_error = str(exc)

    text_ref = {}
    for case in corpus["text_cases"]:
        ids = encode_text(case["text"])
        text_ref[case["id"]] = {"ids": ids, "decoded": decode_ids(ids)}

    chat_ref = {}
    chat_declined = {}
    replay = []
    for case in corpus["chat_cases"]:
        if render_chat is None:
            chat_declined[case["id"]] = render_error
            continue
        messages = reference_messages(case["messages"])
        try:
            rendered = render_chat(
                messages,
                tools=case.get("tools"),
                enable_thinking=case.get("thinking", False),
            )
            if is_tool_replay(case):
                rendered = strip_system_turn(rendered)
        except (jinja2.TemplateError, ValueError, TypeError) as exc:
            if not args.allow_chat_decline:
                raise
            chat_declined[case["id"]] = f"{type(exc).__name__}: {exc}".strip()
            continue
        ids = encode_text(rendered)
        chat_ref[case["id"]] = {"rendered": rendered, "ids": ids, "decoded": decode_ids(ids)}
        if is_tool_replay(case):
            replay.append(case["id"])

    source = {"model": args.source or os.path.basename(args.model_dir.rstrip("/"))}
    if args.repo:
        source["repo"] = args.repo
    if args.revision:
        source["revision"] = args.revision
    source.update({
        "corpus_sha256": sha256_file(args.corpus),
        "tokenizer_config_sha256": sha256_file(tokenizer_config_path),
        "chat_template_sha256": sha256_text(template_text),
        "format": fmt,
    })
    if fmt == "json":
        source["tokenizer_json_sha256"] = sha256_file(tokenizer_json)
    else:
        source["tokenizer_model_sha256"] = sha256_file(os.path.join(args.model_dir, "tokenizer.model"))
    ref = {
        "schema": 1,
        "model": args.model,
        "generator": {
            "python": platform.python_version(),
            "jinja2": jinja2.__version__,
            "date_string": args.date_string,
            "format": fmt,
            **generator_versions,
        },
        "source": source,
        "require_llama_encoding": bool(args.require_llama_encoding),
        "replay": replay,
        "chat_declined": chat_declined,
        "text": text_ref,
        "chat": chat_ref,
    }

    rendered = dump_reference(ref)
    if args.dry_run:
        sys.stdout.write(rendered)
        return
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(rendered)
    print(
        f"wrote {args.out}: {len(text_ref)} text cases, {len(chat_ref)} chat cases, "
        f"{len(chat_declined)} chat declined, "
        f"{sum(len(v['ids']) for v in text_ref.values())} text ids"
    )


if __name__ == "__main__":
    main()
