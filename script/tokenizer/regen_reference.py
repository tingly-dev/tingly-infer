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
import datetime
import hashlib
import json
import os
import platform
import sys

try:
    import jinja2
    import tokenizers
except ImportError as exc:  # pragma: no cover - operator setup error
    sys.exit(f"missing dependency: {exc}; install tokenizers and jinja2")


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


def chat_template(tokenizer_config):
    template = tokenizer_config.get("chat_template")
    if isinstance(template, list):
        # tokenizer_config.json may hold named templates; the runtime picks
        # "default" (internal/template/source.go), so the reference does too.
        entry = next(
            (item for item in template if isinstance(item, dict) and item.get("name") == "default"),
            template[0] if template else None,
        )
        template = entry.get("template") if isinstance(entry, dict) else None
    if not isinstance(template, str) or not template:
        raise SystemExit("tokenizer_config.json has no usable chat_template")
    return template


def chat_renderer(tokenizer_config, date_string):
    template = chat_template(tokenizer_config)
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
            bos_token=tokenizer_config.get("bos_token", ""),
            eos_token=tokenizer_config.get("eos_token", ""),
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
    system message, which every template renders as its own turn.
    """
    marker = "<|im_end|>\n"
    index = rendered.find(marker)
    if index < 0:
        raise SystemExit("tool-replay case: no system turn in the rendered prompt")
    return rendered[index + len(marker):]


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False).ids


def dump_reference(ref):
    """One case per line so regenerated files diff cleanly."""
    lines = ["{"]
    for key in ("schema", "model", "generator", "source", "require_llama_encoding", "replay"):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="reference model name")
    parser.add_argument("--model-dir", required=True, help="dir with the HF tokenizer files")
    parser.add_argument(
        "--source",
        help="provenance label for the tokenizer files (default: the model dir's base name); "
        "absolute paths are not recorded",
    )
    parser.add_argument("--corpus", default="internal/model/testdata/tokenizer/corpus.json")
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
    args = parser.parse_args()

    corpus = load_json(args.corpus)
    if corpus.get("schema") != 1:
        raise SystemExit(f"unsupported corpus schema {corpus.get('schema')}")

    tokenizer_json = f"{args.model_dir}/tokenizer.json"
    tokenizer_config_path = f"{args.model_dir}/tokenizer_config.json"
    tokenizer = tokenizers.Tokenizer.from_file(tokenizer_json)
    tokenizer_config = load_json(tokenizer_config_path)
    render_chat = chat_renderer(tokenizer_config, args.date_string)

    text_ref = {}
    for case in corpus["text_cases"]:
        text_ref[case["id"]] = {"ids": encode(tokenizer, case["text"])}

    chat_ref = {}
    replay = []
    for case in corpus["chat_cases"]:
        rendered = render_chat(
            reference_messages(case["messages"]),
            tools=case.get("tools"),
            enable_thinking=case.get("thinking", False),
        )
        if is_tool_replay(case):
            replay.append(case["id"])
            rendered = strip_system_turn(rendered)
        chat_ref[case["id"]] = {"rendered": rendered, "ids": encode(tokenizer, rendered)}

    ref = {
        "schema": 1,
        "model": args.model,
        "generator": {
            "python": platform.python_version(),
            "tokenizers": tokenizers.__version__,
            "jinja2": jinja2.__version__,
            "date_string": args.date_string,
        },
        "source": {
            "model": args.source or os.path.basename(args.model_dir.rstrip("/")),
            "corpus_sha256": sha256_file(args.corpus),
            "tokenizer_json_sha256": sha256_file(tokenizer_json),
            "tokenizer_config_sha256": sha256_file(tokenizer_config_path),
            "chat_template_sha256": sha256_text(chat_template(tokenizer_config)),
        },
        "require_llama_encoding": bool(args.require_llama_encoding),
        "replay": replay,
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
        f"{sum(len(v['ids']) for v in text_ref.values())} text ids"
    )


if __name__ == "__main__":
    main()
