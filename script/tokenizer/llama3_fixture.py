#!/usr/bin/env python3
"""Generate the synthetic Llama-3-style byte-level BPE fixture.

The full Llama-3 `tokenizer.json` is not available locally, so
`tokenizer/testdata/llama3-bpe` holds a small self-contained BPE tokenizer
whose pipeline mirrors Llama-3: the cl100k Split regex with a 3-digit cap, no
normalizer, byte-level decoder, `ignore_merges: true`, and added special
tokens. `reference.json` records Hugging Face `tokenizers` ids for a small set
of edge cases (whole-word ignore_merges hit, digit-cap split, contractions,
punctuation/newlines, whitespace, Unicode, special tokens).

This is test data only; the runtime stays pure Go and CGO-free.

Usage:
    python3 script/tokenizer/llama3_fixture.py [--out-dir tokenizer/testdata/llama3-bpe]
"""
import argparse
import json
import platform

try:
    import tokenizers
except ImportError as exc:  # pragma: no cover - operator setup error
    raise SystemExit(f"missing dependency: {exc}; install tokenizers")


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def build_tokenizer_doc():
    b2u = bytes_to_unicode()
    vocab = {}
    for b in range(256):
        vocab[b2u[b]] = b

    def add_tok(s):
        if s not in vocab:
            vocab[s] = len(vocab)
        return s

    merges = []

    def add_merge(a, b):
        if a not in vocab:
            add_tok(a)
        add_tok(a + b)
        merges.append([a, b])

    # "hello" is a whole vocab entry with no merge chain producing it, so
    # ignore_merges=true emits it directly while false would split it.
    add_tok("hello")
    add_merge("h", "e")
    add_tok("hel")
    add_tok("hell")
    add_merge(b2u[32], "h")
    add_merge(b2u[32] + "h", "e")
    add_merge(b2u[32] + "he", "l")
    add_merge(b2u[32] + "hel", "l")
    add_merge(b2u[32] + "hell", "o")
    add_merge("1", "2")
    add_merge("12", "3")
    add_merge("123", "4")
    add_merge("!", "!")
    add_merge("!!", "!")

    next_id = max(vocab.values()) + 1
    added = []
    for content in ("<|begin_of_text|>", "<|eot_id|>", "<|start_header_id|>"):
        added.append(
            {
                "id": next_id,
                "content": content,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
        )
        next_id += 1

    llama3_re = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|"
        r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    return {
        "version": "1.0",
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": llama3_re}, "behavior": "Isolated", "invert": False},
                {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
            ],
        },
        "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
        "post_processor": None,
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": True,
            "vocab": vocab,
            "merges": merges,
        },
    }


CASES = [
    ("plain", "hello world"),
    ("ignore-merges", "hello"),
    ("space-prefixed", " hello hello"),
    ("contractions", "I can't believe it's not butter; won't you?"),
    ("contraction-case", "DON'T 'S 'LL"),
    ("digits-cap", "1234 12 123 123456"),
    ("digits-mixed", "v2024.12.15 (x1234y)"),
    ("case", "CamelCase snake_case kebab-case SCREAMING_SNAKE"),
    ("punctuation-newlines", "a !!!\n\nb ???\r\nc"),
    ("whitespace", "   hello   \t\tworld\n\n\nx"),
    ("unicode", "café résumé 中文 😀 日本語"),
    ("nfc-distinct", "cafe\u0301 re\u0301sume\u0301"),
    ("special", "<|begin_of_text|>system<|eot_id|>hello"),
    ("special-embedded", "a<|eot_id|>b"),
    ("empty", ""),
]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="tokenizer/testdata/llama3-bpe")
    args = parser.parse_args()

    doc = build_tokenizer_doc()
    with open(f"{args.out_dir}/tokenizer.json", "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, separators=(",", ":"))

    tk = tokenizers.Tokenizer.from_file(f"{args.out_dir}/tokenizer.json")
    ref = {
        "schema": 1,
        "description": (
            "Synthetic Llama-3-style byte-level BPE reference: the real Llama-3 "
            "tokenizer.json is not present locally, so this fixture pins the cl100k "
            "digit-cap-3 Split regex, ignore_merges and no-normalizer pipeline against "
            "Hugging Face tokenizers."
        ),
        "generator": {"python": platform.python_version(), "tokenizers": tokenizers.__version__},
        "cases": {},
    }
    for cid, text in CASES:
        ids = tk.encode(text, add_special_tokens=False).ids
        ref["cases"][cid] = {"text": text, "ids": ids}
    with open(f"{args.out_dir}/reference.json", "w", encoding="utf-8") as f:
        json.dump(ref, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"wrote {args.out_dir}/tokenizer.json and reference.json ({len(CASES)} cases)")


if __name__ == "__main__":
    main()
