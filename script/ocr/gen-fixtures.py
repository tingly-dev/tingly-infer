#!/usr/bin/env python3
"""Generate the committed OCR eval fixtures in eval/fixtures/.

The images are plain black text on white so a vision-language model can read
them without layout ambiguity. They are committed to the repository; this
script only documents and reproduces them. Run it from the repository root:

    python3 -I script/ocr/gen-fixtures.py

Requirements: Pillow (tested with 13.0.0) and the fonts named below. On Debian
and Ubuntu they come from fonts-dejavu-core and fonts-droid-fallback; on other
systems pass --latin-font/--cjk-font or edit the defaults. Output is
deterministic for a given Pillow and font version, so regenerating with a
different version will change the PNG bytes even when the text is identical.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "eval" / "fixtures"

LATIN_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
CJK_FONT = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"

WIDTH, HEIGHT = 640, 360
MARGIN = 36
FONT_SIZE = 30
LINE_GAP = 10

INVOICE_EN = [
    "INVOICE",
    "Invoice No: A-1024",
    "Date: 2026-12-21",
    "Item: Widget",
    "Qty: 3",
    "Total: 42.50 USD",
    "Thank you!",
]

RECEIPT_ZH = [
    "收据",
    "订单编号：A-1024",
    "商品：键盘",
    "数量：2",
    "合计：42.50 元",
    "谢谢惠顾",
]

TABLE = [
    ("Item", "Qty", "Price"),
    ("Widget", "3", "12.50"),
    ("Gadget", "1", "30.00"),
]


def canvas() -> Image.Image:
    return Image.new("RGB", (WIDTH, HEIGHT), "white")


def draw_lines(lines: list[str], font_path: str, out: Path, name: str) -> None:
    img = canvas()
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(font_path, FONT_SIZE)
    y = MARGIN
    for line in lines:
        draw.text((MARGIN, y), line, fill="black", font=font)
        y += FONT_SIZE + LINE_GAP
    img.save(out / name, optimize=False)


def draw_mixed(lines: list[str], latin_path: str, cjk_path: str, out: Path, name: str) -> None:
    """Draw mixed CJK/ASCII text.

    DroidSansFallbackFull covers CJK but not Latin digits, so each line is
    drawn character by character: ASCII uses the Latin font and everything
    else uses the CJK font. This keeps both scripts legible in one image.
    """
    img = canvas()
    draw = ImageDraw.Draw(img)
    latin = ImageFont.truetype(latin_path, FONT_SIZE)
    cjk = ImageFont.truetype(cjk_path, FONT_SIZE)
    y = MARGIN
    for line in lines:
        x = float(MARGIN)
        for ch in line:
            font = latin if ord(ch) < 128 else cjk
            draw.text((x, y), ch, fill="black", font=font)
            x += draw.textlength(ch, font=font)
        y += FONT_SIZE + LINE_GAP
    img.save(out / name, optimize=False)


def draw_table(out: Path) -> None:
    img = canvas()
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(LATIN_FONT, FONT_SIZE)
    columns = (MARGIN, 300, 440, 570)
    row_height = FONT_SIZE + 20
    top = 40
    # Grid lines make the row and column structure explicit to the model.
    for row in range(len(TABLE) + 1):
        y = top + row * row_height
        draw.line([(MARGIN, y), (columns[-1], y)], fill="black", width=2)
    for x in columns:
        draw.line([(x, top), (x, top + len(TABLE) * row_height)], fill="black", width=2)
    for row, cells in enumerate(TABLE):
        for col, cell in enumerate(cells):
            y = top + row * row_height + 10
            draw.text((columns[col] + 10, y), cell, fill="black", font=font)
    img.save(out / "ocr-table.png", optimize=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latin-font", default=LATIN_FONT)
    parser.add_argument("--cjk-font", default=CJK_FONT)
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for path in (args.latin_font, args.cjk_font):
        if not Path(path).is_file():
            print(f"missing font: {path}", file=sys.stderr)
            return 1

    draw_lines(INVOICE_EN, args.latin_font, out, "ocr-invoice-en.png")
    draw_mixed(RECEIPT_ZH, args.latin_font, args.cjk_font, out, "ocr-receipt-zh.png")
    draw_table(out)
    for name in ("ocr-invoice-en.png", "ocr-receipt-zh.png", "ocr-table.png"):
        print(f"wrote {out / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
