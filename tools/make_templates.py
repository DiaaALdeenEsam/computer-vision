"""Build the letter templates (A-Z x several fonts) used by the reader.

    pip install pillow                      # only needed for this tool
    python tools/make_templates.py

Each letter is rendered big in each font, binarised, and passed through
EXACTLY the same extract_glyph + normalize_glyph functions that the reader
applies to camera cells, so templates and cells are directly comparable.
Output: ar_wordsearch/templates/templates.npz (+ a preview PNG).

Fonts: for each font the first existing file is used, so the same list
works on Windows and Linux. You can add your own with --font path.ttf.

Merged set (what the reader ships with): the 8 fonts rendered here plus the
8 Linux look-alikes stored in templates_linux.npz (they cannot be rendered on
Windows, so they are copied from that file):

    python tools/make_templates.py --merge ar_wordsearch/templates/templates_linux.npz

--out writes elsewhere (default: ar_wordsearch/templates/templates.npz).
The .npz records every font ("fonts", "font_idx") and the merged files
("merged_from").
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ar_wordsearch.reader import (GLYPH, LETTERS, TEMPLATES_PATH, aspect_ratio,  # noqa: E402
                                  count_holes, extract_glyph, normalize_glyph, stems)

WIN = "C:/Windows/Fonts/"
LNX = "/usr/share/fonts/truetype/"
# name -> candidate files (Windows first, then a Linux font with the same look)
TEMPLATE_FONTS = {
    "Arial Bold":        [WIN + "arialbd.ttf", LNX + "liberation/LiberationSans-Bold.ttf"],
    "Arial":             [WIN + "arial.ttf", LNX + "liberation/LiberationSans-Regular.ttf"],
    "Verdana Bold":      [WIN + "verdanab.ttf", LNX + "dejavu/DejaVuSans-Bold.ttf"],
    "Consolas Bold":     [WIN + "consolab.ttf", LNX + "dejavu/DejaVuSansMono-Bold.ttf"],
    "Tahoma Bold":       [WIN + "tahomabd.ttf", LNX + "freefont/FreeSansBold.ttf"],
    "Courier New Bold":  [WIN + "courbd.ttf", LNX + "liberation/LiberationMono-Bold.ttf"],
    "Times Bold":        [WIN + "timesbd.ttf", LNX + "dejavu/DejaVuSerif-Bold.ttf"],
    "Arial Narrow Bold": [WIN + "ARIALNB.TTF", LNX + "liberation/LiberationSansNarrow-Bold.ttf"],
}


def render_letter(font: ImageFont.FreeTypeFont, ch: str, canvas: int = 180) -> np.ndarray:
    """Letter in black on white, centred on a square canvas -> binary (ink=255)."""
    img = Image.new("L", (canvas, canvas), 255)
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = d.textbbox((0, 0), ch, font=font)
    d.text(((canvas - (x1 - x0)) / 2 - x0, (canvas - (y1 - y0)) / 2 - y0), ch, font=font, fill=0)
    return (np.array(img) < 128).astype(np.uint8) * 255


KEYS = ("glyphs", "labels", "holes", "aspect", "stems", "font_idx")


def merge_sets(a: dict, b: dict) -> dict:
    """Append template set b to a: font_idx of b shifted after a's fonts,
    font names concatenated. A font present in both (same name) is an error:
    it would get twice the weight in the best-over-fonts score."""
    dup = set(map(str, a["fonts"])) & set(map(str, b["fonts"]))
    if dup:
        raise ValueError(f"fonts in both sets: {sorted(dup)}")
    out = {k: np.concatenate([a[k], b[k] + (len(a["fonts"]) if k == "font_idx" else 0)]) for k in KEYS}
    out["fonts"] = np.concatenate([np.asarray(a["fonts"]), np.asarray(b["fonts"])])
    return out


def load_set(path) -> dict:
    d = np.load(path)
    return {k: d[k] for k in KEYS + ("fonts",)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--font", action="append", default=[], help="extra .ttf/.otf file")
    ap.add_argument("--size", type=int, default=110, help="render size in px")
    ap.add_argument("--merge", action="append", default=[],
                    help="existing templates .npz to append (e.g. templates_linux.npz)")
    ap.add_argument("--out", default=str(TEMPLATES_PATH), help="output .npz")
    args = ap.parse_args(argv)
    out_path = Path(args.out)

    fonts = []
    for name, paths in TEMPLATE_FONTS.items():
        path = next((p for p in paths if Path(p).exists()), None)
        if path:
            fonts.append((name, path))
        else:
            print(f"  skip {name}: no file found")
    fonts += [(Path(p).stem, p) for p in args.font]
    if len(fonts) < 4:
        sys.exit("need at least 4 fonts (project requirement)")

    glyphs, labels, holes, aspect, stem, font_idx = [], [], [], [], [], []
    for fi, (name, path) in enumerate(fonts):
        font = ImageFont.truetype(path, args.size)
        for li, ch in enumerate(LETTERS):
            mask = extract_glyph(render_letter(font, ch))
            if mask is None:
                print(f"  {name}: cannot render {ch}")
                continue
            glyphs.append((normalize_glyph(mask) * 255).astype(np.uint8))
            labels.append(li)
            holes.append(count_holes(mask))
            aspect.append(aspect_ratio(mask))
            stem.append(stems(mask))
            font_idx.append(fi)
        print(f"  {name:18s} <- {path}")

    hole_table = {LETTERS[l]: h for l, h in zip(labels, holes) if font_idx[labels.index(l)] == 0}
    s = {"glyphs": np.array(glyphs), "labels": np.array(labels), "holes": np.array(holes),
         "aspect": np.array(aspect, np.float32), "stems": np.array(stem, np.float32),
         "font_idx": np.array(font_idx), "fonts": np.array([f"{n} ({Path(p).stem})" for n, p in fonts])}
    for m in args.merge:
        s = merge_sets(s, load_set(m))
        print(f"  + {m}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **s, merged_from=np.array([Path(m).name for m in args.merge], dtype=str))

    # preview: one row per font
    rows = []
    for fi in range(len(s["fonts"])):
        row = [g for g, f in zip(s["glyphs"], s["font_idx"]) if f == fi]
        rows.append(np.hstack(row + [np.zeros((GLYPH, GLYPH), np.uint8)] * (26 - len(row))))
    prev = 255 - np.vstack(rows)
    prev = cv2.resize(prev, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(out_path.with_name(out_path.stem + "_preview.png")), prev)
    print(f"{len(s['glyphs'])} templates from {len(s['fonts'])} fonts -> {out_path}")
    print("holes (first font):", hole_table)
    return out_path


if __name__ == "__main__":
    main()
