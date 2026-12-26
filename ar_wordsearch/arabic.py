"""B1: Arabic letters (28 isolated forms), classical CV only.

Two steps: (1) Connected Components split each cell into BODY and DOTS;
the body is template-matched (NCC); (2) the number of dots and their side
(above / below) picks the letter among those sharing that body.
Same interface as LetterReader, so the tracker / search / AR are reused.
Rebuild templates from this PC's fonts:  python -m ar_wordsearch.arabic
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .reader import LetterReader, ReaderConfig, _znorm, aspect_ratio, normalize_glyph

AR_LETTERS = "ابتثجحخدذرزسشصضطظعغفقكلمنهويةء"   # 28 + ة ء (common on worksheets)
ABOVE = {"ت": 2, "ث": 3, "خ": 1, "ذ": 1, "ز": 1, "ش": 3, "ض": 1, "ظ": 1, "غ": 1,
         "ف": 1, "ق": 2, "ن": 1, "ة": 2}
BELOW = {"ب": 1, "ج": 1, "ي": 2}
DOTS = {c: (ABOVE.get(c, BELOW.get(c, 0)), 1 if c in ABOVE else -1 if c in BELOW else 0)
        for c in AR_LETTERS}
# step 1 picks one of these body families, step 2 picks the letter by its dots
GROUPS = ["ا", "بتثني", "جحخ", "دذ", "رز", "سش", "صض", "طظ", "عغ", "فق", "ك", "ل", "م", "هة", "و", "ء"]
PATH = Path(__file__).with_name("templates") / "templates_arabic.npz"
_NORM = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي",
                       "ؤ": "و", "ئ": "ي"})


def parse_arabic_words(text: str):
    """One word per line (UTF-8); hamza forms folded, diacritics dropped."""
    words, dups = [], []
    for line in text.splitlines():
        if line.strip().startswith("#"):
            continue
        w = "".join(c for c in line.translate(_NORM) if c in AR_LETTERS)
        if len(w) >= 2:
            (dups if w in words else words).append(w)
    return words, dups


def split_dots(mask):
    """mask -> (body mask cropped, number of dots, side: +1 above, -1 below, 0)."""
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n < 2:
        return mask, 0, 0
    main = 1 + int(np.argmax(st[1:, 4]))
    limit = 0.65 * max(st[main, 2], st[main, 3])
    dots = [i for i in range(1, n) if i != main and max(st[i, 2], st[i, 3]) < limit
            and st[i, 4] / (st[i, 2] * st[i, 3]) > 0.45]
    body = ((lab > 0) & ~np.isin(lab, dots)).astype(np.uint8) * 255
    ys, xs = np.nonzero(body)
    crop = body[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    if not dots:
        return crop, 0, 0
    # stroke width of the body = the measuring unit for the dot cluster
    d = cv2.distanceTransform(cv2.copyMakeBorder(body, 1, 1, 1, 1, cv2.BORDER_CONSTANT),
                              cv2.DIST_L2, 3)
    unit = max(2.0, 2 * float(np.percentile(d[d > 0], 90)))
    x0, y0 = st[dots, 0].min(), st[dots, 1].min()
    w = (st[dots, 0] + st[dots, 2]).max() - x0
    h = (st[dots, 1] + st[dots, 3]).max() - y0
    if len(dots) >= 3 or (w > 1.7 * unit and h > 1.7 * unit):
        count = 3
    else:                                   # two dots may touch: use the width
        count = 2 if len(dots) == 2 or w > 1.7 * unit else 1
    side = 1 if y0 + h / 2 < ys.mean() else -1
    return crop, count, side


class ArabicReader(LetterReader):
    n_letters = len(AR_LETTERS)

    def __init__(self, cfg: ReaderConfig | None = None, path: Path = PATH):
        self.cfg = cfg or ReaderConfig()
        d = np.load(path)
        self.labels = d["labels"]
        self.aspect = d["aspect"]
        self.T = _znorm(d["glyphs"].reshape(len(self.labels), -1).astype(np.float32))

    def cell_glyphs(self, warped_bin, rows, cols, cp):
        """Like the English reader, but small off-centre pieces (dots) are kept."""
        m = int(round(self.cfg.crop_margin * cp))
        pad = cv2.copyMakeBorder(warped_bin, m, m, m, m, cv2.BORDER_CONSTANT, value=0)
        out = []
        for r in range(rows):
            for c in range(cols):
                crop = pad[r * cp:(r + 1) * cp + 2 * m, c * cp:(c + 1) * cp + 2 * m]
                n, lab, st, cen = cv2.connectedComponentsWithStats(crop, connectivity=8)
                half = crop.shape[0] / 2
                keep = [i for i in range(1, n) if st[i, 4] >= max(3, 0.0008 * crop.size)
                        and np.abs(cen[i] - half).max() <= 0.78 * half
                        and max(st[i, 2], st[i, 3]) <= cp]
                if not keep or st[keep, 4].max() < 0.006 * crop.size:
                    out.append(None)
                    continue
                g = np.isin(lab, keep).astype(np.uint8) * 255
                ys, xs = np.nonzero(g)
                out.append(g[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
        return out

    def score_masks(self, masks, rotation=0, feature_scale=1.0):
        out = np.full((len(masks), self.n_letters), -1.0, np.float32)
        for i, mk in enumerate(masks):
            if mk is None:
                continue
            body, count, side = split_dots(np.ascontiguousarray(np.rot90(mk, rotation)))
            ncc = self.T @ _znorm(normalize_glyph(body).ravel())
            ncc = ncc - 0.12 * np.abs(np.log(aspect_ratio(body) / self.aspect))
            body_score = np.array([ncc[self.labels == li].max() for li in range(self.n_letters)])
            family = GROUPS[int(np.argmax([max(body_score[AR_LETTERS.index(c)] for c in g)
                                           for g in GROUPS]))]        # step 1: body only
            for li, ch in enumerate(AR_LETTERS):                     # step 2: dots
                want, where = DOTS[ch]
                pen = 0.18 * min(abs(count - want), 2) + (0.2 if count and want and side != where else 0)
                out[i, li] = body_score[li] - pen - (0 if ch in family else 0.5)
        return out

    @staticmethod
    def to_readings(scores):
        from .reader import Reading
        res = []
        for s in scores:
            if s.max() <= -1.0:
                res.append(Reading("?", 0.0, 0.0, []))
                continue
            top = [(AR_LETTERS[i], float(s[i])) for i in np.argsort(-s)[:3]]
            res.append(Reading(top[0][0], top[0][1], top[0][1] - top[1][1], top))
        return res


# ------------------------------------------------------------------ fonts
FONT_NAMES = ["arial.ttf", "tahoma.ttf", "times.ttf", "segoeui.ttf", "DejaVuSans.ttf",
              "DejaVuSans-Bold.ttf", "DejaVuSansMono.ttf", "NotoNaskhArabic-Regular.ttf",
              "NotoSansArabic-Regular.ttf", "Amiri-Regular.ttf"]


def find_fonts():
    roots = [Path("C:/Windows/Fonts"), Path("/usr/share/fonts"), Path("/Library/Fonts")]
    found = {p.name.lower(): p for r in roots if r.is_dir() for p in r.rglob("*.ttf")}
    return [found[n.lower()] for n in FONT_NAMES if n.lower() in found]


def render(ch, font, size=96):
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("L", (size * 2, size * 2), 0)
    ImageDraw.Draw(img).text((size, size), ch, fill=255, font=ImageFont.truetype(str(font), size),
                             anchor="mm")
    a = (np.array(img) > 127).astype(np.uint8) * 255
    ys, xs = np.nonzero(a)
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def build(path=PATH):
    fonts = find_fonts()
    glyphs, labels, aspect = [], [], []
    for f in fonts:
        for li, ch in enumerate(AR_LETTERS):
            body = split_dots(render(ch, f))[0]
            glyphs.append(normalize_glyph(body))
            labels.append(li)
            aspect.append(aspect_ratio(body))
    np.savez_compressed(path, glyphs=np.float32(glyphs), labels=labels, aspect=np.float32(aspect))
    print(f"{len(fonts)} fonts -> {path}:", ", ".join(f.name for f in fonts))


def draw_letters(view, readings, cp):
    """Arabic letters on the 'letters read' view (cv2.putText cannot)."""
    fonts = find_fonts()
    if not fonts:
        return view
    for r, row in enumerate(readings):
        for c, rd in enumerate(row):
            if rd.letter == "?":
                continue
            g = render(rd.letter, fonts[0], cp // 2)
            y, x = r * cp + (cp - g.shape[0]) // 2, c * cp + (cp - g.shape[1]) // 2
            roi = view[y:y + g.shape[0], x:x + g.shape[1]]
            roi[g[:roi.shape[0], :roi.shape[1]] > 0] = (0, 140, 255) if rd.uncertain else (0, 150, 0)
    return view


if __name__ == "__main__":
    build()
