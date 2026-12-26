"""B1: Arabic test sheet, then Arabic vs English accuracy per cell size and blur.
    python experiments/b1_arabic.py      (writes data/ and results/b1_*)
"""
import base64, csv, random, sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ar_wordsearch.arabic import AR_LETTERS, DOTS, ArabicReader, find_fonts, render, split_dots
from ar_wordsearch.reader import LETTERS, LetterReader
from ar_wordsearch.arabic import GROUPS
from ar_wordsearch.preprocess import binarize_otsu, normalize_background
from ar_wordsearch.solver import edge_blur_ratio

WORDS = ["كتاب", "قلم", "مدرسة", "شمس", "قمر", "بحر", "جبل", "نهر", "حديقة"]


def cell(ch, font, px):
    g = render(ch, font, 96)
    g = cv2.resize(g, None, fx=px / 130, fy=px / 130, interpolation=cv2.INTER_AREA)
    img = np.zeros((px, px), np.uint8)
    y, x = (px - g.shape[0]) // 2, (px - g.shape[1]) // 2
    img[max(y, 0):y + g.shape[0], max(x, 0):x + g.shape[1]] = g[:px, :px]
    return img


def sheet(font, n=12, cp=80):
    rnd = random.Random(1)
    grid = [[None] * n for _ in range(n)]
    words = list(WORDS)
    for w in words:                       # Arabic: horizontal words run right -> left
        while True:
            dr, dc = rnd.choice([(0, -1), (1, 0), (1, -1), (1, 1)])
            r, c = rnd.randrange(n), rnd.randrange(n)
            cells = [(r + dr * i, c + dc * i) for i in range(len(w))]
            if all(0 <= a < n and 0 <= b < n and grid[a][b] in (None, ch)
                   for (a, b), ch in zip(cells, w)):
                break
        for (a, b), ch in zip(cells, w):
            grid[a][b] = ch
    img = np.full((n * cp + 160, n * cp + 160), 255, np.uint8)
    for r in range(n):
        for c in range(n):
            grid[r][c] = grid[r][c] or rnd.choice(AR_LETTERS)
            y, x = 80 + r * cp, 80 + c * cp
            img[y:y + cp, x:x + cp] -= cell(grid[r][c], font, cp)
    cv2.rectangle(img, (74, 74), (85 + n * cp, 85 + n * cp), 0, 6)
    cv2.imwrite(str(ROOT / "data" / "arabic_sheet.png"), img)
    (ROOT / "data" / "arabic_sheet.grid.txt").write_text(
        "\n".join("".join(r) for r in grid), encoding="utf-8")
    (ROOT / "data" / "words_ar.txt").write_text("\n".join(WORDS), encoding="utf-8")


SIZES, BLURS = (48, 40, 32, 28, 24, 20, 16, 12), (0.0, 0.6, 1.0)


def read_cells(rd, letters, font, px, blur, seed):
    """All letters on one printed sheet, then the SAME binarisation as build_grid."""
    cols, rows = 7, -(-len(letters) // 7)
    gray = np.full((rows * px, cols * px), 225.0, np.float32)
    for i, ch in enumerate(letters):
        r, c = divmod(i, cols)
        gray[r * px:(r + 1) * px, c * px:(c + 1) * px] -= cell(ch, font, px) * (185 / 255)
    if blur:
        gray = cv2.GaussianBlur(gray, (0, 0), blur)
    gray += np.random.default_rng(seed).normal(0, 3, gray.shape)
    warped = cv2.resize(np.clip(gray, 0, 255).astype(np.uint8), (cols * 48, rows * 48),
                        interpolation=cv2.INTER_CUBIC)
    masks = rd.cell_glyphs(binarize_otsu(normalize_background(warped, 25)), rows, cols, 48)
    masks = masks[:len(letters)]
    scale = rd.feature_scale(edge_blur_ratio(warped, 24))
    pred = [x.letter for x in rd.to_readings(rd.score_masks(masks, 0, scale))]
    return masks, pred


def matrix_png(path, letters, pairs, font, s=26):
    n = len(letters)
    m = np.zeros((n, n + 1))                         # last column = unreadable
    for a, b in pairs:
        m[letters.index(a), letters.index(b) if b in letters else n] += 1
    img = np.full(((n + 1) * s, (n + 2) * s, 3), 255, np.uint8)

    def label(ch, x, y):
        g = render(ch, font, 18)[:s, :s]
        oy, ox = y + (s - g.shape[0]) // 2, x + (s - g.shape[1]) // 2
        img[oy:oy + g.shape[0], ox:ox + g.shape[1]][g > 0] = 0

    for i, ch in enumerate(letters + "?"):
        label(ch, (i + 1) * s, 0)
        if i < n:
            label(ch, 0, (i + 1) * s)
    for r in range(n):
        for c in range(n + 1):
            v = m[r, c] / max(m[r].sum(), 1)
            x, y = (c + 1) * s, (r + 1) * s
            base = (150, 70, 20) if r == c else (30, 30, 200)
            k = min(1.0, v * (1 if r == c else 3))
            color = tuple(int(255 + (b - 255) * k) for b in base)
            cv2.rectangle(img, (x, y), (x + s, y + s), color, -1)
            cv2.rectangle(img, (x, y), (x + s, y + s), (215, 215, 215), 1)
            if r != c and m[r, c]:
                cv2.putText(img, str(int(m[r, c])), (x + 4, y + 18), 0, 0.4, (0, 0, 0), 1)
    cv2.imencode(".png", img)[1].tofile(str(path))


def write_report(out, rows, pairs, fonts):
    acc = {(r[0], r[1], r[2]): r[3] for r in rows}

    def smallest(name):
        ok = None
        for px in SIZES:                            # must hold at all larger sizes too
            if min(acc[name, px, b] for b in BLURS[:1]) < 0.95:
                break
            ok = px
        return ok

    dot_ok = None
    for px in SIZES:
        d = [r[4] for r in rows if r[0] == "arabic" and r[1] == px and r[2] == 0]
        if d[0] > 0.05:
            break
        dot_ok = px
    wrong = [(a, b) for a, b in pairs["arabic"] if a != b]
    same = sum(any(a in g and b in g for g in GROUPS) for a, b in wrong)
    top = "، ".join(f"{a} ← {b} ({n})" for (a, b), n in Counter(wrong).most_common(8))
    table = "".join(
        f"<tr><td>{px}</td>" + "".join(
            f"<td>{acc[n, px, b]:.1%}</td>" for b in BLURS for n in ("arabic", "english")) + "</tr>"
        for px in SIZES)
    heads = "".join(f"<th>عربي σ={b}</th><th>إنكليزي σ={b}</th>" for b in BLURS)
    img = lambda f: "data:image/png;base64," + base64.b64encode((out / f).read_bytes()).decode()
    html = f"""<!doctype html><html lang="ar" dir="rtl"><meta charset="utf-8"><title>B1 report</title>
<style>body{{font-family:"Segoe UI",Tahoma,Arial;max-width:900px;margin:auto;padding:16px;line-height:1.7}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #999;padding:3px;text-align:center}}
img{{max-width:100%;direction:ltr}}</style>
<h1>B1: دعم الحروف العربية</h1>
<h2>الطريقة</h2><p>تفصل Connected Components جسم الحرف عن نقاطه. المرحلة الأولى: مطابقة الجسم مع القوالب (NCC)
لاختيار عائلة الحرف. المرحلة الثانية: اختيار الحرف داخل العائلة حسب عدد النقاط وموضعها. تُقرأ الكلمات
بالاتجاهات الثمانية، ومنها من اليمين إلى اليسار.</p>
<h2>ظروف التجربة</h2><p>صور مولّدة بالحاسوب لا صور كاميرا، بخطوط القوالب نفسها
({", ".join(f.name for f in fonts)})، مع ضجيج خفيف و Gaussian Blur، ثم نفس التحويل الثنائي المستعمل في
المشروع. لذلك الأرقام متفائلة مقارنة بالورق المطبوع.</p>
<h2>الدقة حسب حجم الخلية (px)</h2><table><tr><th>الحجم</th>{heads}</tr>{table}</table>
<h2>أصغر حجم خلية (بدون Blur)</h2><p>تبقى النقاط معدودة بشكل صحيح (خطأ لا يتجاوز 5%) حتى
<b>{dot_ok} px</b>. دقة 95% على الأقل: العربي حتى <b>{smallest("arabic")} px</b>، والإنكليزي حتى
<b>{smallest("english")} px</b>.</p>
<h2>الأخطاء</h2><p>من أصل {len(wrong)} خطأ عربي في كل الظروف، {same} خطأ ({same / max(len(wrong), 1):.0%})
بقي داخل عائلة الجسم نفسها، أي أن الفرق في النقاط فقط. الباقي خطأ في الجسم أو خلية غير مقروءة (?).
أكثر الأخطاء (الصحيح ← المقروء): {top}.</p>
<h2>Confusion Matrix (مجموع كل الظروف)</h2><p>الصفوف: الحرف الصحيح. الأعمدة: الحرف المقروء.</p>
<h3>العربي</h3><img src="{img("b1_matrix_arabic.png")}">
<h3>الإنكليزي</h3><img src="{img("b1_matrix_english.png")}">
</html>"""
    (ROOT / "docs" / "B1_report.html").write_text(html, encoding="utf-8")
    print("dots ok down to", dot_ok, "| 95%: ar", smallest("arabic"), "en", smallest("english"),
          "| same-family errors", same, "/", len(wrong))


def main():
    fonts = find_fonts()
    sheet(fonts[0])
    readers = {"arabic": (ArabicReader(), AR_LETTERS), "english": (LetterReader(), LETTERS)}
    out = ROOT / "results"
    rows, pairs = [], {"arabic": [], "english": []}
    for name, (rd, letters) in readers.items():
        for px in SIZES:
            for blur in BLURS:
                got, dots = [], []
                for i, f in enumerate(fonts):
                    masks, pred = read_cells(rd, letters, f, px, blur, i)
                    got += list(zip(letters, pred))
                    if name == "arabic":
                        dots += [m is None or split_dots(m)[1] != DOTS[t][0]
                                 for m, t in zip(masks, letters)]
                pairs[name] += got
                rows.append([name, px, blur, round(float(np.mean([a == b for a, b in got])), 3),
                             round(float(np.mean(dots)), 3) if dots else ""])
        matrix_png(out / f"b1_matrix_{name}.png", letters, pairs[name], fonts[0])
    with open(out / "b1_accuracy.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([["alphabet", "cell_px", "blur_sigma", "accuracy", "dot_errors"], *rows])
    write_report(out, rows, pairs, fonts)


if __name__ == "__main__":
    main()
