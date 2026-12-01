#!/usr/bin/env python
"""Draw the README figures: hero.svg (animated), hero-still.jpg (for reduced motion), results-{light,dark}.svg.

The hero is a real H&E field, not challenge data: CRC-Prim-HE-03 of Kather et al. 2016 (Mannheim, CC BY 4.0, doi
10.5281/zenodo.53169). Every value in it is what this project's code returned for that field; pipeline_data.py computes
them into gate.json and pipeline.json. Drawing needs only Pillow:

  python assets/readme/make_art.py CRC-Prim-HE-03_APPLICATION.tif
"""
import base64
import csv
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"
INK, MUTED, RULE, PURPLE, ORANGE, YELLOW = "#1f2328", "#59636e", "#d1d9e0", "#5b2a9d", "#c2570c", "#ffe14d"

UM = 0.495                                   # um per pixel of the field
T, OFF, COLS = 517, (5000 - 9 * 517) // 2, 9  # as in pipeline_data.py: 256 um tiles on a 9 x 9 grid
ROW0, ROWS, TARGET = 0, 4, (2, 2)
W = 1200
TS = W / COLS                                # a tile on the canvas
H = round(ROWS * TS)
LOOP = 40.0                                  # seconds
MOVE, OUT = "cubic-bezier(.645,.045,.355,1)", "cubic-bezier(.215,.61,.355,1)"

# The script of the animation: start times in seconds.
GRID, SCAN, SCANNED, ZOOM, CLOSE = 1.8, 3.0, 8.4, 10.6, 12.8
NUC, LYM, EPI, FEAT, BACK = 14.4, 17.2, 19.4, 21.6, 25.0
PANEL, STACK, ROWSIN, MEAN, SCORE, END = 27.2, 28.2, 29.8, 33.0, 34.8, 38.6


class Css:
    """Keyframes written in seconds. Every animation lasts the whole loop, so they stay in step."""

    def __init__(self):
        self.rules, self.seen = [], {}

    def add(self, points):
        """points: (second, declarations[, easing to the next point]) -> class name"""
        body = "".join(f"{100 * p[0] / LOOP:.2f}%{{{p[1]}{';animation-timing-function:' + p[2] if len(p) > 2 else ''}}}"
                       for p in points)
        if body not in self.seen:
            n = self.seen[body] = f"k{len(self.seen)}"
            self.rules.append(f"@keyframes {n}{{{body}}}.{n}{{animation:{n} {LOOP:g}s linear infinite}}")
        return self.seen[body]

    def show(self, a, b, rise=.35, fall=.3, level=1):
        return self.add([(0, "opacity:0"), (a, "opacity:0", OUT), (a + rise, f"opacity:{level}"), (b, f"opacity:{level}", OUT),
                         (b + fall, "opacity:0"), (LOOP, "opacity:0")])


def jpeg(im, quality):
    b = io.BytesIO()
    im.save(b, "JPEG", quality=quality, optimize=True, progressive=True)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def path(polys, dx, dy, k):
    return "".join("M" + "L".join(f"{dx + x * k:.1f} {dy + y * k:.1f}" for x, y in q) + "Z" for q in polys)


def caption(cls, text, width):
    return (f'<g class="{cls}"><rect x="20" y="{H - 60}" width="{width}" height="40" rx="3" fill="#fff"/>'
            f'<text x="34" y="{H - 33}" font-size="20" fill="{INK}">{text}</text></g>')


def scalebar(cls, um, px):
    x1, x0 = W - 34, W - 34 - px
    return (f'<g class="{cls}"><rect x="{x0 - 14:.1f}" y="{H - 66}" width="{px + 28:.1f}" height="46" rx="3" fill="#fff"/>'
            f'<text x="{(x0 + x1) / 2:.1f}" y="{H - 44}" font-size="17" text-anchor="middle" fill="{INK}">{um} µm</text>'
            f'<path d="M{x0:.1f} {H - 33}H{x1}" stroke="{INK}" stroke-width="3"/></g>')


def mix(z):
    """Diverging colour of a standardised value: orange below, grey at 0, purple above."""
    t = max(-1, min(1, z / 2.5))
    a, b = (236, 238, 241), tuple(int((PURPLE if t > 0 else ORANGE)[k:k + 2], 16) for k in (1, 3, 5))
    return "#%02x%02x%02x" % tuple(round(u + (v - u) * abs(t)) for u, v in zip(a, b))


def strip(values, x, y, cw, h):
    """One embedding as a row of cells; cells of one (quantised) colour share a path."""
    by = {}
    for n, v in enumerate(values):
        by.setdefault(mix(round(v * 2) / 2), []).append(f"M{x + n * cw:.1f} {y:.1f}h{cw:.2f}v{h}h-{cw:.2f}z")
    return "".join(f'<path fill="{c}" d="{"".join(d)}"/>' for c, d in by.items())


def load(tif):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    g, d = (json.loads((HERE / f).read_text()) for f in ("gate.json", "pipeline.json"))
    assert Path(tif).name == g["field"], g["field"]
    crop = Image.open(tif).convert("RGB").crop((OFF, OFF + ROW0 * T, OFF + COLS * T, OFF + (ROW0 + ROWS) * T))
    p = [[g["p_tumour"][(ROW0 + j) * 9 + i] for i in range(COLS)] for j in range(ROWS)]
    return crop, p, d


def hero(tif):
    from PIL import Image
    crop, p, d = load(tif)
    css, s = Css(), TS / T
    kept = [(k // 9 - ROW0, k % 9) for k in d["kept"]]
    assert kept == [(j, i) for j in range(ROWS) for i in range(COLS) if p[j][i] >= .5]
    tr, tc = TARGET
    tg = d["target"]
    n_nuc, n_lym = len(tg["nuclei"]), sum(n["lym"] for n in tg["nuclei"])

    # Camera
    k = ROWS / 1.3
    x0 = min(max((tc + .5) * TS - W / k / 2, 0), W - W / k)
    y0 = min(max((tr + .5) * TS - H / k / 2, 0), H - H / k)
    near, far = f"transform:translate({-k * x0:.2f}px,{-k * y0:.2f}px) scale({k:.4f})", "transform:translate(0px,0px) scale(1)"
    cam = css.add([(0, far), (ZOOM, far, MOVE), (CLOSE, near), (BACK, near, MOVE), (PANEL, far), (LOOP, far)])
    box = [round(v / s) for v in (x0, y0, x0 + W / k, y0 + H / k)]
    close = crop.crop(box)
    close_img = css.add([(0, "opacity:0"), (ZOOM + .4, "opacity:0"), (ZOOM + 1.2, "opacity:1"), (PANEL - .8, "opacity:1"),
                         (PANEL - .2, "opacity:0"), (LOOP, "opacity:0")])

    # The gate: a frame visits each tile, its P(tumour) appears, and the tile fades if it is rejected.
    n, dt = ROWS * COLS, (SCANNED - SCAN) / (ROWS * COLS)
    veils, nums, frame = [], [], [(0, "opacity:0;transform:translate(0px,0px)"), (SCAN - .01, "opacity:0;transform:translate(0px,0px)")]
    for q in range(n):
        j, i = divmod(q, COLS)
        t = SCAN + q * dt
        at = f"opacity:1;transform:translate({i * TS:.2f}px,{j * TS:.2f}px)"
        frame += [(t, at), (t + dt - .01, at)]
        ok = p[j][i] >= .5
        if not ok:
            v = css.add([(0, "opacity:0"), (t + dt * .5, "opacity:0", OUT), (t + dt * .5 + .4, "opacity:1"),
                         (END, "opacity:1", OUT), (END + .7, "opacity:0"), (LOOP, "opacity:0")])
            veils.append(f'<rect class="{v}" x="{i * TS:.2f}" y="{j * TS:.2f}" width="{TS + .3:.2f}" height="{TS + .3:.2f}" fill="#fff" fill-opacity=".82"/>')
        c = css.show(t + .05, ZOOM - .3, .15)
        style = 'fill="#fff" stroke="#2b1030" stroke-opacity=".75" stroke-width="3.5" paint-order="stroke"' if ok else f'fill="{MUTED}"'
        nums.append(f'<text class="{c}" x="{i * TS + 9:.1f}" y="{j * TS + 25:.1f}" font-size="18" font-weight="600" {style}>{p[j][i]:.2f}</text>')
    frame += [(SCANNED + .1, frame[-1][1].replace("opacity:1", "opacity:0")), (LOOP, frame[-1][1].replace("opacity:1", "opacity:0"))]
    frame_cls = css.add(frame)
    grid = "".join(f"M{i * TS:.2f} 0V{H}" for i in range(1, COLS)) + "".join(f"M0 {j * TS:.2f}H{W}" for j in range(1, ROWS))
    grid_cls = css.show(GRID, END, .6, .6, .55)

    # Segmentation of the visited tile
    ox, oy, u = tc * TS, tr * TS, TS / 224
    order = sorted(tg["nuclei"], key=lambda q: sum(y for _, y in q["poly"]) / len(q["poly"]))
    seg, batches = [], 12
    for b in range(batches):
        part = order[b * len(order) // batches:(b + 1) * len(order) // batches]
        c = css.show(NUC + b * .12, BACK, .25)
        seg.append(f'<path class="{c}" d="{path([q["poly"] for q in part], ox, oy, u)}" fill="none" stroke="#fff" stroke-width="1.6" vector-effect="non-scaling-stroke"/>')
        lym = [q["poly"] for q in part if q["lym"]]
        if lym:
            c = css.show(LYM + b * .1, BACK, .25)
            seg.append(f'<path class="{c}" d="{path(lym, ox, oy, u)}" fill="{YELLOW}" fill-opacity=".85" stroke="{YELLOW}" stroke-width="1.2" vector-effect="non-scaling-stroke"/>')
    seg.insert(0, f'<path class="{css.show(EPI, BACK, .7)}" d="{path(tg["epithelium"], ox, oy, u)}" fill="#4cc9f0" fill-opacity=".1" '
               f'fill-rule="evenodd" stroke="#4cc9f0" stroke-width="1.8" stroke-linejoin="round" vector-effect="non-scaling-stroke"/>')
    sq = css.show(CLOSE - .4, BACK)
    outside = css.show(NUC - .5, BACK, .6, .4)  # dims everything but the visited tile
    ring = f"M-10 -10H{W + 10}V{H + 10}H-10ZM{ox:.2f} {oy:.2f}v{TS:.2f}h{TS:.2f}v-{TS:.2f}z"
    f = tg["features"]
    rows = [("Lymphocytes, share of nuclei", f"{f['lymph_frac_nuclei']:.2f}"), ("… per mm² of epithelium", f"{f['til_epi_density']:,.0f}"),
            ("Lymphocyte spacing index", f"{f['lymph_clark_evans']:.2f}"), ("Epithelium, share of tissue", f"{f['epi_frac']:.2f}")]
    fx, fy, fw = W - 376, 24, 356
    feats = [f'<g class="{css.show(FEAT, BACK, .4)}"><rect x="{fx}" y="{fy}" width="{fw}" height="{len(rows) * 34 + 62}" rx="3" fill="#fff"/>']
    for q, (a, b) in enumerate(rows):
        feats.append(f'<text x="{fx + 16}" y="{fy + 34 + q * 34}" font-size="18" fill="{INK}">{a}</text>'
                     f'<text x="{fx + fw - 16}" y="{fy + 34 + q * 34}" font-size="18" font-weight="600" text-anchor="end" fill="{INK}">{b}</text>')
    feats.append(f'<text x="{fx + 16}" y="{fy + 40 + len(rows) * 34}" font-size="16" fill="{MUTED}">This tile. The 116 features summarise all tiles.</text></g>')

    # Encoder panel: the kept tiles leave the slide, become embeddings, then their mean, then one score.
    panel = css.add([(0, "opacity:0"), (PANEL, "opacity:0"), (PANEL + .8, "opacity:1"), (END, "opacity:1", OUT), (END + .7, "opacity:0"), (LOOP, "opacity:0")])
    size, gap, gx, gy, per = 68, 6, 40, 134, 5
    thumbs = []
    for q, (j, i) in enumerate(kept):
        t = crop.crop((i * T, j * T, (i + 1) * T, (j + 1) * T)).resize((128, 128), Image.LANCZOS)
        a = f"transform:translate({i * TS:.2f}px,{j * TS:.2f}px) scale(1)"
        z = f"transform:translate({gx + q % per * (size + gap)}px,{gy + q // per * (size + gap)}px) scale({size / TS:.4f})"
        c = css.add([(0, a + ";opacity:0"), (PANEL - .05, a + ";opacity:0"), (PANEL, a + ";opacity:1"), (STACK, a + ";opacity:1", MOVE),
                     (STACK + 1.2, z + ";opacity:1"), (END, z + ";opacity:1", OUT), (END + .7, z + ";opacity:0"), (LOOP, z + ";opacity:0")])
        thumbs.append(f'<image class="{c} o" href="{jpeg(t, 72)}" width="{TS:.2f}" height="{TS:.2f}"/>')
    N = len(kept)
    ex, ew, rh, rg = 450, 390, 10, 4.7
    cw, total = ew / len(d["z_mean"]), N * (rh + rg) - rg
    mid, ey = gy + (4 * size + 3 * gap) / 2, gy + (4 * size + 3 * gap - total) / 2
    emb = []
    for q, z in enumerate(d["z"]):
        y = ey + q * (rh + rg)
        t = ROWSIN + q * .1
        a = css.add([(0, "transform:scaleX(0)"), (t, "transform:scaleX(0)", OUT), (t + .5, "transform:scaleX(1)"), (LOOP, "transform:scaleX(1)")])
        dy = mid - rh / 2 - y
        c = css.add([(0, "transform:translateY(0px);opacity:1"), (MEAN, "transform:translateY(0px);opacity:1", MOVE), (MEAN + 1, f"transform:translateY({dy:.1f}px);opacity:1"),
                     (MEAN + 1.25, f"transform:translateY({dy:.1f}px);opacity:0"), (LOOP, f"transform:translateY({dy:.1f}px);opacity:0")])
        emb.append(f'<g class="{c}"><g class="{a}" style="transform-origin:{ex}px 0">{strip(z, ex, y, cw, rh)}</g></g>')
    mean = css.show(MEAN + .95, END, .25)
    emb.append(f'<g class="{mean}">{strip(d["z_mean"], ex, mid - 13, cw, 26)}</g>')
    ax0, ax1 = 910, 1150
    sx = ax0 + d["score"] * (ax1 - ax0)
    dot = css.add([(0, f"transform:translateX({ax0 - sx:.1f}px);opacity:0"), (SCORE + .3, f"transform:translateX({ax0 - sx:.1f}px);opacity:0"),
                   (SCORE + .5, f"transform:translateX({ax0 - sx:.1f}px);opacity:1", MOVE), (SCORE + 1.6, "transform:translateX(0px);opacity:1"),
                   (END, "transform:translateX(0px);opacity:1", OUT), (END + .5, "transform:translateX(0px);opacity:0"), (LOOP, "transform:translateX(0px);opacity:0")])
    h1, h2, h3, h4 = css.show(STACK + .9, END), css.show(ROWSIN - .1, MEAN + .5), css.show(MEAN + .9, END), css.show(SCORE, END)
    txt = lambda c, x, y, t, size=19, w=600, fill=INK, anchor="start": f'<text class="{c}" x="{x}" y="{y}" font-size="{size}" font-weight="{w}" fill="{fill}" text-anchor="{anchor}">{t}</text>'
    side = [txt(h1, gx, 88, f"{N} kept tiles"), txt(h1, gx, 112, "a real patient has up to 50", 15, 400, MUTED),
            txt(h2, ex, 88, "Phikon, frozen"), txt(h2, ex, 112, "768 numbers per tile (every 8th shown)", 15, 400, MUTED),
            txt(h3, ex, 88, "Mean of the tiles"), txt(h3, ex, 112, "768 numbers for the patient", 15, 400, MUTED),
            txt(h4, ax0, 88, "Logistic regression"), txt(h4, ax0, 112, "one MSI score per patient", 15, 400, MUTED),
            f'<g class="{h4}"><path d="M{ax0} {mid}H{ax1}" stroke="{INK}" stroke-width="2"/><path d="M{ax0} {mid - 7}v14M{ax1} {mid - 7}v14" stroke="{INK}" stroke-width="2"/></g>',
            txt(h4, ax0, mid + 34, "0", 16, 400, MUTED, "middle"), txt(h4, ax1, mid + 34, "1", 16, 400, MUTED, "middle"),
            txt(h4, ax0 - 8, mid + 58, "MSS-like", 16, 400, MUTED), txt(h4, ax1 + 8, mid + 58, "MSI-like", 16, 400, MUTED, "end"),
            f'<g class="{dot}"><circle cx="{sx:.1f}" cy="{mid}" r="9" fill="{PURPLE}"/></g>',
            txt(css.show(SCORE + 1.5, END), f"{sx:.1f}", mid - 24, f"{d['score']:.2f}", 26, 700, INK, "middle"),
            txt(h4, gx, H - 34, "Model output for this field. Its true MSI status is unknown.", 16, 400, MUTED)]

    caps = [(GRID + .2, SCAN + .2, f"{n} tiles of 256 µm", 218), (SCAN + .6, SCANNED + .1, "Tumour gate: P(tumour) of each tile", 362),
            (SCANNED + .5, ZOOM - .2, f"The gate keeps {N} of {n}", 250), (CLOSE - .2, NUC - .4, f"P(tumour) = {p[tr][tc]:.2f}", 190),
            (NUC, LYM - .3, f"Model 1, run on every tissue tile: StarDist finds {n_nuc} nuclei", 572), (LYM, EPI - .3, f"{n_lym} called lymphocytes: small, round, dark", 408),
            (EPI, FEAT - .3, "Epithelium outlined", 214), (FEAT, BACK - .4, "Model 1: 116 features, elastic net", 336),
            (BACK + .4, PANEL + .2, "Model 2, run on the kept tiles: embeddings", 416)]
    labels = "".join(caption(css.show(a, b, .3, .2), t, w) for a, b, t, w in caps)
    bars = scalebar(css.add([(0, "opacity:1"), (ZOOM, "opacity:1"), (ZOOM + .3, "opacity:0"), (PANEL - .3, "opacity:0"), (PANEL, "opacity:0"), (END + .5, "opacity:0"), (LOOP, "opacity:1")]), 250, 250 / UM * s)
    bars += scalebar(css.show(CLOSE - .2, BACK), 50, 50 / UM * s * k)
    base = jpeg(crop.resize((1600, round(1600 * ROWS / COLS)), Image.LANCZOS), 74)
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{FONT}" role="img" aria-label="{alt(N, n, n_nuc, n_lym, d['score'])}">
<style>.o,.cam{{transform-origin:0 0}}{"".join(css.rules)}</style>
<clipPath id="f"><rect width="{W}" height="{H}"/></clipPath>
<g clip-path="url(#f)">
<g class="cam {cam}">
<image href="{base}" width="{W}" height="{H}" preserveAspectRatio="none"/>
<image class="{close_img}" href="{jpeg(close, 78)}" x="{x0:.2f}" y="{y0:.2f}" width="{W / k:.2f}" height="{H / k:.2f}" preserveAspectRatio="none"/>
{"".join(veils)}
<path class="{grid_cls}" d="{grid}" stroke="#fff" stroke-width=".8" vector-effect="non-scaling-stroke" fill="none"/>
{"".join(nums)}
<rect class="{frame_cls} o" width="{TS:.2f}" height="{TS:.2f}" fill="none" stroke="#fff" stroke-width="4"/>
<path class="{outside}" d="{ring}" fill="#fff" fill-opacity=".55" fill-rule="evenodd"/>
{"".join(seg)}
<rect class="{sq}" x="{ox:.2f}" y="{oy:.2f}" width="{TS:.2f}" height="{TS:.2f}" fill="none" stroke="#fff" stroke-width="3" vector-effect="non-scaling-stroke"/>
</g>
{"".join(feats)}{labels}{bars}
<rect class="{panel}" width="{W}" height="{H}" fill="#fff"/>
{"".join(thumbs)}{"".join(f'<g class="{panel}">{x}</g>' for x in ["".join(emb)])}{"".join(side)}
</g>
</svg>
"""
    return svg


def alt(N, n, n_nuc, n_lym, score):
    return (f"The pipeline on one H&amp;E field. The tumour gate scores {n} tiles and keeps {N}. On one kept tile StarDist outlines {n_nuc} nuclei, "
            f"{n_lym} are called lymphocytes, the epithelium is outlined, and features go to an elastic net. The kept tiles then become Phikon "
            f"embeddings, their mean goes to a logistic regression, and the score is {score:.2f}.")


def still(tif):
    """The gated field without animation. Browsers ignore prefers-reduced-motion inside an SVG shown as an image, so
    the README picks this file with <picture> instead."""
    from PIL import Image, ImageDraw
    crop, p, _ = load(tif)
    dr = ImageDraw.Draw(crop, "RGBA")
    for j in range(ROWS):
        for i in range(COLS):
            if p[j][i] < .5:
                dr.rectangle([i * T, j * T, (i + 1) * T - 1, (j + 1) * T - 1], fill=(255, 255, 255, 209))
    crop.resize((1600, round(1600 * ROWS / COLS)), Image.LANCZOS).save(HERE / "hero-still.jpg", quality=80, optimize=True)


def results(dark):
    """Two panels: the two pipelines use different folds, so their scores must not be ranked together. results.csv holds
    the plotted rows, copied from each branch's own ledger (columns: branch, name)."""
    ink, muted, rule, mark = (("#f0f6fc", "#9198a1", "#3d444d", "#b392f0") if dark else
                              ("#1f2328", "#59636e", "#d1d9e0", "#6f42c1"))
    rows = list(csv.DictReader(open(HERE / "results.csv")))
    titles = {"harness": "Shared harness (main, miguel)", "cluster": "GPU comparison (luis-overnight-findings)"}
    width, step, x0, x1 = 900, 34, 330, 800
    sx = lambda v: x0 + (v - .35) / .6 * (x1 - x0)
    el, y = [], 0
    for panel, title in titles.items():
        part = [r for r in rows if r["panel"] == panel]
        top, bot = y + 70, y + 70 + step * len(part)
        el.append(f'<text x="12" y="{y + 26}" font-size="17" font-weight="600" fill="{ink}">{title}</text>')
        for v in (.4, .5, .6, .7, .8, .9):
            el.append(f'<path d="M{sx(v):.1f} {top}V{bot}" stroke="{rule}"/>'
                      f'<text x="{sx(v):.1f}" y="{bot + 20}" text-anchor="middle" font-size="14" fill="{muted}">{v:.1f}</text>')
        for v, name in ((.5, "random"), (.69, "organisers' CNN")):
            el.append(f'<path d="M{sx(v):.1f} {top - 6}V{bot}" stroke="{muted}" stroke-width="1.5" stroke-dasharray="4 4"/>'
                      f'<text x="{sx(v):.1f}" y="{top - 12}" text-anchor="middle" font-size="14" fill="{muted}">{name}</text>')
        for n, r in enumerate(part):
            v, lo, hi, cy, k = float(r["auroc"]), float(r["ci_lo"]), float(r["ci_hi"]), top + step * (n + .5), r["kind"]
            col, bold = muted if k == "ref" else mark, "600" if k in ("best", "nested") else "400"
            el.append(f'<text x="{x0 - 22}" y="{cy + 5}" text-anchor="end" font-size="15" font-weight="{bold}" fill="{ink}">{r["label"]}</text>'
                      f'<path d="M{sx(lo):.1f} {cy}H{sx(hi):.1f}" stroke="{col}" stroke-width="2"/>'
                      f'<circle cx="{sx(v):.1f}" cy="{cy}" r="5.5" fill="{"none" if k in ("notimage", "nested") else col}" stroke="{col}" stroke-width="2"'
                      f'{" style=" + chr(34) + "fill:" + ("#0d1117" if dark else "#fff") + chr(34) if k in ("notimage", "nested") else ""}/>'
                      f'<text x="{x1 + 22}" y="{cy + 5}" font-size="15" font-weight="{bold}" fill="{ink}">{v:.3f}</text>')
        y = bot + 34
    el.append(f'<text x="{(x0 + x1) / 2}" y="{y + 10}" text-anchor="middle" font-size="14" fill="{muted}">Patient-level AUROC, 95% CI</text>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {y + 22}" width="{width}" height="{y + 22}" '
            f'font-family="{FONT}">{"".join(el)}</svg>\n')


if __name__ == "__main__":
    still(sys.argv[1])
    out = {"results-light.svg": results(False), "results-dark.svg": results(True), "hero.svg": hero(sys.argv[1])}
    for name, svg in out.items():
        (HERE / name).write_text(svg)
        print(f"{name}: {len(svg) / 1024:.0f} KB")
