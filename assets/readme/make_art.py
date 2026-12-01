#!/usr/bin/env python
"""Draw the README figures: hero.svg (animated), hero-still.jpg (for reduced motion), results-{light,dark}.svg.

The hero is a real H&E field, not challenge data: CRC-Prim-HE-06 of Kather et al. 2016 (Mannheim, 0.495 um/px,
CC BY 4.0, doi 10.5281/zenodo.53169). The faded tiles are the real output of this project's tumour gate on it.
gate.json holds that output, so drawing needs only Pillow and the image:

  python assets/readme/make_art.py CRC-Prim-HE-06_APPLICATION.tif          # draws the figures
  .venv/bin/python assets/readme/make_art.py --gate CRC-Prim-HE-06_...tif  # recomputes gate.json first; needs the
                                                                           # demo bundle (demo/build_bundle.py)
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

UM = 0.495            # um per pixel of the field
T = 517               # px: 256 um, the project's tile edge (docs/DATA.md 3.2)
OFF = (5000 - 9 * T) // 2
ROW0, ROWS, COLS = 3, 4, 9   # the part of the 9 x 9 grid that is shown
TARGET = (2, 3)       # row, column of the kept tile the camera visits
LOOP = 15             # seconds


def run_gate(tif):
    """P(tumour) of the 9 x 9 grid: Macenko-normalised 224 px tiles, frozen Phikon, the tissue probe."""
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "external/surgen")]
    import embed_tiles
    import joblib
    import numpy as np
    import surgen
    import torch
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    probe = joblib.load(ROOT / "cache/demo/bundle.joblib")["tissue_probe"]
    fn, norm, _ = embed_tiles.phikon()
    mean, std = (torch.tensor(v, dtype=torch.float32).view(1, 3, 1, 1) for v in norm)
    im, ref = np.asarray(Image.open(tif).convert("RGB")), surgen.macenko_reference()
    src, X = surgen.macenko_fit(im[::8, ::8]), []
    for j in range(9):
        for i in range(9):
            t = im[OFF + j * T:OFF + (j + 1) * T, OFF + i * T:OFF + (i + 1) * T]
            t = np.asarray(Image.fromarray(t).resize((224, 224), Image.LANCZOS))
            X.append(surgen.macenko_apply(t, src, ref))
    x = (torch.from_numpy(np.stack(X)).permute(0, 3, 1, 2).float() / 255 - mean) / std
    with torch.inference_mode():
        P = probe.predict_proba(np.concatenate([fn(x[i:i + 27]).numpy() for i in range(0, 81, 27)]))
    C = list(probe.classes_)
    out = {"field": Path(tif).name, "p_tumour": P[:, C.index("TUM")].round(4).tolist(),
           "tissue": [C[a] for a in P.argmax(1)]}
    (HERE / "gate.json").write_text(json.dumps(out) + "\n")


def jpeg(im, quality):
    b = io.BytesIO()
    im.save(b, "JPEG", quality=quality, optimize=True, progressive=True)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def label(cls, text, width, h):
    return (f'<g class="{cls}"><rect x="20" y="{h - 60}" width="{width}" height="40" rx="3" fill="#fff"/>'
            f'<text x="34" y="{h - 33}" font-size="20" fill="#1f2328">{text}</text></g>')


def scalebar(cls, um, px, w, h):
    x1, x0 = w - 34, w - 34 - px
    return (f'<g class="{cls}"><rect x="{x0 - 14:.1f}" y="{h - 66}" width="{px + 28:.1f}" height="46" rx="3" fill="#fff"/>'
            f'<text x="{(x0 + x1) / 2:.1f}" y="{h - 44}" font-size="17" text-anchor="middle" fill="#1f2328">{um} µm</text>'
            f'<path d="M{x0:.1f} {h - 33}H{x1}" stroke="#1f2328" stroke-width="3"/></g>')


def hero(tif):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    g = json.loads((HERE / "gate.json").read_text())
    field = Image.open(tif).convert("RGB")
    sw, sh = COLS * T, ROWS * T
    crop = field.crop((OFF, OFF + ROW0 * T, OFF + sw, OFF + (ROW0 + ROWS) * T))
    W = 1200
    s = W / sw
    H = round(sh * s)
    ts = T * s

    # Camera: a window 1.35 tiles high around the target, in the frame's aspect.
    tr, tc = TARGET
    k = ROWS / 1.35
    x0 = min(max((tc + .5) * ts - W / k / 2, 0), W - W / k)
    y0 = min(max((tr + .5) * ts - H / k / 2, 0), H - H / k)
    zoom = f"translate({-k * x0:.2f}px,{-k * y0:.2f}px) scale({k:.4f})"
    box = [round(v / s) for v in (x0, y0, x0 + W / k, y0 + H / k)]
    base, close = jpeg(crop.resize((1600, round(1600 * sh / sw)), Image.LANCZOS), 76), jpeg(crop.crop(box), 80)

    p = [[g["p_tumour"][(ROW0 + j) * 9 + i] for i in range(COLS)] for j in range(ROWS)]
    kept = sum(v >= .5 for row in p for v in row)
    veils, css = [], []
    waves = COLS + ROWS - 1
    for j in range(ROWS):
        for i in range(COLS):
            if p[j][i] < .5:
                veils.append(f'<rect class="v w{i + j}" x="{i * ts:.2f}" y="{j * ts:.2f}" width="{ts + .3:.2f}" height="{ts + .3:.2f}"/>')
    for n in range(waves):
        a = 14 + n * 1.3
        css.append(f"@keyframes w{n}{{0%,{a:.1f}%{{opacity:0}}{a + 4:.1f}%,91%{{opacity:1}}97%,100%{{opacity:0}}}}"
                   f".w{n}{{animation:w{n} {LOOP}s ease-out infinite}}")
    grid = "".join(f"M{i * ts:.2f} 0V{H}" for i in range(1, COLS)) + "".join(f"M0 {j * ts:.2f}H{W}" for j in range(1, ROWS))
    move = "cubic-bezier(.645,.045,.355,1)"
    style = f"""
.v{{fill:#fff;fill-opacity:.8}}
.grid{{opacity:.55;animation:grid {LOOP}s ease-out infinite}}
.cam{{transform-origin:0 0;animation:cam {LOOP}s infinite}}
.close,.sq,.a,.c,.s2{{opacity:0}}
.close{{animation:close {LOOP}s linear infinite}}
.sq{{animation:sq {LOOP}s ease-out infinite}}
.a{{animation:a {LOOP}s ease-out infinite}} .b{{animation:b {LOOP}s ease-out infinite}} .c{{animation:c {LOOP}s ease-out infinite}}
.s1{{animation:s1 {LOOP}s ease-out infinite}} .s2{{animation:c {LOOP}s ease-out infinite}}
@keyframes grid{{0%,8%{{opacity:0}}13%,91%{{opacity:.55}}97%,100%{{opacity:0}}}}
@keyframes cam{{0%,49%{{transform:translate(0,0) scale(1);animation-timing-function:{move}}}62%,80%{{transform:{zoom};animation-timing-function:{move}}}91%,100%{{transform:translate(0,0) scale(1)}}}}
@keyframes close{{0%,51%{{opacity:0}}55%,87%{{opacity:1}}90%,100%{{opacity:0}}}}
@keyframes sq{{0%,57%{{opacity:0}}62%,80%{{opacity:1}}83%,100%{{opacity:0}}}}
@keyframes a{{0%,8%{{opacity:0}}12%,30%{{opacity:1}}32%,100%{{opacity:0}}}}
@keyframes b{{0%,33%{{opacity:0}}36%,48%{{opacity:1}}50%,100%{{opacity:0}}}}
@keyframes c{{0%,61%{{opacity:0}}64%,79%{{opacity:1}}81%,100%{{opacity:0}}}}
@keyframes s1{{0%,48%{{opacity:1}}50%,91%{{opacity:0}}94%,100%{{opacity:1}}}}
{"".join(css)}
"""
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{FONT}" role="img" aria-label="An H&amp;E field of colorectal cancer. The tumour gate fades out {ROWS * COLS - kept} of {ROWS * COLS} tiles, then the view zooms into one of the {kept} it keeps.">
<style>{style}</style>
<clipPath id="f"><rect width="{W}" height="{H}"/></clipPath>
<g clip-path="url(#f)">
<g class="cam">
<image href="{base}" width="{W}" height="{H}" preserveAspectRatio="none"/>
<image class="close" href="{close}" x="{x0:.2f}" y="{y0:.2f}" width="{W / k:.2f}" height="{H / k:.2f}" preserveAspectRatio="none"/>
{"".join(veils)}
<path class="grid" d="{grid}" stroke="#fff" stroke-width=".8" vector-effect="non-scaling-stroke" fill="none"/>
<rect class="sq" x="{tc * ts:.2f}" y="{tr * ts:.2f}" width="{ts:.2f}" height="{ts:.2f}" fill="none" stroke="#fff" stroke-width="3" vector-effect="non-scaling-stroke"/>
</g>
{label("a", f"{ROWS * COLS} tiles of 256 µm", 218, H)}
{label("b", f"Tumour gate keeps {kept} of {ROWS * COLS}", 288, H)}
{label("c", f"P(tumour) = {p[tr][tc]:.2f}", 190, H)}
{scalebar("s1", 250, 250 / UM * s, W, H)}
{scalebar("s2", 50, 50 / UM * s * k, W, H)}
</g>
</svg>
"""


def still(tif):
    """The gated field without animation. Browsers ignore prefers-reduced-motion inside an SVG shown as an image, so
    the README picks this file with <picture> instead."""
    from PIL import Image, ImageDraw
    Image.MAX_IMAGE_PIXELS = None
    p = json.loads((HERE / "gate.json").read_text())["p_tumour"]
    crop = Image.open(tif).convert("RGB").crop((OFF, OFF + ROW0 * T, OFF + COLS * T, OFF + (ROW0 + ROWS) * T))
    d = ImageDraw.Draw(crop, "RGBA")
    for j in range(ROWS):
        for i in range(COLS):
            if p[(ROW0 + j) * 9 + i] < .5:
                d.rectangle([i * T, j * T, (i + 1) * T - 1, (j + 1) * T - 1], fill=(255, 255, 255, 204))
    crop.resize((1600, round(1600 * ROWS / COLS)), Image.LANCZOS).save(HERE / "hero-still.jpg", quality=80, optimize=True)


def results(dark):
    ink, muted, rule, mark = (("#f0f6fc", "#9198a1", "#3d444d", "#b392f0") if dark else
                              ("#1f2328", "#59636e", "#d1d9e0", "#6f42c1"))
    led = {r["name"]: r for r in csv.DictReader(open(ROOT / "results/experiments.csv"))}
    rows = [("Organisers' baseline, re-scored", "baseline_rf_q75"), ("ResNet50 probe", "probe_resnet50"),
            ("ResNet50 probe, site directions removed", "wp1_resnet50_lda"), ("Phikon probe", "probe_phikon"),
            ("Phikon probe, tumour tiles only", "wp4_phikon_tumgate")]
    W, top, step, x0, x1 = 900, 50, 42, 330, 800
    bot = top + step * len(rows)
    sx = lambda v: x0 + (v - .4) / .5 * (x1 - x0)
    el = []
    for v in (.4, .5, .6, .7, .8, .9):
        el.append(f'<path d="M{sx(v):.1f} {top}V{bot}" stroke="{rule}"/>'
                  f'<text x="{sx(v):.1f}" y="{bot + 22}" text-anchor="middle" font-size="14" fill="{muted}">{v:.1f}</text>')
    for v, name in ((.5, "random"), (.69, "organisers' CNN")):
        el.append(f'<path d="M{sx(v):.1f} {top - 8}V{bot}" stroke="{muted}" stroke-width="1.5" stroke-dasharray="4 4"/>'
                  f'<text x="{sx(v):.1f}" y="{top - 16}" text-anchor="middle" font-size="14" fill="{muted}">{name}</text>')
    for n, (lab, key) in enumerate(rows):
        r, y = led[key], top + step * (n + .5)
        v, lo, hi = (float(r[c]) for c in ("auroc", "ci_lo", "ci_hi"))
        col = mark if n else muted
        el.append(f'<text x="{x0 - 22}" y="{y + 5}" text-anchor="end" font-size="15" fill="{ink}">{lab}</text>'
                  f'<path d="M{sx(lo):.1f} {y}H{sx(hi):.1f}" stroke="{col}" stroke-width="2"/>'
                  f'<circle cx="{sx(v):.1f}" cy="{y}" r="5.5" fill="{col}"/>'
                  f'<text x="{x1 + 22}" y="{y + 5}" font-size="15" fill="{ink}">{v:.3f}</text>')
    el.append(f'<text x="{(x0 + x1) / 2}" y="{bot + 46}" text-anchor="middle" font-size="14" fill="{muted}">Patient-level AUROC, 95% CI</text>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {bot + 56}" width="{W}" height="{bot + 56}" '
            f'font-family="{FONT}">{"".join(el)}</svg>\n')


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--gate"]
    if "--gate" in sys.argv:
        run_gate(args[0])
    out = {"results-light.svg": results(False), "results-dark.svg": results(True), "hero.svg": hero(args[0])}
    still(args[0])
    for name, svg in out.items():
        (HERE / name).write_text(svg)
        print(f"{name}: {len(svg) / 1024:.0f} KB")
