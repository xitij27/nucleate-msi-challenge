#!/usr/bin/env python
"""Draw the README artwork: assets/readme/{hero,pipeline,results}.svg.

Everything here is procedural. The "tissue" is drawn from random ellipses in H&E colours, not from any
patient image: the event rules forbid publishing the challenge tiles (README, "Rules we follow").
The AUROCs in results.svg are copied from results/experiments.csv (institution-grouped CV, 5 seeds).

Run from the project root (standard library only):
  python3 assets/readme/make_art.py
"""
import math
import os
import random

OUT = os.path.dirname(os.path.abspath(__file__))
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

# H&E palette: eosin (pinks) for stroma and cytoplasm, hematoxylin (purples) for nuclei.
EOSIN_BG = ("#f6d3e3", "#eeb4cf")
FIBRE = "#dc8fb6"
EPITHELIUM = "#d48ab8"
LUMEN = "#fdf2f7"
NUCLEUS = ("#4a2b7d", "#5b3790", "#3f2470", "#6a46a0")
LYMPHO = ("#2b1655", "#331b63", "#24124a")
RBC = "#e4566f"
INK = "#140f1f"

REDUCED = "@media (prefers-reduced-motion: reduce) { * { animation: none !important; } }"


def f(x):
    return f"{x:.1f}".rstrip("0").rstrip(".")


def tissue(rng, w, h, n_glands, n_lymph_clusters):
    """SVG elements for a synthetic H&E field, plus the lymphocyte centres (used to score tiles)."""
    el, lymph = [], []
    # Stroma: wavy eosin fibres.
    for _ in range(int(w * h / 2600)):
        x, y = rng.uniform(-40, w), rng.uniform(-20, h + 20)
        a = rng.uniform(-0.5, 0.5)
        L = rng.uniform(60, 180)
        x2, y2 = x + L * math.cos(a), y + L * math.sin(a)
        cx, cy = (x + x2) / 2 + rng.uniform(-25, 25), (y + y2) / 2 + rng.uniform(-25, 25)
        el.append(f'<path d="M{f(x)} {f(y)} Q{f(cx)} {f(cy)} {f(x2)} {f(y2)}" stroke="{FIBRE}" '
                  f'stroke-width="{f(rng.uniform(1, 3.2))}" opacity="{f(rng.uniform(.25, .6))}" fill="none"/>')
    # Stromal spindle nuclei.
    for _ in range(int(w * h / 3200)):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        el.append(f'<ellipse cx="{f(x)}" cy="{f(y)}" rx="{f(rng.uniform(4, 7))}" ry="{f(rng.uniform(1.2, 2))}" '
                  f'transform="rotate({f(rng.uniform(-30, 30))} {f(x)} {f(y)})" fill="{rng.choice(NUCLEUS)}" opacity=".75"/>')
    # Glands: an epithelial ring of radially oriented nuclei around a pale lumen.
    placed = []
    tries = 0
    while len(placed) < n_glands and tries < 500:
        tries += 1
        r = rng.uniform(38, 70)
        x, y = rng.uniform(r, w - r), rng.uniform(r, h - r)
        if any(math.hypot(x - px, y - py) < r + pr + 18 for px, py, pr in placed):
            continue
        placed.append((x, y, r))
        sx, sy = rng.uniform(.8, 1.25), rng.uniform(.75, 1.15)
        rot = rng.uniform(0, 180)
        g = [f'<g transform="translate({f(x)} {f(y)}) rotate({f(rot)}) scale({f(sx)} {f(sy)})">',
             f'<circle r="{f(r)}" fill="{EPITHELIUM}" opacity=".9"/>',
             f'<circle r="{f(r * .52)}" fill="{LUMEN}"/>']
        n = int(2 * math.pi * r * .72 / 7)
        for k in range(n):
            t = 2 * math.pi * k / n + rng.uniform(-.05, .05)
            rr = r * rng.uniform(.62, .8)
            nx, ny = rr * math.cos(t), rr * math.sin(t)
            g.append(f'<ellipse cx="{f(nx)}" cy="{f(ny)}" rx="{f(rng.uniform(5, 7.5))}" ry="{f(rng.uniform(2.3, 3.2))}" '
                     f'transform="rotate({f(math.degrees(t))} {f(nx)} {f(ny)})" fill="{rng.choice(NUCLEUS)}"/>')
        g.append("</g>")
        el.extend(g)
    # Lymphocytes: small dense round nuclei, in clusters (tumour-infiltrating lymphocytes).
    for _ in range(n_lymph_clusters):
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        spread = rng.uniform(18, 55)
        for _ in range(rng.randint(15, 60)):
            x, y = rng.gauss(cx, spread), rng.gauss(cy, spread * .8)
            if not (0 <= x <= w and 0 <= y <= h):
                continue
            lymph.append((x, y))
            el.append(f'<circle cx="{f(x)}" cy="{f(y)}" r="{f(rng.uniform(2.4, 3.6))}" fill="{rng.choice(LYMPHO)}"/>')
    for _ in range(int(w * h / 9000)):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        lymph.append((x, y))
        el.append(f'<circle cx="{f(x)}" cy="{f(y)}" r="{f(rng.uniform(2.4, 3.4))}" fill="{rng.choice(LYMPHO)}"/>')
    # A few red blood cells.
    for _ in range(int(w * h / 14000)):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        el.append(f'<circle cx="{f(x)}" cy="{f(y)}" r="{f(rng.uniform(2.8, 3.6))}" fill="{RBC}" opacity=".8"/>')
    return el, lymph


def hero():
    rng = random.Random(7)
    W, H = 1280, 440
    tw, th = 1500, 520  # drawn larger than the frame and offset, so no edge of the field shows
    el, lymph = tissue(rng, tw, th, n_glands=26, n_lymph_clusters=14)

    # Tile grid; each tile's "attention" is its lymphocyte density, a stand-in for what the model looks at.
    T = 64
    x0, y0 = 32, 28
    cols, rows = (W - 2 * x0) // T, (H - 2 * y0) // T
    dens = []
    for j in range(rows):
        for i in range(cols):
            x, y = x0 + i * T, y0 + j * T
            dens.append(sum(1 for lx, ly in lymph if x + 110 <= lx < x + T + 110 and y + 40 <= ly < y + T + 40))
    top = sorted(dens)[int(len(dens) * .85)] or 1
    LOOP, SCAN = 9.0, 0.55  # seconds per loop; fraction of it the beam takes to cross
    tiles = []
    k = 0
    for j in range(rows):
        for i in range(cols):
            x, y = x0 + i * T, y0 + j * T
            a = min(1.0, dens[k] / top)
            k += 1
            delay = (x + T / 2) / W * SCAN * LOOP
            hot = a > .55
            fill = "#ffcf5a" if hot else "#ffffff"
            fo = .08 + .26 * a if hot else .04
            stroke = "#ffd56b" if hot else "#ffffff"
            so = .95 if hot else .35
            tiles.append(f'<g class="tile" style="animation-delay:{delay:.2f}s">'
                         f'<rect x="{x + 2}" y="{y + 2}" width="{T - 4}" height="{T - 4}" rx="5" fill="{fill}" '
                         f'fill-opacity="{f(fo)}" stroke="{stroke}" stroke-opacity="{f(so)}" stroke-width="{2 if hot else 1}"/></g>')

    style = f"""
.beam {{ animation: beam {LOOP}s linear infinite; }}
@keyframes beam {{ 0% {{ transform: translateX(-80px); opacity: 0; }} 3% {{ opacity: 1; }}
  {SCAN * 100:.0f}% {{ transform: translateX({W + 20}px); opacity: 1; }} {SCAN * 100 + 1:.0f}%, 100% {{ transform: translateX({W + 20}px); opacity: 0; }} }}
.tile {{ opacity: 1; animation: tile {LOOP}s cubic-bezier(.23,1,.32,1) infinite both; }}
@keyframes tile {{ 0% {{ opacity: 0; transform: scale(.92); }} 4% {{ opacity: 1; transform: scale(1); }}
  52% {{ opacity: 1; }} 62%, 100% {{ opacity: 0; }} }}
.tile {{ transform-box: fill-box; transform-origin: center; }}
.card {{ animation: card 1.1s cubic-bezier(.23,1,.32,1) both; }}
@keyframes card {{ from {{ opacity: 0; transform: translateY(10px); }} to {{ opacity: 1; transform: none; }} }}
{REDUCED}
"""
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img"
  aria-label="Synthetic H&amp;E tissue scanned tile by tile; tiles rich in lymphocytes light up">
<title>MSI from routine H&amp;E: synthetic tissue scanned tile by tile</title>
<defs>
<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{EOSIN_BG[0]}"/><stop offset="1" stop-color="{EOSIN_BG[1]}"/></linearGradient>
<linearGradient id="beamg" x1="0" x2="1"><stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset=".75" stop-color="#fff" stop-opacity=".45"/><stop offset="1" stop-color="#fff" stop-opacity=".95"/></linearGradient>
<linearGradient id="shade" x1="0" x2="0" y1="0" y2="1"><stop offset=".38" stop-color="{INK}" stop-opacity="0"/><stop offset=".72" stop-color="{INK}" stop-opacity=".72"/><stop offset="1" stop-color="{INK}" stop-opacity=".96"/></linearGradient>
<clipPath id="frame"><rect width="{W}" height="{H}" rx="18"/></clipPath>
</defs>
<style>{style}</style>
<g clip-path="url(#frame)">
<rect width="{W}" height="{H}" fill="url(#bg)"/>
<g transform="translate(-110 -40)">{''.join(el)}</g>
<g>{''.join(tiles)}</g>
<g class="beam"><rect x="-70" y="0" width="70" height="{H}" fill="url(#beamg)"/><rect x="-2" y="0" width="2.5" height="{H}" fill="#fff"/></g>
<rect width="{W}" height="{H}" fill="url(#shade)"/>
<g class="card" font-family="{FONT}" fill="#fff">
<text x="40" y="{H - 88}" font-size="46" font-weight="800" letter-spacing="-1">MSI from routine H&amp;E</text>
<text x="42" y="{H - 52}" font-size="19" opacity=".9">Predicting microsatellite instability in colorectal cancer from 50 tissue tiles per patient</text>
<text x="42" y="{H - 24}" font-size="13" font-family="{MONO}" opacity=".7">NUCLEATE × LAB³ BIO-HACKATHON MAINZ 2026 · IMAGING TRACK · SYNTHETIC TISSUE, NOT PATIENT DATA</text>
</g>
</g>
</svg>
"""


def mini_tile(rng, x, y, s, dim=False):
    """A tiny synthetic tile for the pipeline diagram."""
    el, _ = tissue(rng, 120, 120, n_glands=1, n_lymph_clusters=1)
    op = ".28" if dim else "1"
    return (f'<g transform="translate({f(x)} {f(y)}) scale({f(s / 120)})" opacity="{op}"><clipPath id="c{x:.0f}{y:.0f}">'
            f'<rect width="120" height="120" rx="10"/></clipPath><g clip-path="url(#c{x:.0f}{y:.0f})">'
            f'<rect width="120" height="120" fill="{EOSIN_BG[1]}"/>{"".join(el)}</g></g>')


def pipeline():
    rng = random.Random(11)
    W, H = 1280, 300
    st = [("50 tiles", "per patient", 40), ("Tumour gate", "Phikon tissue probe", 290),
          ("Phikon ViT-B/16", "frozen, 768-d per tile", 540), ("Mean + probe", "logistic regression", 790),
          ("P(MSI)", "one score per patient", 1040)]
    bw, by, bh = 200, 70, 150
    parts = []
    # Stage 1 and 2: tile grids; the gate dims non-tumour tiles.
    dimset = {1, 6, 8, 13}
    for n, (x, dimmed) in enumerate([(st[0][2], False), (st[1][2], True)]):
        for k in range(16):
            i, j = k % 4, k // 4
            parts.append(mini_tile(random.Random(100 + k), x + 26 + i * 38, by + 9 + j * 33.5, 30,
                                   dim=dimmed and k in dimset))
    # Stage 3: embedding bars.
    vr = random.Random(5)
    for k in range(18):
        h = vr.uniform(12, 78)
        parts.append(f'<rect class="bar" style="animation-delay:{k * .07:.2f}s" x="{st[2][2] + 26 + k * 8.4:.1f}" '
                     f'y="{by + 110 - h:.1f}" width="5.6" height="{h:.1f}" rx="2" fill="{NUCLEUS[k % 4]}"/>')
    # Stage 4: mean vector into a sigmoid.
    x4 = st[3][2]
    pts = " ".join(f"{x4 + 30 + t * 140:.1f},{by + 112 - 82 / (1 + math.exp(-(t - .5) * 12)):.1f}" for t in [i / 40 for i in range(41)])
    parts.append(f'<polyline points="{pts}" fill="none" stroke="#c2185b" stroke-width="4" stroke-linecap="round"/>')
    parts.append(f'<circle class="dot" cx="{x4 + 128}" cy="{by + 112 - 82 / (1 + math.exp(-(0.7 - .5) * 12)):.1f}" r="7" fill="#ffcf5a" stroke="{INK}" stroke-width="2"/>')
    # Stage 5: gauge.
    x5 = st[4][2]
    cx, cy, r = x5 + 100, by + 112, 62
    parts.append(f'<path d="M{cx - r} {cy} A{r} {r} 0 0 1 {cx + r} {cy}" stroke="#3a2d55" stroke-width="14" fill="none" stroke-linecap="round"/>')
    arc = math.pi * r
    parts.append(f'<path class="gauge" d="M{cx - r} {cy} A{r} {r} 0 0 1 {cx + r} {cy}" stroke="url(#gg)" stroke-width="14" fill="none" '
                 f'stroke-linecap="round" stroke-dasharray="{arc:.1f}" stroke-dashoffset="{arc * .18:.1f}"/>')
    parts.append(f'<text x="{cx}" y="{cy - 8}" text-anchor="middle" font-size="26" font-weight="800" fill="#fff" font-family="{FONT}">MSI?</text>')
    boxes, arrows = [], []
    for n, (t1, t2, x) in enumerate(st):
        boxes.append(f'<g class="stage" style="animation-delay:{n * .9:.1f}s"><rect x="{x}" y="{by}" width="{bw}" height="{bh}" rx="16" fill="#1f1832" stroke="#4b3b70"/></g>')
        boxes.append(f'<text x="{x + bw / 2}" y="{by + bh + 30}" text-anchor="middle" font-size="17" font-weight="700" fill="#fff" font-family="{FONT}">{t1}</text>')
        boxes.append(f'<text x="{x + bw / 2}" y="{by + bh + 51}" text-anchor="middle" font-size="13" fill="#b9a9d6" font-family="{FONT}">{t2}</text>')
        if n < 4:
            ax = x + bw + 6
            arrows.append(f'<path d="M{ax} {by + bh / 2} h38" stroke="#4b3b70" stroke-width="2" stroke-dasharray="3 5"/>'
                          f'<path d="M{ax + 38} {by + bh / 2 - 5} l7 5 l-7 5" fill="none" stroke="#8d78bd" stroke-width="2"/>')
            for d in range(3):
                arrows.append(f'<circle class="flow" style="animation-delay:{n * .9 + d * .3:.1f}s" cx="{ax}" cy="{by + bh / 2}" r="3.5" fill="#ffcf5a"/>')
    style = f"""
.stage rect {{ animation: glow 4.5s ease-in-out infinite; }}
@keyframes glow {{ 0%, 30%, 100% {{ stroke: #4b3b70; }} 10% {{ stroke: #ffcf5a; }} }}
.flow {{ opacity: 0; animation: flow 4.5s linear infinite; }}
@keyframes flow {{ 0% {{ transform: translateX(0); opacity: 0; }} 3% {{ opacity: 1; }} 14% {{ transform: translateX(38px); opacity: 1; }} 16%, 100% {{ transform: translateX(38px); opacity: 0; }} }}
.bar {{ transform-box: fill-box; transform-origin: bottom; animation: bar 4.5s cubic-bezier(.65,.05,.36,1) infinite; }}
@keyframes bar {{ 0%, 100% {{ transform: scaleY(.35); }} 50% {{ transform: scaleY(1); }} }}
.gauge {{ animation: gauge 4.5s cubic-bezier(.23,1,.32,1) infinite; }}
@keyframes gauge {{ 0%, 60% {{ stroke-dashoffset: {arc:.1f}; }} 85%, 100% {{ stroke-dashoffset: {arc * .18:.1f}; }} }}
.dot {{ animation: dot 4.5s ease-in-out infinite; }}
@keyframes dot {{ 0%, 100% {{ opacity: .35; }} 70% {{ opacity: 1; }} }}
{REDUCED}
"""
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img"
  aria-label="Pipeline: 50 tiles per patient, tumour gate, frozen Phikon encoder, mean embedding and logistic probe, one MSI probability per patient">
<title>Pipeline from tiles to a patient-level MSI probability</title>
<defs><linearGradient id="gg" x1="0" x2="1"><stop offset="0" stop-color="#8d78bd"/><stop offset="1" stop-color="#ffcf5a"/></linearGradient></defs>
<style>{style}</style>
<rect width="{W}" height="{H}" rx="18" fill="{INK}"/>
<text x="40" y="44" font-size="13" letter-spacing="2" fill="#8d78bd" font-family="{MONO}">BEST IMAGE-ONLY MODEL · wp4_phikon_tumgate</text>
{''.join(boxes)}{''.join(arrows)}{''.join(parts)}
</svg>
"""


def results():
    # (label, AUROC, CI low, CI high, kind); from results/experiments.csv, except the organisers' CNN reference.
    rows = [("Random", .50, None, None, "ref"),
            ("Organisers' baseline (re-scored)", .5624, .4761, .6432, "ref"),
            ("Organisers' GPU CNN (their reference)", .69, None, None, "ref"),
            ("ResNet50 + site removal (LDA)", .7587, .6893, .8357, "ours"),
            ("Phikon, mean embedding probe", .7836, .7191, .8636, "ours"),
            ("Phikon on tumour tiles only", .8120, .7420, .8828, "best")]
    W, H = 1280, 430
    lx, x0, x1 = 40, 420, 1180  # label column; axis from AUROC 0.4 to 0.9
    sx = lambda v: x0 + (v - .4) / .5 * (x1 - x0)
    top, step = 96, 50
    el = []
    for v in (.4, .5, .6, .7, .8, .9):
        el.append(f'<line x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{top - 18}" y2="{top + step * len(rows) - 14}" stroke="#2c2343"/>')
        el.append(f'<text x="{sx(v):.1f}" y="{top + step * len(rows) + 8}" text-anchor="middle" font-size="13" fill="#8d82a6" font-family="{MONO}">{v:.1f}</text>')
    col = {"ref": "#5a4d78", "ours": "#c2185b", "best": "url(#best)"}
    for n, (lab, v, lo, hi, kind) in enumerate(rows):
        y = top + n * step
        el.append(f'<text x="{lx}" y="{y + 18}" font-size="16" fill="{"#fff" if kind != "ref" else "#b9a9d6"}" '
                  f'font-weight="{700 if kind == "best" else 500}" font-family="{FONT}">{lab}</text>')
        el.append(f'<rect class="b" style="animation-delay:{.15 + n * .12:.2f}s" x="{x0}" y="{y}" width="{sx(v) - x0:.1f}" height="26" rx="6" fill="{col[kind]}"/>')
        if lo is not None:
            el.append(f'<g class="ci" style="animation-delay:{.9 + n * .12:.2f}s" stroke="#fff" stroke-opacity=".75" stroke-width="2">'
                      f'<line x1="{sx(lo):.1f}" x2="{sx(hi):.1f}" y1="{y + 13}" y2="{y + 13}"/>'
                      f'<line x1="{sx(lo):.1f}" x2="{sx(lo):.1f}" y1="{y + 7}" y2="{y + 19}"/><line x1="{sx(hi):.1f}" x2="{sx(hi):.1f}" y1="{y + 7}" y2="{y + 19}"/></g>')
        tx = max(sx(v), sx(hi) if hi else 0) + 12
        el.append(f'<text class="ci" style="animation-delay:{.9 + n * .12:.2f}s" x="{tx:.1f}" y="{y + 19}" font-size="16" font-weight="800" fill="#fff" font-family="{MONO}">{v:.3f}</text>'.replace(f"{v:.3f}", f"{v:.2f}" if v in (.5, .69) else f"{v:.3f}"))
    style = f"""
.b {{ transform-box: fill-box; transform-origin: left; animation: grow 1.1s cubic-bezier(.23,1,.32,1) both; }}
@keyframes grow {{ from {{ transform: scaleX(0); }} to {{ transform: scaleX(1); }} }}
.ci {{ animation: fade .5s ease-out both; }}
@keyframes fade {{ from {{ opacity: 0; }} to {{ opacity: 1; }} }}
{REDUCED}
"""
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img"
  aria-label="Patient-level AUROC: random 0.50, organisers' baseline 0.562, organisers' CNN 0.69, ResNet50 with site removal 0.759, Phikon probe 0.784, Phikon on tumour tiles 0.812">
<title>Patient-level AUROC, institution-grouped cross-validation</title>
<defs><linearGradient id="best" x1="0" x2="1"><stop offset="0" stop-color="#c2185b"/><stop offset="1" stop-color="#ffb020"/></linearGradient></defs>
<style>{style}</style>
<rect width="{W}" height="{H}" rx="18" fill="{INK}"/>
<text x="40" y="44" font-size="13" letter-spacing="2" fill="#8d78bd" font-family="{MONO}">PATIENT-LEVEL AUROC · INSTITUTION-GROUPED CV · 5 SEEDS · 95% CI</text>
{''.join(el)}
</svg>
"""


if __name__ == "__main__":
    for name, make in [("hero", hero), ("pipeline", pipeline), ("results", results)]:
        path = os.path.join(OUT, f"{name}.svg")
        with open(path, "w") as fh:
            fh.write(make())
        print(f"{path}: {os.path.getsize(path) / 1024:.0f} KB")
