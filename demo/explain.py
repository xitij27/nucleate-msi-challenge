"""Turns a GroupResult into the panels of layout B (design doc section 7). Every number comes from the result, the
bundle or the ledger row; the text is filled in from templates, never generated."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

CONCEPT_NAMES = {"til": "TILs", "mucinous": "Mucin", "necrosis": "Necrosis"}
TISSUE_NAMES = {"TUM": "tumour", "STR": "stroma", "LYM": "lymphocytes", "NORM": "normal mucosa", "MUC": "mucin",
                "DEB": "debris", "MUS": "muscle", "ADI": "fat", "BACK": "background"}
TOP_N = 6
MIN_TILES_FOR_R = 8
FEW_TILES = 10


def pct(x: float) -> int:
    return int(round(100 * x))


def panels(r, b: dict) -> dict:
    scored = [t for t in r.tiles if t["status"] == "scored"]
    usable = [t for t in r.tiles if t["status"] in ("scored", "not_tumour")]
    return {"verdict": verdict(r, b), "top": top(r, scored), "tissue": tissue(usable, b),
            "biology": biology(usable, scored, b), "caveats": caveats(r, scored, b), "why": why(r, scored, usable, b)}


def verdict(r, b: dict) -> dict:
    if r.logit is None:
        return {"word": None, "score": None, "context": r.message, "label": r.label, "route": route_text(r, b)}
    oof = b["oof"]
    msi, mss = oof.logit[oof.label == "MSIMUT"], oof.logit[oof.label == "MSS"]
    if r.logit >= 0:
        p = pct((mss < r.logit).mean())
        word = "MSI-like"
        context = ("higher than every MSS training patient" if p == 100 else
                   f"higher than {p}% of MSS training patients")
    else:
        p = pct((msi > r.logit).mean())
        word = "MSS-like"
        context = ("lower than every MSIMUT training patient" if p == 100 else
                   f"lower than {p}% of MSIMUT training patients")
    return {"word": word, "score": round(r.score, 2), "logit": r.logit, "context": context, "label": r.label,
            "correct": None if r.label is None else (r.label == "MSIMUT") == (r.logit >= 0),
            "route": route_text(r, b)}


def route_text(r, b: dict) -> str:
    if r.route == "fold":
        return (f"Scored out of fold: fold model {r.fold + 1} of 5, which never saw this patient's institution "
                f"({r.institution}).")
    if r.split == "test":
        return f"Final model (all {b['n_train']} training patients). Test patient: no label exists."
    if r.origin == "unknown":
        return "Final model. Origin unknown: these tiles may belong to a training patient, scored in-sample."
    return f"Final model (all {b['n_train']} training patients)."


def top(r, scored: list[dict]) -> dict:
    by = sorted(scored, key=lambda t: t["logit"], reverse=True)
    skipped = {s: sum(t["status"] == s for t in r.tiles) for s in ("blank", "colour", "not_tumour")}
    return {"msi": [t["i"] for t in by if t["logit"] > 0][:TOP_N],
            "mss": [t["i"] for t in reversed(by) if t["logit"] < 0][:TOP_N],
            "skipped": skipped, "n_scored": len(scored), "n_tiles": len(r.tiles)}


def tissue(usable: list[dict], b: dict) -> dict | None:
    if not usable:
        return None
    calls = [t["tissue"] for t in usable]
    ref = b["ref_tissue"]
    shares = {c: calls.count(c) / len(calls) for c in sorted(set(calls), key=lambda c: -calls.count(c))}
    med = {lab: {c: float(ref.loc[ref.label == lab, c].median()) if c in ref else 0.0 for c in TISSUE_NAMES}
           for lab in ("MSS", "MSIMUT")}
    return {"shares": shares, "names": TISSUE_NAMES, "scored_share": sum(t["status"] == "scored" for t in usable)
            / len(usable), "median": med}


def concept_means(tiles: list[dict]) -> dict | None:
    ok = [t for t in tiles if t["qc"]]
    if not ok:
        return None
    return {k: float(np.mean([t["concepts"][k] for t in ok])) for k in CONCEPT_NAMES}


def biology(usable: list[dict], scored: list[dict], b: dict) -> dict | None:
    m = concept_means(usable)
    if m is None:
        return None
    ref = b["ref_concepts"]
    rows = []
    for k, name in CONCEPT_NAMES.items():
        mss, msi = ref.loc[ref.label == "MSS", k], ref.loc[ref.label == "MSIMUT", k]
        rows.append({"key": k, "name": name, "value": m[k], "mss_median": float(mss.median()),
                     "msi_median": float(msi.median()), "pct_mss": pct((mss < m[k]).mean()),
                     "max": float(ref[k].quantile(0.98))})
    qc = [t for t in scored if t["qc"]]
    r = None
    xs, ys = [t["logit"] for t in qc], [t["concepts"]["til"] for t in qc]
    if len(qc) >= MIN_TILES_FOR_R and len(set(xs)) > 1 and len(set(ys)) > 1:
        r = round(float(spearmanr(xs, ys).statistic), 2)
    return {"concepts": rows, "til_r": r, "n_tiles": len([t for t in usable if t["qc"]])}


def caveats(r, scored: list[dict], b: dict) -> list[str]:
    led, out = b["ledger"], []
    if r.logit is not None and len(scored) < FEW_TILES:
        out.append(f"Only {len(scored)} tile{'s' if len(scored) != 1 else ''} scored. The model was validated on "
                   "patients with up to 50 tiles, and a few tiles give a noisy score.")
    if r.organ == "rectum":
        out.append(f"Rectum: MSI is rare in rectal cancer ({b['rectum']['pos']} of {b['rectum']['n']} rectal "
                   "training patients).")
    if r.message and r.logit is not None:
        out.append(r.message[0].upper() + r.message[1:] + ".")
    if r.duplicates:
        out.append(f"{r.duplicates} duplicate file{'s' if r.duplicates != 1 else ''} ignored.")
    out.append(route_text(r, b))
    out += [
        f"Cut-off at score 0.5: out of fold it catches {pct(b['cut']['sens'])}% of MSIMUT patients and clears "
        f"{pct(b['cut']['spec'])}% of MSS patients. Cross-validated AUROC {led['auroc']:.2f} (95% CI "
        f"{led['ci_lo']:.2f}–{led['ci_hi']:.2f}).",
        f"A score, not a probability: the model was trained with balanced classes, while {b['n_pos']} of "
        f"{b['n_train']} training patients were MSIMUT.",
        f"The model partly recognises hospitals: their mean embeddings identify the institution at "
        f"{led['inst_bal_acc']:.2f} balanced accuracy, and the sibling check shifts scores by "
        f"{led['sib_shift_sd']:+.2f} score SD.",
        "MSIMUT means microsatellite unstable or highly mutated, so it includes hypermutated MSS tumours.",
        "Phikon was pretrained on TCGA images without labels, so it has seen these slides. The tissue map was fitted "
        "on CRC-VAL-HE-7K tissue types (no MSI labels). PLIP is for research use only.",
        "Research demo, not a diagnostic device.",
    ]
    return out


def why(r, scored: list[dict], usable: list[dict], b: dict) -> str:
    if r.logit is None:
        return r.message or ""
    word = "MSI-like" if r.logit >= 0 else "MSS-like"
    m = concept_means(usable)
    if m is None:
        return f"{word}: no tile passed the nucleus quality check, so the biology cannot be compared."
    ref = b["ref_concepts"]
    p = pct((ref.loc[ref.label == "MSS", "til"] < m["til"]).mean())
    qc = sorted([t for t in scored if t["qc"]], key=lambda t: t["logit"], reverse=True)
    parts = []
    if len(qc) >= 2 * 2:
        k = min(TOP_N, len(qc) // 2)
        lead = qc[:k] if r.logit >= 0 else qc[-k:]
        rest = qc[k:] if r.logit >= 0 else qc[:-k]
        a, c = (np.mean([t["concepts"]["til"] for t in x]) for x in (lead, rest))
        side = "up" if r.logit >= 0 else "down"
        more = "more" if a > c else "fewer"
        parts.append(f"the tiles pushing the score {side} hold {more} tumour-infiltrating lymphocytes than the rest "
                     f"(TIL share {pct(a)}% vs {pct(c)}%)")
    agrees = (p >= 50) == (r.logit >= 0)
    til = f"this patient's TIL share is above {p}% of MSS training patients"
    if agrees:
        return f"{word}: " + "; ".join(parts + [til]) + "."
    return f"{word} despite a TIL share {'typical of MSS' if r.logit >= 0 else 'higher than most MSS'} patients " \
           f"({til})" + (f"; {parts[0]}" if parts else "") + "."
