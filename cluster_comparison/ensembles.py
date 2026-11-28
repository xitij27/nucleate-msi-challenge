"""Approach 8: ensembles by averaging within-seed percentile ranks of OOF predictions (no fitted weights, so no
nested CV is needed; the members are chosen a priori as 'best of track', which is mildly optimistic - see report).
Test: average of percentile ranks of the members' test predictions.

python comparison/ensembles.py <name> <member1> <member2> [...]
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def ensemble(name, members):
    oofs, tests, metas = [], [], []
    for m in members:
        o = pd.read_csv(C.COMP / "oof" / f"{m}.csv")
        o["r"] = o.groupby("seed").prob.rank(pct=True)
        oofs.append(o.set_index(["patient_id", "seed"]).r)
        t = pd.read_csv(C.COMP / "test_pred" / f"{m}.csv").set_index("patient_id").prob_msi
        tests.append(t.rank(pct=True))
        mp = C.COMP / "meta" / f"{m}.json"
        metas.append(json.loads(mp.read_text()) if mp.exists() else {})
    oof = pd.concat(oofs, axis=1).mean(1).rename("prob").reset_index()
    test = pd.concat(tests, axis=1).mean(1).rename("prob_msi").reset_index()
    rt = sum((x.get("feat_runtime_min") or 0) + (x.get("eval_runtime_min") or 0) for x in metas)
    hws = "; ".join(sorted({x.get("hardware", "") for x in metas}))
    interp = "partly" if any(x.get("interpretable") == "yes" for x in metas) else "no"
    C.save_preds(name, oof, test, meta=dict(family="ensemble", members=members, feat_runtime_min=round(rt, 1),
                                            hardware=hws, interpretable=interp, rep=metas[-1].get("rep", members[-1])))


if __name__ == "__main__":
    ensemble(sys.argv[1], sys.argv[2:])
