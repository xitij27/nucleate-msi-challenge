import re

import pytest

import explain
from build_bundle import load_bundle
from engine import GroupResult, sigmoid


@pytest.fixture(scope="module")
def b():
    return load_bundle()


def result(logit, n, til=0.1, organ="colon", split="train", route="fold"):
    tiles = [{"i": i, "image_id": None, "md5": str(i), "filename": "", "status": "scored",
              "logit": (logit + (i - n / 2) * 0.1), "tissue": "TUM", "p": {"TUM": 0.9},
              "concepts": {"til": til * (1 + 0.01 * i), "mucinous": 0.1, "necrosis": 0.01}, "qc": True}
             for i in range(n)]
    if n:
        mean = sum(t["logit"] for t in tiles) / n
        for t in tiles:
            t["logit"] += logit - mean
    return GroupResult("r", "TCGA-AA-0000", split, organ, "MSIMUT" if split == "train" else None, "X", "dataset",
                       route, 0 if route == "fold" else None, logit, sigmoid(logit), None, tiles)


def test_context_line(b):
    assert re.fullmatch(r"higher than (\d+% of MSS training patients|every MSS training patient)",
                        explain.panels(result(1.0, 20), b)["verdict"]["context"])
    assert re.fullmatch(r"lower than (\d+% of MSIMUT training patients|every MSIMUT training patient)",
                        explain.panels(result(-1.0, 20), b)["verdict"]["context"])


def test_single_tile_and_rectum_caveats(b):
    cav = explain.panels(result(0.5, 1, organ="rectum"), b)["caveats"]
    assert cav[0].startswith("Only 1 tile scored")
    assert any("2 of 74" in c for c in cav)


def test_no_correlation_below_eight_tiles(b):
    assert explain.panels(result(1.0, 7), b)["biology"]["til_r"] is None
    assert explain.panels(result(1.0, 8), b)["biology"]["til_r"] is not None


def test_disagreeing_biology_is_stated(b):
    low_til = float(b["ref_concepts"].til.quantile(0.05))
    assert "despite" in explain.panels(result(1.0, 20, til=low_til), b)["why"]
    high_til = float(b["ref_concepts"].til.quantile(0.95))
    assert "despite" not in explain.panels(result(1.0, 20, til=high_til), b)["why"]


def test_caveat_numbers_come_from_the_bundle(b):
    cav = " ".join(explain.panels(result(1.0, 20), b)["caveats"])
    assert f"{round(100 * b['cut']['sens'])}%" in cav and f"{b['ledger']['auroc']:.2f}" in cav
    assert f"{b['ledger']['inst_bal_acc']:.2f}" in cav


def test_test_patient_route(b):
    v = explain.panels(result(0.3, 20, split="test", route="final"), b)["verdict"]
    assert v["label"] is None and "no label" in v["route"]
