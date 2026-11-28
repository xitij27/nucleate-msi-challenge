import io

import numpy as np
import pytest
from PIL import Image

import data
from engine import Engine


@pytest.fixture(scope="module")
def eng():
    return Engine()


def png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def small_train(eng):
    pat = data.catalog().patients
    return pat[pat.split == "train"].sort_values("n_tiles").index[0]


def test_patient_matches_out_of_fold(eng, small_train):
    r = eng.score_patient(small_train)
    oof = eng.bundle["oof"].set_index("patient_id").logit[small_train]
    assert r.route == "fold" and r.label in {"MSIMUT", "MSS"}
    assert r.logit == pytest.approx(oof, abs=1e-4)
    scored = [t["logit"] for t in r.tiles if t["status"] == "scored"]
    assert r.logit == pytest.approx(np.mean(scored), abs=1e-6)


def test_renamed_upload_and_duplicates_score_the_same(eng, small_train):
    ids = data.patient_tiles(small_train)
    files = [(f"x{k}.png", data.tile_path(i).read_bytes()) for k, i in enumerate(ids)]
    a = eng.score_patient(small_train)
    (r,), rejected = eng.score_files(files + files[:2])
    assert not rejected and r.origin == "dataset" and r.patient_id == small_train
    assert r.logit == pytest.approx(a.logit, abs=1e-6) and r.duplicates == 2


def test_test_patient_uses_final_model_and_has_no_label(eng):
    pat = data.catalog().patients
    tid = pat[pat.split == "test"].index[0]
    one = data.patient_tiles(tid)[:3]
    (r,), _ = eng.score_files([(i, data.tile_path(i).read_bytes()) for i in one])
    assert r.route == "final" and r.label is None and r.split == "test"


def test_blank_tile_and_wrong_size(eng):
    blank = png(np.full((224, 224, 3), 250, np.uint8))
    wide = png(np.full((380, 512, 3), 200, np.uint8))
    results, rejected = eng.score_files([("blank.png", blank), ("wide.png", wide), ("junk.png", b"not a png")])
    assert [x["reason"] for x in rejected] == ["not a challenge tile: 512 × 380", "not a readable image"]
    (r,) = results
    assert r.origin == "unknown" and r.route == "final" and r.logit is None
    assert r.message.startswith("no usable tiles")


def test_mixed_upload_splits_by_patient(eng, small_train):
    pat = data.catalog().patients
    tid = pat[pat.split == "test"].index[0]
    files = [(i, data.tile_path(i).read_bytes()) for i in data.patient_tiles(small_train)[:2]]
    files += [(i, data.tile_path(i).read_bytes()) for i in data.patient_tiles(tid)[:2]]
    results, _ = eng.score_files(files)
    assert {r.patient_id for r in results} == {small_train, tid}
    assert {r.route for r in results} == {"fold", "final"}


def test_heatmap(eng, small_train):
    r = eng.score_patient(small_train)
    i = next(t["i"] for t in r.tiles if t["status"] == "scored")
    h = eng.heatmap(r, i)
    assert np.array(h["grid"]).shape == (7, 7)
    assert h["base"] == pytest.approx(r.tiles[i]["logit"], abs=1e-4)
