import pandas as pd
import pytest

import data
from data_overview import tile_stats


def test_bytes_stats_match_path_stats():
    for image_id in data.catalog().tiles.image_id[:5]:
        p = data.tile_path(image_id)
        assert data.tile_stats_bytes(p.read_bytes()) == tile_stats(str(p))


def test_colour_z_matches_audit():
    t = data.catalog().tiles.head(200)
    for _, r in t.iterrows():
        assert data.colour_z(r) == pytest.approx(r.colour_robust_z, abs=1e-6)


def test_b1_reproduces_gate():
    gate = pd.read_csv("derived/tile_tissue.csv").set_index("image_id").gate
    t = data.catalog().tiles
    some = t[t.patient_id.isin(t.patient_id.unique()[:3])].image_id.tolist()
    dropped = gate[~gate].index.tolist()
    assert len(dropped) == 124
    for image_id in some + dropped:
        s = data.tile_stats_bytes(data.tile_path(image_id).read_bytes())
        assert (data.b1_status(s, data.colour_z(s)) == "ok") == bool(gate[image_id]), image_id


def test_identify():
    t = data.catalog().tiles.iloc[0]
    assert data.identify(t.md5, "whatever.png") == {"image_id": t.image_id, "patient_id": t.patient_id,
                                                    "origin": "dataset"}
    assert data.identify("0" * 32, f"{t.patient_id}_tile_001.png")["origin"] == "filename"
    assert data.identify("0" * 32, "foo.png") == {"image_id": None, "patient_id": None, "origin": "unknown"}


def test_patient_info_hides_test_labels():
    pat = data.catalog().patients
    test_id = pat[pat.split == "test"].index[0]
    assert data.patient_info(test_id)["label"] is None
    train_id = pat[pat.split == "train"].index[0]
    assert data.patient_info(train_id)["label"] in {"MSIMUT", "MSS"}
