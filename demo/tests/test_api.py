import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

import data
import server


@pytest.fixture(scope="module")
def client():
    from engine import Engine
    server.state["engine"] = Engine()
    return TestClient(server.app)


def snapshot():
    return {p: p.stat().st_mtime for d in ("results", "cache") for p in server.ROOT.joinpath(d).rglob("*")
            if p.is_file()}


def test_patients(client):
    j = client.get("/api/patients").json()
    assert len(j["patients"]) == 360 and len(j["examples"]) == 6
    assert all(p["label"] is None for p in j["patients"] if p["split"] == "test")


def test_tile_route_refuses_paths(client):
    assert client.get("/api/tile/..%2F..%2Fetc%2Fpasswd").status_code == 404
    assert client.get("/api/tile/nope.png").status_code == 404
    first = data.catalog().tiles.image_id.iloc[0]
    assert client.get(f"/api/tile/{first}").headers["content-type"] == "image/png"


def test_upload_with_a_truncated_png(client):
    ids = data.patient_tiles(data.catalog().patients.query("split == 'train'").index[0])[:2]
    good = [("files", (i, data.tile_path(i).read_bytes(), "image/png")) for i in ids]
    bad = ("files", ("broken.png", data.tile_path(ids[0]).read_bytes()[:500], "image/png"))
    j = client.post("/api/score/upload", files=good + [bad]).json()
    assert len(j["results"]) == 1 and [r["filename"] for r in j["rejected"]] == ["broken.png"]
    res = j["results"][0]
    assert set(res["panels"]) == {"verdict", "top", "tissue", "biology", "caveats", "why"}
    i = next(t["i"] for t in res["tiles"] if t["status"] == "scored")
    h = client.get(f"/api/heatmap/{res['rid']}/{i}").json()
    assert np.array(h["grid"]).shape == (7, 7)
    L = client.get(f"/api/layers/{res['rid']}/{i}").json()
    assert set(L) == {"lymphocytes", "tumour_nuclei", "mucin", "necrosis", "hematoxylin"}
    assert all(v["src"].startswith("data:image/png;base64,") for v in L.values())


def test_test_patient_writes_nothing(client):
    before = snapshot()
    tid = data.catalog().patients.query("split == 'test'").index[1]
    j = client.post(f"/api/score/patient/{tid}").json()["result"]
    assert j["label"] is None and j["route"] == "final"
    time.sleep(0.1)
    assert snapshot() == before
