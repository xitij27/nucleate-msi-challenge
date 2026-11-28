import numpy as np
import pandas as pd
import pytest

import build_bundle


@pytest.fixture(scope="module")
def bundle():
    if not build_bundle.BUNDLE.exists():
        build_bundle.main()
    return build_bundle.load_bundle()


def test_folds_reproduce_logged_oof(bundle):
    logged = pd.read_csv("results/oof/wp4_phikon_tumgate.csv").set_index("patient_id").seed0
    ours = bundle["oof"].set_index("patient_id").logit
    assert np.abs(ours - logged.loc[ours.index]).max() < 1e-6


def test_every_training_patient_has_a_fold_that_held_out_its_institution(bundle):
    import harness
    pat = harness.load_patients().set_index("patient_id")
    assert len(bundle["patient_fold"]) == 265
    for p, k in bundle["patient_fold"].items():
        assert pat.at[p, "institution"] in bundle["folds"][k]["institutions"]
        trained_on = set(pat.index) - set(bundle["folds"][k]["patients"])
        assert not set(pat.loc[list(trained_on), "institution"]) & {pat.at[p, "institution"]}


def test_plip_prompts_reproduce_concepts(bundle):
    e = np.load("cache/plip.npz")
    pr = bundle["prompts"]
    L = pr["logit_scale"] * e["X"][:500] @ pr["T"].T
    S = np.exp(L - L.max(1, keepdims=True))
    S /= S.sum(1, keepdims=True)
    ref = pd.read_csv("derived/tile_concepts.csv").set_index("image_id").loc[e["image_id"][:500]]
    assert np.abs(S - ref[[f"plip_{k}" for k in pr["keys"]]].to_numpy()).max() < 1e-3


def test_cut_off(bundle):
    assert round(bundle["cut"]["sens"], 2) == 0.62
    assert round(bundle["cut"]["spec"], 2) == 0.82
    assert bundle["rectum"] == {"n": 74, "pos": 2}
