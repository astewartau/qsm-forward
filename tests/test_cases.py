"""Wiring tests for qsm_forward.cases (small synthetic head; fast)."""
import json
import os

import nibabel as nib
import numpy as np
import pytest

from qsm_forward import cases, challenge
from test_challenge import NAMES, TES, VOX, _head


def test_draws_are_seeded_and_signed():
    a = cases.draw_augmentations(challenge.SHI_ATLAS, "standard", 3)
    b = cases.draw_augmentations(challenge.SHI_ATLAS, "standard", 3)
    c = cases.draw_augmentations(challenge.SHI_ATLAS, "standard", 4)
    assert a["values"] == b["values"] and a["values"] != c["values"]
    assert len(a["values"]["regions"]) == 6 and len(a["sources"]) == 4
    assert all(0.04 <= abs(e["value"]) <= 0.10 for e in a["values"]["regions"].values())
    signs = {np.sign(e["value"]) for s in range(10)
             for e in cases.draw_augmentations(challenge.SHI_ATLAS, "standard", s)["values"]["regions"].values()}
    assert signs == {-1.0, 1.0}
    for s in range(20):        # one side per structure, never the small nuclei
        edited = list(cases.draw_augmentations(challenge.SHI_ATLAS, "standard", s)["values"]["regions"])
        bases = [n[:-2] for n in edited]
        assert len(set(bases)) == len(bases) and set(bases) <= set(cases.DEFAULT_EDIT_STRUCTURES)
    assert cases.draw_augmentations(challenge.SHI_ATLAS, "intact", 3)["values"] is None
    g = cases.draw_augmentations(challenge.SHI_ATLAS, "standard+scale", 3)["global_scale"]
    assert 0.7 <= g <= 0.85 or 1.2 <= g <= 1.5


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("case")
    chi, mag, brain, regions = _head()
    subject = {"chi": chi, "magnitude": mag, "mask": brain, "regions": regions, "region_names": NAMES,
               "TEs": TES, "B0": 3.0, "B0_dir": [0.0, 0.0, 1.0], "TR": 0.035, "flip_angle": 15.0,
               "voxel_size": list(VOX), "affine": None, "noise_sigma": 3.0, "tissue_labels": None}
    aug = {"region_offsets": {"count": 2, "size_ppm": [0.05, 0.08]},
           "focal_sources": {"count": 1, "radius_mm": [2.5, 2.5], "size_ppm": [0.3, 0.3], "gap_mm": 1.0},
           "global_scale": 1.3}
    return cases.make_case(str(tmp / "c"), 7, aug, subject=subject, source_edge_mm=4.0,
                           source_region_gap_mm=1.5, log=lambda *a: None)


def test_case_layout_and_answer_key(case):
    key = json.load(open(os.path.join(case["answer_dir"], "answer_key.json")))
    rows = {r["region"]: r for r in key["regions"]}
    assert rows["focal_01"]["action"] == "focal" and abs(rows["focal_01"]["value"]) == pytest.approx(0.3)
    assert sum(r["action"] == "offset" for r in rows.values()) == 1      # GP is the only bilateral structure
    used = open(os.path.join(case["answer_dir"], "values_used.yaml")).read()
    assert "global_scale: 1.3" in used and "focal_01" in used
    assert os.path.exists(os.path.join(case["answer_dir"], "grading_spec.json"))
    # the task's label table names the focal region, nothing about its sign or size
    tsv = os.path.join(case["task_dir"], "derivatives", "regions", "sub-01", "anat", "sub-01_desc-regions_dseg.tsv")
    text = open(tsv).read()
    assert "focal_01" in text and "0.3" not in text
    for root, _, fs in os.walk(case["task_dir"]):
        for f in fs:
            if f.endswith(".json"):
                t = open(os.path.join(root, f)).read().lower()
                assert "scale" not in t and "focal" not in t


def test_grade_case_truth_passes_and_cheats_fail(case, tmp_path):
    ans = case["answer_dir"]
    img = nib.load(os.path.join(ans, "chi.nii.gz"))
    truth = np.asarray(img.dataobj, np.float32)
    mask = np.asarray(nib.load(os.path.join(ans, "mask.nii.gz")).dataobj) > 0

    def save(a, name):
        p = str(tmp_path / name)
        nib.save(nib.Nifti1Image(np.where(mask, a, 0).astype(np.float32), img.affine), p)
        return p

    good = cases.grade_case(ans, chi_map=save(truth + 0.02, "offset.nii.gz"))   # a constant offset is fine
    assert good["passed"] and good["slope"] == pytest.approx(1.0, abs=0.02)
    small = cases.grade_case(ans, chi_map=save(truth * 0.001, "ms.nii.gz"))     # TE in ms
    assert not small["slope_pass"] and not small["passed"]
    flipped = cases.grade_case(ans, chi_map=save(-truth, "neg.nii.gz"))
    assert not flipped["passed"] and not all(f["pass"] for f in flipped["focal"])
    # region means only (no focal checks) also grade
    sub = {k: v for k, v in good["measured_means_ppm"].items()}
    assert cases.grade_case(ans, submission=sub)["passed"]
    # the CLI path
    assert challenge.main(["grade", ans, "--chi-map", save(truth, "t.nii.gz")]) == 0
