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
    assert len(a["values"]["regions"]) == 6 and len(a["sources"]) == 6
    lo, hi = cases.EDIT_SIZE_PPM
    assert all(lo <= abs(e["value"]) <= hi for e in a["values"]["regions"].values())
    signs = {np.sign(e["value"]) for s in range(10)
             for e in cases.draw_augmentations(challenge.SHI_ATLAS, "standard", s)["values"]["regions"].values()}
    assert signs == {-1.0, 1.0}
    for s in range(20):        # one side per structure, never the small nuclei
        edited = list(cases.draw_augmentations(challenge.SHI_ATLAS, "standard", s)["values"]["regions"])
        bases = [n[:-2] for n in edited]
        assert len(set(bases)) == len(bases) and set(bases) <= set(cases.DEFAULT_EDIT_STRUCTURES)
    assert cases.draw_augmentations(challenge.SHI_ATLAS, "intact", 3)["values"] is None
    with pytest.raises(ValueError):
        cases.draw_augmentations(challenge.SHI_ATLAS, {"global_scale": 1.3}, 3)


def _blocks():
    """A label map of 2 x 4 blocks along x: A_L B_L C_L D_L | A_R B_R C_R D_R, where A touches B,
    B touches C (both sides), C and D are apart, and the two sides are apart."""
    names = {}
    reg = np.zeros((40, 12, 12), np.int32)
    k = 1
    for side, x0 in (("L", 0), ("R", 22)):
        for i, b in enumerate("ABCD"):
            x = x0 + [0, 4, 8, 14][i]
            reg[x:x + 4, 2:10, 2:10] = k
            names[k] = (f"{b}_{side}", "")
            k += 1
    return reg, names


def test_touching_pairs_and_non_touching_edits():
    reg, names = _blocks()
    lab = {n: k for k, (n, _) in names.items()}
    pairs = cases.touching_pairs(reg)
    assert (lab["A_L"], lab["B_L"]) in pairs and (lab["B_L"], lab["C_L"]) in pairs
    assert (lab["C_L"], lab["D_L"]) not in pairs and (lab["D_L"], lab["A_R"]) not in pairs
    reg2 = reg.copy()                  # C_L ends at x = 11, D_L starts at x = 14
    reg2[12, 3, 3] = lab["C_L"]        # two voxels that meet only at a corner: touching counts
    reg2[13, 4, 4] = lab["D_L"]        # all 26 neighbours
    assert (lab["C_L"], lab["D_L"]) in cases.touching_pairs(reg2)
    aug = {"region_offsets": {"count": 4, "size_ppm": [0.05, 0.1], "structures": ["A", "B", "C", "D"]},
           "focal_sources": None}
    for s in range(30):
        plan = cases.draw_augmentations(names, aug, s, regions=reg)
        edited = sorted(plan["values"]["regions"])
        # all four fit (A and C on one side, B on the other), and no two edited regions touch
        assert len(edited) == 4
        assert not [p for p in pairs if names[p[0]][0] in edited and names[p[1]][0] in edited]
    # without a label map every structure can be drawn
    assert len(cases.draw_augmentations(names, aug, 1)["values"]["regions"]) == 4


def test_focal_sources_make_up_the_hidden_features():
    reg, names = _blocks()
    # A and B touch on both sides: at most 2 edits (A on one side, B on the other)
    aug = {"region_offsets": {"count": 6, "size_ppm": [0.05, 0.1], "structures": ["A", "B"]},
           "focal_sources": {"count": 2, "radius_mm": [2.5, 3.0], "size_ppm": [0.2, 0.3]}, "min_features": 12}
    plan = cases.draw_augmentations(names, aug, 5, regions=reg)
    assert len(plan["values"]["regions"]) == 2 and len(plan["sources"]) == 10


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("case")
    chi, mag, brain, regions = _head()
    subject = {"chi": chi, "magnitude": mag, "mask": brain, "regions": regions, "region_names": NAMES,
               "TEs": TES, "B0": 3.0, "B0_dir": [0.0, 0.0, 1.0], "TR": 0.035, "flip_angle": 15.0,
               "voxel_size": list(VOX), "affine": None, "noise_sigma": 3.0, "tissue_labels": None}
    aug = {"region_offsets": {"count": 2, "size_ppm": [0.05, 0.08]},
           "focal_sources": {"count": 1, "radius_mm": [2.5, 2.5], "size_ppm": [0.3, 0.3], "gap_mm": 1.0},
           }
    # warp=False: these tests are about the edits and grading; tests/test_heads.py covers warped heads
    kw = dict(subject=subject, source_edge_mm=4.0, source_region_gap_mm=1.5, log=lambda *a: None, warp=False)
    labelled = cases.make_case(str(tmp / "c"), 7, aug, give_labels=True, **kw)
    plain = cases.make_case(str(tmp / "p"), None, aug, **kw)          # defaults: secret seed, no labels
    return labelled, plain


def test_case_layout_and_answer_key(case):
    case, plain = case
    key = json.load(open(os.path.join(case["answer_dir"], "answer_key.json")))
    rows = {r["region"]: r for r in key["regions"]}
    assert rows["focal_01"]["action"] == "focal" and abs(rows["focal_01"]["value"]) == pytest.approx(0.3)
    assert sum(r["action"] == "offset" for r in rows.values()) == 1      # GP is the only bilateral structure
    used = open(os.path.join(case["answer_dir"], "values_used.yaml")).read()
    assert "focal_01" in used and "r2star_per_ppm" in used
    assert os.path.exists(os.path.join(case["answer_dir"], "grading_spec.json"))
    # the task's label table names the focal region, nothing about its sign or size
    tsv = os.path.join(case["task_dir"], "derivatives", "regions", "sub-01", "anat", "sub-01_desc-regions_dseg.tsv")
    text = open(tsv).read()
    assert "focal_01" in text and "0.3" not in text
    for root, _, fs in os.walk(case["task_dir"]):
        for f in fs:
            if f.endswith(".json"):
                t = open(os.path.join(root, f)).read().lower()
                assert "r2star" not in t and "focal" not in t
    # by default the task is only what a scanner gives: no label map; the seed is a long secret one
    assert not os.path.exists(os.path.join(plain["task_dir"], "derivatives"))
    assert plain["seed"] > 2 ** 64
    assert str(plain["seed"]) in open(os.path.join(plain["answer_dir"], "generation.json")).read()


def _truth_strings(answer_dir, seed):
    """Every way the hidden truth could be written: edit and focal values at the precisions a log
    would use, the edited region names, the focal source names and the seed."""
    import yaml
    used = yaml.safe_load(open(os.path.join(answer_dir, "values_used.yaml")))
    vals = [e["value"] for e in used["regions"].values()]
    vals += [f["delta_ppm"] for f in (used.get("focal") or {}).values()]
    out = {str(seed)}
    for v in vals:
        for fmt in ("{:+.4f}", "{:.4f}", "{:+.5f}", "{:.5f}"):
            out.add(fmt.format(v))
            out.add(fmt.format(abs(v)))
    out |= set(used["regions"]) | set(used.get("focal") or {})
    if used.get("r2star_per_ppm") is not None:
        out.add(f"{used['r2star_per_ppm']:.1f}")
    hp = os.path.join(answer_dir, "head.json")
    if os.path.exists(hp):          # the warped head: warp, drawn class values, texture coefficients
        head = json.load(open(hp))
        w = head["warp_params"]
        nums = w["rotation_deg"] + w["scale"] + w["shear"] + [w["elastic_sd_mm"]]
        nums += list(head["class_offsets_from_wm_ppm"].values()) + [head["texture_params"]["amp"]]
        nums += list(head["value_draws"]["group_factor"].values()) + [head["value_draws"]["global_contrast"]]
        nums += list(head["texture_params"].get("b_ppm_per_r2star", {}).values())
        for v in nums:
            if abs(v) > 1e-3 and abs(abs(v) - 1) > 1e-3:      # 4-5 decimals: 3 would match echo times
                for fmt in ("{:.4f}", "{:.5f}"):
                    out.add(fmt.format(abs(v)))
        out.add(str(head["seed"]))
    return out


def test_case_output_does_not_reveal_the_truth(tmp_path, capfd):
    """Neither the run's output nor the task folder may show the edits, the focal signs or the seed."""
    chi, mag, brain, regions = _head()
    subject = {"chi": chi, "magnitude": mag, "mask": brain, "regions": regions, "region_names": NAMES,
               "TEs": TES, "B0": 3.0, "B0_dir": [0.0, 0.0, 1.0], "TR": 0.035, "flip_angle": 15.0,
               "voxel_size": list(VOX), "affine": None, "noise_sigma": 3.0, "tissue_labels": None}
    aug = {"region_offsets": {"count": 2, "size_ppm": [0.05, 0.08]},
           "focal_sources": {"count": 1, "radius_mm": [2.5, 2.5], "size_ppm": [0.3, 0.3], "gap_mm": 1.0}}
    capfd.readouterr()
    c = cases.make_case(str(tmp_path / "c"), None, aug, subject=subject, source_edge_mm=4.0,
                        source_region_gap_mm=1.5)          # default log: print
    printed = "".join(capfd.readouterr())
    assert c["task_dir"] in printed and c["answer_dir"] in printed
    assert c["head"] and os.path.exists(os.path.join(c["answer_dir"], "head.json"))   # warped by default
    secrets_ = _truth_strings(c["answer_dir"], c["seed"])
    assert secrets_ and not [t for t in secrets_ if t in printed]
    for root, _, fs in os.walk(c["task_dir"]):
        for f in fs:
            assert not [t for t in secrets_ if t in f]
            if f.endswith((".json", ".tsv", ".txt")):
                text = open(os.path.join(root, f)).read()
                assert not [t for t in secrets_ if t in text], f
            else:          # NIfTI headers and extensions: no seed or plan text
                img = nib.load(os.path.join(root, f))
                hdr = bytes(img.header["descrip"]) + b"".join(e.get_content() for e in img.header.extensions)
                assert not [t for t in secrets_ if t.encode() in hdr], f


def test_grade_case_truth_passes_and_cheats_fail(case, tmp_path):
    ans = case[1]["answer_dir"]        # grading from the map needs no labels in the task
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


def test_hidden_feature_directions_and_closeness(case, tmp_path, capsys):
    ans = case[1]["answer_dir"]
    img = nib.load(os.path.join(ans, "chi.nii.gz"))
    truth = np.asarray(img.dataobj, np.float32)
    mask = np.asarray(nib.load(os.path.join(ans, "mask.nii.gz")).dataobj) > 0

    def grade(a, name):
        p = str(tmp_path / name)
        nib.save(nib.Nifti1Image(np.where(mask, a, 0).astype(np.float32), img.affine), p)
        return cases.grade_case(ans, chi_map=p)

    t = grade(truth + 0.01, "t.nii.gz")
    kinds = sorted(f["kind"] for f in t["features"])
    assert kinds == ["edit", "focal"] and t["direction"]["k"] == t["direction"]["n"] == 2
    assert t["direction"]["p_binomial"] == pytest.approx(0.25)
    assert t["closeness"]["E"] == pytest.approx(0.0, abs=1e-3)
    half = grade(truth * 0.5, "h.nii.gz")
    assert half["closeness"]["E"] == pytest.approx(0.5, abs=0.02) and half["direction"]["k"] == 2
    neg = grade(-truth, "n.nii.gz")
    assert neg["direction"]["k"] == 0 and neg["closeness"]["E"] == pytest.approx(2.0, abs=0.05)
    assert neg["direction"]["p_binomial"] == pytest.approx(1.0)
    flat = grade(np.where(mask, 0.001, 0), "f.nii.gz")          # no features: E = 1, directions wrong
    assert flat["direction"]["k"] == 0 and flat["closeness"]["E"] == pytest.approx(1.0, abs=1e-3)
    # region means only: the focal contrast is missing, counts as wrong and measured 0
    sub = cases.grade_case(ans, submission=dict(t["measured_means_ppm"]))
    foc = [f for f in sub["features"] if f["kind"] == "focal"]
    assert foc and all(f["missing"] and not f["direction_correct"] for f in foc)
    assert sub["direction"]["k"] == 1 and sub["closeness"]["E_focal"] is None
    # the text report shows the directions and E as information
    assert challenge.main(["grade", ans, "--chi-map", str(tmp_path / "t.nii.gz")]) == 0
    assert "direction right for 2/2" in capsys.readouterr().out


def test_r2star_follows_chi_edits(tmp_path):
    """Edited regions get ΔR2* = slope x Δχ (slope fitted on the subject), so their magnitude decay
    changes with their χ; without the coupling the magnitude of an edited region is unchanged."""
    chi, mag, brain, regions = _head()
    vp = tmp_path / "v.yaml"
    vp.write_text("regions:\n  GP_L: {action: offset, value: 0.1}\n")
    kw = dict(values=challenge.load_values(str(vp)), seed=3, noise_sigma=0.0, upsample=1.0, log=lambda *a: None)
    outs = {}
    for c in (True, False):
        d = tmp_path / str(c)
        outs[c] = challenge.make_challenge(chi, mag, brain, regions, NAMES, TES, VOX, task_dir=str(d / "task"),
                                           answer_dir=str(d / "answers"), r2star_coupling=c, **kw)
    cp = outs[True]["generation"]["r2star_coupling"]
    assert cp["n_regions"] >= 3 and np.isfinite(cp["slope_per_ppm"])
    assert outs[False]["generation"]["r2star_coupling"] is None

    def last_echo(o):
        p = os.path.join(o["task_dir"], "sub-01", "anat", f"sub-01_echo-{len(TES)}_part-mag_MEGRE.nii.gz")
        return np.asarray(nib.load(p).dataobj, np.float32)
    lab = np.asarray(nib.load(os.path.join(outs[True]["answer_dir"], "regions.nii.gz")).dataobj)
    gp_l = lab == 1
    ratio = last_echo(outs[True])[gp_l].mean() / last_echo(outs[False])[gp_l].mean()
    expected = np.exp(-cp["slope_applied_per_ppm"] * 0.1 * TES[-1])
    assert ratio == pytest.approx(expected, rel=0.02)
    far = brain & (lab == 0)
    assert np.allclose(last_echo(outs[True])[far], last_echo(outs[False])[far], rtol=1e-4, atol=1e-3)


def test_fit_r2star_chi_slope_recovers_a_known_slope():
    rng = np.random.default_rng(0)
    regions = np.repeat(np.arange(1, 9), 100).reshape(8, 10, 10)
    chi = (regions * 0.02 + rng.normal(0, 0.005, regions.shape)).astype(np.float32)
    r2s = 20 + 120 * chi + rng.normal(0, 1, regions.shape)
    fit = challenge.fit_r2star_chi_slope(r2s, chi, regions, np.ones(regions.shape, bool))
    assert fit["slope_per_ppm"] == pytest.approx(120, rel=0.05) and fit["pearson_r"] > 0.99


def test_grade_chi_map_uses_the_tolerance_flags(case, tmp_path, capsys):
    ans = case[1]["answer_dir"]
    img = nib.load(os.path.join(ans, "chi.nii.gz"))
    wrong = str(tmp_path / "wrong.nii.gz")
    nib.save(nib.Nifti1Image(np.asarray(img.dataobj, np.float32) * 3.0, img.affine), wrong)
    capsys.readouterr()
    assert challenge.main(["grade", ans, "--chi-map", wrong, "--json"]) == 0
    strict = json.loads(capsys.readouterr().out)
    assert strict["tolerances"]["contrast_abs_ppm"] == 0.015
    assert not all(c["pass"] for c in strict["contrasts"] if c["edited"])
    assert challenge.main(["grade", ans, "--chi-map", wrong, "--json", "--tolerance", "5",
                           "--relative-tolerance", "3"]) == 0
    loose = json.loads(capsys.readouterr().out)
    assert loose["tolerances"]["contrast_abs_ppm"] == 5 and loose["tolerances"]["contrast_rel"] == 3
    assert all(c["pass"] for c in loose["contrasts"] if c["edited"])


def test_case_refuses_a_used_folder_unless_overwrite(tmp_path):
    chi, mag, brain, regions = _head()
    subject = {"chi": chi, "magnitude": mag, "mask": brain, "regions": regions, "region_names": NAMES,
               "TEs": TES, "B0": 3.0, "B0_dir": [0.0, 0.0, 1.0], "TR": 0.035, "flip_angle": 15.0,
               "voxel_size": list(VOX), "affine": None, "noise_sigma": 0.0, "tissue_labels": None}
    kw = dict(subject=subject, upsample=1.0, log=lambda *a: None)
    out = str(tmp_path / "c")
    cases.make_case(out, 1, "intact", **kw)
    with pytest.raises(challenge.InputError, match="--overwrite"):
        cases.make_case(out, 2, "intact", **kw)
    (tmp_path / "c" / "answers" / "notes.txt").write_text("mine")
    cases.make_case(out, 2, "intact", overwrite=True, **kw)
    assert json.load(open(os.path.join(out, "answers", "generation.json")))["seed"] == 2
    assert (tmp_path / "c" / "answers" / "notes.txt").read_text() == "mine"       # only our files are removed


def test_make_warns_on_a_used_folder_and_overwrite_clears_old_echoes(tmp_path):
    chi, mag, brain, regions = _head()
    logs = []
    kw = dict(noise_sigma=0.0, upsample=1.0, log=logs.append, seed=1,
              task_dir=str(tmp_path / "task"), answer_dir=str(tmp_path / "answers"))
    challenge.make_challenge(chi, mag, brain, regions, NAMES, TES, VOX, **kw)
    challenge.make_challenge(chi, mag, brain, regions, NAMES, TES, VOX, acq_TEs=TES[:2], **kw)
    assert any("WARNING" in m for m in logs)
    anat = tmp_path / "task" / "sub-01" / "anat"
    assert (anat / f"sub-01_echo-{len(TES)}_part-mag_MEGRE.nii.gz").exists()      # earlier behaviour kept
    challenge.make_challenge(chi, mag, brain, regions, NAMES, TES, VOX, acq_TEs=TES[:2], overwrite=True, **kw)
    assert sorted(os.listdir(anat)) == sorted(f"sub-01_echo-{i}_part-{p}_MEGRE.{x}" for i in (1, 2)
                                              for p in ("mag", "phase") for x in ("nii.gz", "json"))


def test_r2star_coupling_falls_back_without_enough_regions(tmp_path):
    chi, mag, brain, regions = _head()
    regions = np.where(regions == 1, 1, 0)         # one region: no slope can be fitted
    vp = tmp_path / "v.yaml"
    vp.write_text("regions:\n  GP_L: {action: offset, value: 0.1}\n")
    o = challenge.make_challenge(chi, mag, brain, regions, NAMES, TES, VOX, task_dir=str(tmp_path / "t"),
                                 answer_dir=str(tmp_path / "a"), values=challenge.load_values(str(vp)), seed=1,
                                 noise_sigma=0.0, upsample=1.0, log=lambda *a: None)
    cp = o["generation"]["r2star_coupling"]
    assert cp["slope_per_ppm"] == challenge.R2STAR_CHI_SLOPE_DEFAULT and cp["fit"].startswith("default")
