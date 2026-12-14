"""Wiring tests for qsm_forward.challenge (small synthetic head; fast)."""
import csv
import json
import os

import h5py
import nibabel as nib
import numpy as np
import pytest

from qsm_forward import challenge

SHAPE = (36, 40, 32)
VOX = (1.5, 1.5, 1.5)
TES = [0.004, 0.012, 0.020, 0.028]
NAMES = {1: ("GP_L", "globus pallidus, left"), 2: ("GP_R", "globus pallidus, right"), 3: ("CN_L", "caudate, left")}


def _head(seed=0):
    rng = np.random.default_rng(seed)
    g = np.meshgrid(*[(np.arange(n) - (n - 1) / 2) * v for n, v in zip(SHAPE, VOX)], indexing="ij")
    r = np.sqrt((g[0] / 24) ** 2 + (g[1] / 28) ** 2 + (g[2] / 22) ** 2)
    brain = r < 0.62
    head = r < 1.0
    skull = (r >= 0.72) & (r < 0.84)
    s0 = np.where(head, 1000.0, 0.0)
    s0[skull] = 100.0
    mag = np.stack([s0 * np.exp(-25.0 * t) for t in TES], -1) + rng.normal(0, 2, SHAPE + (len(TES),))
    chi = np.where(brain, 0.01 * np.sin(g[1] / 3.0) + rng.normal(0, 0.005, SHAPE), 0.0).astype(np.float32)
    regions = np.zeros(SHAPE, np.int32)
    regions[(np.abs(g[0] + 6) < 3) & (np.abs(g[1]) < 4) & (np.abs(g[2]) < 3)] = 1   # left at -x
    regions[(np.abs(g[0] - 6) < 3) & (np.abs(g[1]) < 4) & (np.abs(g[2]) < 3)] = 2
    regions[(np.abs(g[0] + 6) < 3) & (np.abs(g[1] - 9) < 3) & (np.abs(g[2]) < 3)] = 3
    chi[regions == 1] += 0.1
    chi[regions == 2] += 0.1
    return chi, np.abs(mag).astype(np.float32), brain, regions


def _values(tmp_path, text):
    p = tmp_path / "values.yaml"
    p.write_text(text)
    return challenge.load_values(str(p))


def test_edit_regions_keeps_texture_and_blends():
    chi, _, brain, regions = _head()
    resolved = {1: {"name": "GP_L", "action": "offset", "value": 0.05},
                2: {"name": "GP_R", "action": "set", "value": 0.2},
                3: {"name": "CN_L", "action": "scale", "value": 2.0}}
    out, info = challenge.edit_regions(chi, brain, regions, resolved, VOX, halo_mm=1.5, halo_sigma_mm=0.75)
    r1, r2, r3 = regions == 1, regions == 2, regions == 3
    assert np.allclose(out[r1] - chi[r1], 0.05, atol=1e-6)                 # uniform: texture kept
    assert out[r2].mean() == pytest.approx(0.2, abs=1e-5)
    assert np.allclose(out[r2] - chi[r2], out[r2][0] - chi[r2][0], atol=1e-6)
    assert np.allclose(out[r3], 2.0 * chi[r3], atol=1e-6)
    assert info[2]["mean_after"] == pytest.approx(0.2, abs=1e-5)
    # halo: unlabelled neighbours of region 1 change by less than the offset, far voxels not at all
    halo = (out != chi) & (regions == 0)
    assert halo.any()
    assert np.all(np.abs(out[halo] - chi[halo]) < 0.2)
    from scipy import ndimage as ndi
    far = brain & ~ndi.binary_dilation(regions > 0, iterations=2)
    assert np.array_equal(out[far], chi[far])


def test_values_file_actions_draws_and_base(tmp_path):
    v = _values(tmp_path, "regions:\n  GP_L: {action: offset, value: {uniform: [0.01, 0.02]}}\n"
                          "  GP_R: {action: reference, reference_ppm: 0.15}\n  CN_L: {action: keep}\n")
    a = challenge.resolve_values(v, NAMES, np.random.default_rng(3))
    b = challenge.resolve_values(v, NAMES, np.random.default_rng(3))
    assert a == b and set(a) == {1, 2}
    assert 0.01 <= a[1]["value"] <= 0.02
    assert a[2] == {"name": "GP_R", "action": "set", "value": 0.15, "requested": "reference"}
    with pytest.raises(ValueError):
        _values(tmp_path, "regions:\n  GP_L: {action: grow, value: 1}\n")
    with pytest.raises(ValueError):
        challenge.resolve_values(_values(tmp_path, "regions:\n  XX_L: {action: offset, value: 1}\n"), NAMES,
                                 np.random.default_rng(0))
    # shipped files load, every region of the Shi atlas is listed, the example builds on the default
    d = challenge.load_values(challenge.default_values_path("shi-default"))
    assert set(d["regions"]) == {n for n, _ in challenge.SHI_ATLAS.values()}
    assert all(e["action"] == "keep" and "reference_ppm" in e for e in d["regions"].values())
    ex = challenge.load_values(challenge.default_values_path("shi-example-asymmetry"))
    assert ex["regions"]["GP_L"]["action"] == "offset" and "reference_ppm" in ex["regions"]["GP_L"]
    assert ex["regions"]["GP_R"]["action"] == "keep"


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ch")
    vp = tmp / "values.yaml"
    vp.write_text("regions:\n  GP_L: {action: offset, value: 0.06}\n  CN_L: {action: set, value: {uniform: [0.0, 0.1]}}\n")
    chi, mag, brain, regions = _head()
    kw = dict(values=challenge.load_values(str(vp)), seed=5, B0=3.0, TR=0.035, flip_angle=15.0, noise_sigma=3.0,
              upsample=1.5, give_labels=True, log=lambda *a: None)
    outs = []
    for run in ("a", "b"):
        outs.append(challenge.make_challenge(chi, mag, brain, regions, NAMES, TES, VOX, task_dir=str(tmp / run / "task"),
                                             answer_dir=str(tmp / run / "answers"), **kw))
    return tmp, outs


def test_make_challenge_layout_and_answers(made):
    tmp, (a, _) = made
    task, ans = a["task_dir"], a["answer_dir"]
    anat = os.path.join(task, "sub-01", "anat")
    files = sorted(os.listdir(anat))
    assert len([f for f in files if f.endswith(".nii.gz")]) == 2 * len(TES)
    # sidecars carry acquisition fields only (nothing about simulation, noise or edits)
    side = json.load(open(os.path.join(anat, "sub-01_echo-2_part-phase_MEGRE.json")))
    assert set(side) <= {"EchoTime", "MagneticFieldStrength", "EchoNumber", "RepetitionTime", "FlipAngle", "ImageType"}
    assert side["EchoTime"] == pytest.approx(TES[1])
    # the task folder holds no truth, answers, values or generator names
    for root, _, fs in os.walk(task):
        for f in fs:
            assert not any(w in f.lower() for w in ("chi", "answer", "truth", "values", "field", "mask"))
            if f.endswith(".json") or f.endswith(".tsv"):
                text = open(os.path.join(root, f)).read().lower()
                assert "qsm-forward" not in text and "phantom" not in text and "offset" not in text
    assert os.path.exists(os.path.join(task, "derivatives", "regions", "sub-01", "anat", "sub-01_desc-regions_dseg.nii.gz"))
    # answers
    for f in ("answer_key.csv", "answer_key.json", "chi.nii.gz", "mask.nii.gz", "regions.nii.gz", "regions.tsv",
              "values_used.yaml", "generation.json", "local_field.nii.gz"):
        assert os.path.exists(os.path.join(ans, f)), f
    key = json.load(open(os.path.join(ans, "answer_key.json")))
    rows = {r["region"]: r for r in key["regions"]}
    assert rows["GP_L"]["action"] == "offset" and rows["GP_R"]["action"] == "keep"
    # the edited left side is about 0.06 above the right (same base value), measured on the task grid
    c = {x["contrast"]: x for x in key["contrasts_left_minus_right"]}
    assert c["GP_L-GP_R"]["edited"] and 0.03 < c["GP_L-GP_R"]["true_ppm"] < 0.08
    chi = np.asarray(nib.load(os.path.join(ans, "chi.nii.gz")).dataobj)
    reg = np.asarray(nib.load(os.path.join(ans, "regions.nii.gz")).dataobj)
    m = np.asarray(nib.load(os.path.join(ans, "mask.nii.gz")).dataobj) > 0
    assert chi.shape == SHAPE and reg.shape == SHAPE
    assert rows["GP_L"]["true_mean_ppm"] == pytest.approx(float(chi[(reg == 1) & m].mean()), abs=1e-4)
    mag = nib.load(os.path.join(anat, "sub-01_echo-1_part-mag_MEGRE.nii.gz"))
    assert mag.shape == SHAPE and np.allclose(mag.header.get_zooms()[:3], VOX)


def test_make_challenge_reproducible_from_seed(made):
    _, (a, b) = made
    ga, gb = a["generation"], b["generation"]
    assert ga["task_files_md5"] == gb["task_files_md5"]
    assert a["answer_key"] == b["answer_key"]


def test_grade(made, tmp_path):
    _, (a, _) = made
    key = a["answer_key"]
    truth = {r["region"]: r["true_mean_ppm"] for r in key["regions"]}
    perfect = {k: v + 0.3 for k, v in truth.items()}                   # any constant reference offset
    res = challenge.grade(a["answer_dir"], perfect)
    assert res["regions"]["mae_ppm"] == pytest.approx(0.0, abs=1e-9)
    assert res["edited_contrasts_passed"] == "1/1"
    symmetric = dict(perfect, GP_L=perfect["GP_R"])                    # guessed L = R
    res = challenge.grade(a["answer_dir"], symmetric)
    assert res["edited_contrasts_passed"] == "0/1"
    sub = tmp_path / "sub.csv"
    with open(sub, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["region", "chi_ppm"])
        w.writerows(perfect.items())
    assert challenge.read_submission(str(sub)) == pytest.approx(perfect)
    assert challenge.main(["grade", a["answer_dir"], str(sub)]) == 0
    # leaving out a region does not help: its contrasts fail and coverage drops
    partial = {k: v for k, v in perfect.items() if not k.startswith("GP")}
    res = challenge.grade(a["answer_dir"], partial)
    assert res["edited_contrasts_passed"] == "0/1" and res["coverage"] < 1
    res = challenge.grade(a["answer_dir"], dict(perfect, GP_L=float("nan")))
    assert res["edited_contrasts_passed"] == "0/1"
    # Excel's BOM, duplicates and non-numbers
    bom = tmp_path / "bom.csv"
    bom.write_text("\ufeffregion,chi_ppm\nGP_L,0.1\n", encoding="utf-8")
    assert challenge.read_submission(str(bom)) == {"GP_L": 0.1}
    bad = tmp_path / "bad.csv"
    bad.write_text("region,chi_ppm\nGP_L,0.1\nGP_L,0.2\n")
    with pytest.raises(ValueError):
        challenge.read_submission(str(bad))
    bad.write_text("region,chi_ppm\nGP_L,high\n")
    with pytest.raises(ValueError):
        challenge.read_submission(str(bad))


def test_load_shi_subject_reads_osf_layout(tmp_path):
    """A tiny file in the OSF layout: raw (echo, z, y, x) complex v7.3, processed NIfTI on the
    transposed, axis-1-flipped grid."""
    nx, ny, nz, ne = 12, 10, 8, 6
    rng = np.random.default_rng(0)
    z = (100 + rng.normal(0, 1, (ne, nz, ny, nx))) * np.exp(1j * rng.uniform(-1, 1, (ne, nz, ny, nx)))
    raw = tmp_path / "subject1"
    raw.mkdir()
    with h5py.File(raw / "1.mat", "w") as f:
        d = np.zeros((ne, nz, ny, nx), dtype=[("real", "<f4"), ("imag", "<f4")])
        d["real"], d["imag"] = z.real, z.imag
        f["data"] = d
        f["TE"] = np.array([[0.0077, 0.0134, 0.0188, 0.0253, 0.0317, 0.0382]])
        f["B0"] = np.array([[3.0]])
    proc = tmp_path / "Subject1"
    proc.mkdir()
    shape = (nx, ny, nz)
    atlas = np.zeros(shape, np.int16)
    atlas[2:4, 4:6, 3:5] = 9     # GP_L at low x
    atlas[8:10, 4:6, 3:5] = 10
    for name, a in (("cosmos1", rng.normal(0, 0.01, shape)), ("mask1", np.ones(shape)), ("atlas_modified_1", atlas)):
        nib.save(nib.Nifti1Image(np.asarray(a, np.float32), np.eye(4)), str(proc / f"{name}.nii.gz"))
    s = challenge.load_shi_subject(str(raw / "1.mat"), str(proc))
    assert s["magnitude"].shape == shape + (ne,)
    expect = np.flip(np.transpose(np.abs(z[0]), (2, 1, 0)), 1)
    assert np.allclose(s["magnitude"][..., 0], expect, atol=1e-3)
    assert s["TEs"][0] == pytest.approx(0.0077) and s["B0"] == 3.0
    assert set(np.unique(s["regions"])) == {0, 9, 10}
    assert s["affine"][0, 0] == 1.0          # left structures already at low x: RAS without a flip
    assert s["noise_sigma"] > 0


def test_cli_values_writes_default(tmp_path):
    out = tmp_path / "v.yaml"
    assert challenge.main(["values", "-o", str(out)]) == 0
    assert "GP_L" in out.read_text()


def test_random_sign_draws_both_ways():
    rng = np.random.default_rng(0)
    xs = [challenge._draw({"uniform": [0.03, 0.08], "sign": "random"}, rng) for _ in range(200)]
    assert all(0.03 <= abs(x) <= 0.08 for x in xs)
    assert min(xs) < 0 < max(xs)
