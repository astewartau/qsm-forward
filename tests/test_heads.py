"""Tests for qsm_forward.heads (warped heads; small synthetic head, fast)."""
import json

import numpy as np
import pytest

from qsm_forward import challenge, heads
from qsm_forward.checks import InputError

SHAPE = (40, 44, 36)
VOX = (1.5, 1.5, 1.5)
TES = [0.004, 0.010, 0.016, 0.022, 0.028]
B0 = 3.0
ID = heads.CLASS_ID


def _source(with_chi=True, with_phase=True, seed=0):
    """An ellipsoid brain with SynthSeg-style labels (cortex shell, white matter, a ventricle, both
    pallida, a caudate), R2* per class with texture, χ = class value + b x (R2* - median) + noise,
    and a phase with a steep field gradient at one end (an 'air cavity')."""
    rng = np.random.default_rng(seed)
    g = np.meshgrid(*[(np.arange(n) - (n - 1) / 2) * v for n, v in zip(SHAPE, VOX)], indexing="ij")
    r = np.sqrt((g[0] / 26) ** 2 + (g[1] / 29) ** 2 + (g[2] / 23) ** 2)
    brain = r < 0.75
    head = r < 1.0
    lab = np.zeros(SHAPE, np.int32)
    lab[brain] = 3                                   # cortex
    lab[r < 0.6] = 2                                 # white matter
    lab[(np.abs(g[0]) < 3) & (np.abs(g[1]) < 6) & (np.abs(g[2] - 3) < 3)] = 4      # ventricle
    lab[(np.abs(g[0] + 8) < 3) & (np.abs(g[1]) < 4) & (np.abs(g[2]) < 3)] = 13     # pallidum, left
    lab[(np.abs(g[0] - 8) < 3) & (np.abs(g[1]) < 4) & (np.abs(g[2]) < 3)] = 52     # pallidum, right
    lab[(np.abs(g[0] + 8) < 3) & (np.abs(g[1] - 9) < 3) & (np.abs(g[2]) < 3)] = 11  # caudate, left
    r2 = np.full(SHAPE, 15.0)
    r2[lab == 2] = 20.0
    r2[lab == 4] = 3.0
    r2[np.isin(lab, (13, 52))] = 35.0
    r2[lab == 11] = 22.0
    r2 = (r2 + rng.normal(0, 2.0, SHAPE)) * head
    s0 = np.where(head, 800.0, 0.0)
    s0[lab == 2] = 900.0
    s0[lab == 4] = 400.0
    mag = np.stack([s0 * np.exp(-r2 * t) for t in TES], -1).astype(np.float32)
    chi = np.zeros(SHAPE, np.float32)
    val = {2: -0.02, 3: 0.0, 4: 0.01, 13: 0.15, 52: 0.15, 11: 0.06}
    for k, v in val.items():
        m = lab == k
        chi[m] = v + 0.003 * (r2[m] - np.median(r2[m]))
    chi = np.where(brain, chi + rng.normal(0, 0.002, SHAPE), 0).astype(np.float32)
    # field: smooth, plus a steep rise towards +x (an air cavity next to the brain)
    field = 0.02 * g[1] / 30 + 3.0 * np.exp(-((g[0] - 30) / 6) ** 2)          # ppm
    phase = np.stack([2 * np.pi * heads.GAMMA_BAR_HZ_PER_T_PPM * B0 * field * t for t in TES], -1)
    phase = np.angle(np.exp(1j * phase)).astype(np.float32)
    regions = np.where(np.isin(lab, list(heads.SYNTHSEG_REGIONS)), lab, 0)
    return heads.SourceHead(magnitude=mag, TEs=TES, mask=brain, voxel_size=list(VOX), B0=B0, labels=lab,
                            label_mapping="synthseg", phase=phase if with_phase else None,
                            chi=chi if with_chi else None, regions=regions,
                            region_names=dict(heads.SYNTHSEG_REGIONS), noise_sigma=2.0)


@pytest.fixture(scope="module")
def src():
    return _source()


# ---------------------------------------------------------------------------------------------
# label mappings


def test_label_mappings(tmp_path):
    lab = np.array([[[0, 2, 3, 11, 999]]])
    cls = heads.tissue_classes(lab, "synthseg", lab > 0)
    assert cls.ravel().tolist() == [0, ID["wm"], ID["cortex"], ID["caudate"], ID["unsegmented"]]
    # a mapping file: own label ids, a label left out of the classes
    f = tmp_path / "map.yaml"
    f.write_text("1: wm\n2: cortex\n7: putamen\n9: null\n")
    lab2 = np.array([[[1, 2, 7, 9, 0]]])
    cls2 = heads.tissue_classes(lab2, str(f), lab2 > 0)
    assert cls2.ravel().tolist() == [ID["wm"], ID["cortex"], ID["putamen"], ID["unsegmented"], 0]
    assert heads.load_label_mapping({"5": "csf"}) == {5: "csf"}
    with pytest.raises(InputError, match="not a class"):
        heads.load_label_mapping({1: "white"})
    with pytest.raises(InputError, match="neither a built-in"):
        heads.load_label_mapping("no-such-mapping")
    # an overlay (a χ atlas) wins over the base map's nuclei; base nuclei voxels it lacks take the
    # nearest other class
    base = np.array([[[2, 12, 12, 12, 3]]])                     # wm, putamen x3, cortex
    atlas = np.array([[[0, 0, 1, 0, 0]]])                       # Shi atlas: putamen left at the middle
    cls3 = heads.tissue_classes(base, "synthseg", base > 0, overlay=atlas, overlay_mapping="shi-atlas")
    assert cls3.ravel().tolist() == [ID["wm"], ID["wm"], ID["putamen"], ID["cortex"], ID["cortex"]]
    # Shi region names map to classes by name
    rm = heads.region_class_mapping(challenge.SHI_ATLAS)
    assert rm[9] == "pallidum" and rm[33] == "dentate" and rm[31] == "thalamus"


def test_gre_classes_without_labels(src):
    from qsm_forward.phantoms import fit_r2star
    s0, r2 = fit_r2star(src.magnitude, src.TEs)
    cls = heads.gre_classes(s0, r2, src.mask, VOX, B0)
    lab = src.labels
    inner = np.asarray(src.mask)
    assert (cls[(lab == 2) & inner] == ID["wm"]).mean() > 0.8
    assert (cls[(lab == 3) & inner] == ID["cortex"]).mean() > 0.6
    assert (cls[lab == 4] == ID["csf"]).mean() > 0.8
    assert (cls[~inner] == 0).all()


# ---------------------------------------------------------------------------------------------
# field gradient and trust


def test_field_gradient_from_phase_and_trust():
    shape = (24, 24, 24)
    g = np.meshgrid(*[np.arange(n) * 1.0 for n in shape], indexing="ij")
    field = 0.05 * g[0]                                               # 0.05 ppm/mm along axis 0
    phase = np.stack([2 * np.pi * heads.GAMMA_BAR_HZ_PER_T_PPM * 3.0 * field * t for t in TES], -1)
    phase = np.angle(np.exp(1j * phase))                                # wrapped
    grad = heads.field_gradient((1, 1, 1), TES, 3.0, phase=phase)
    inner = (slice(3, -3),) * 3
    assert np.allclose(grad[0][inner], 0.05, rtol=0.02) and np.abs(grad[1][inner]).max() < 1e-4
    assert np.allclose(heads.field_gradient((1, 1, 1), field_ppm=field)[0][inner], 0.05, rtol=1e-3)
    flat = heads.r2star_trust(np.zeros((3,) + shape, np.float32), (1, 1, 1), TES, 3.0)
    assert (flat == 1).all()
    steep = heads.r2star_trust(np.full((3,) + shape, 0.3, np.float32), (1, 1, 1), TES, 3.0)
    assert (steep == 0).all()
    mid = heads.r2star_trust(grad, (1, 1, 1), TES, 3.0)[inner]
    assert 0 < mid.mean() < 1                                          # 0.05 ppm/mm at 28 ms: partly trusted


def test_source_trust_marks_the_cavity(src):
    r2, trust, classes, info = heads.source_maps(src)
    assert info["trust"]["from"] == "phase"
    g = np.meshgrid(*[(np.arange(n) - (n - 1) / 2) * v for n, v in zip(SHAPE, VOX)], indexing="ij")
    near = src.mask & (g[0] > 18)
    far = src.mask & (g[0] < -5)
    assert trust[near].mean() < 0.5 < trust[far].mean()


# ---------------------------------------------------------------------------------------------
# the texture model


def test_fit_recovers_known_coefficients():
    rng = np.random.default_rng(1)
    shape = (30, 30, 30)
    classes = np.zeros(shape, np.int16)
    classes[:10] = ID["wm"]
    classes[10:20] = ID["cortex"]
    classes[20:] = ID["putamen"]
    truth = {"wm": (-0.02, 0.0025, -0.04), "cortex": (0.0, 0.0015, 0.02), "putamen": (0.05, 0.004, -0.01)}
    r2 = rng.normal(20, 4, shape).astype(np.float32)
    r1 = rng.normal(1.0, 0.1, shape).astype(np.float32)
    chi = np.zeros(shape, np.float32)
    for n, (a, b, c) in truth.items():
        m = classes == ID[n]
        chi[m] = a + b * (r2[m] - np.median(r2[m])) + c * (r1[m] - np.median(r1[m]))
    chi += rng.normal(0, 0.003, shape).astype(np.float32)
    out = rng.random(shape) < 0.01                                     # 1 % gross outliers (spikes)
    chi[out] += 0.5
    mask = np.ones(shape, bool)
    fit = heads.fit_texture_model(chi, r2, classes, mask, r1=r1, erode_mm=0)
    for n, (a, b, c) in truth.items():
        assert fit[n]["b_ppm_per_r2star"] == pytest.approx(b, rel=0.05)
        assert fit[n]["c_ppm_per_r1"] == pytest.approx(c, abs=0.004)
        assert fit[n]["intercept_ppm"] == pytest.approx(a, abs=0.002)
    # without R1, and trust leaves out untrusted voxels
    trust = np.ones(shape, np.float32)
    trust[:, :, :5] = 0
    fit2 = heads.fit_texture_model(chi, r2, classes, mask, trust=trust, erode_mm=0)
    assert "c_ppm_per_r1" not in fit2["wm"] and fit2["wm"]["n"] == 10 * 30 * 25
    # pooled over two "sources"
    f = {"B0": 3.0, "classes": fit2, "offsets_from_wm_ppm": {"cortex": 0.02}, "nuclei_r2star_chi_slope_per_ppm": 110}
    g = dict(f, offsets_from_wm_ppm={"cortex": 0.03}, nuclei_r2star_chi_slope_per_ppm=130)
    model = heads.pool_texture_fits([f, g], "test")
    assert model["offsets_from_wm_ppm"]["cortex"] == {"median": 0.025, "min": 0.02, "max": 0.03}
    assert model["nuclei_r2star_chi_slope_per_ppm"] == 120
    assert model["classes"]["putamen"]["b_ppm_per_r2star"] == pytest.approx(0.004, rel=0.05)


def test_shipped_texture_model():
    m = heads.load_texture_model()
    assert m["B0"] == 3.0 and m["n_sources"] == 8
    for n in ("wm", "cortex", "caudate", "putamen", "pallidum"):
        assert 0 < m["classes"][n]["b_ppm_per_r2star"] < 0.02
        assert m["classes"][n]["n_sources"] == 8
    assert m["offsets_from_wm_ppm"]["pallidum"]["median"] > m["offsets_from_wm_ppm"]["caudate"]["median"] > 0
    assert 50 < m["nuclei_r2star_chi_slope_per_ppm"] < 250


# ---------------------------------------------------------------------------------------------
# generation


def test_generate_head_is_seeded(src):
    a = heads.generate_head(src, 11)
    b = heads.generate_head(src, 11)
    c = heads.generate_head(src, 12)
    assert np.array_equal(a["subject"]["chi"], b["subject"]["chi"])
    assert np.array_equal(a["subject"]["magnitude"], b["subject"]["magnitude"])
    assert json.dumps(a["info"]) == json.dumps(b["info"])
    assert not np.array_equal(a["subject"]["chi"], c["subject"]["chi"])
    assert a["info"]["warp_params"] != c["info"]["warp_params"]
    info = a["info"]
    assert info["warp_params"]["jacobian_min"] > 0.5 and len(info["warp_params"]["rotation_deg"]) == 3
    assert set(info["class_offsets_from_wm_ppm"]) >= {"wm", "cortex", "pallidum"}
    assert info["texture"] == "marques" and "b_ppm_per_r2star" in info["texture_params"]
    # the head moved, but stays a brain of about the same size inside the grid
    s = a["subject"]
    assert not np.array_equal(s["mask"], src.mask)
    assert 0.7 < s["mask"].sum() / src.mask.sum() < 1.35
    assert s["regions"][~s["mask"]].max() == 0 and set(np.unique(s["regions"])) <= {0, 11, 13, 52}
    assert s["chi"].shape == SHAPE and s["magnitude"].shape == SHAPE + (len(TES),)


def test_redrawn_values_follow_the_draw(src):
    h = heads.generate_head(src, 5, warp=False, ranges={"texture_amp": [0.0, 0.0]})
    s, cls = h["subject"], h["classes"]
    assert np.array_equal(s["mask"], src.mask)
    offs = h["info"]["class_offsets_from_wm_ppm"]
    from scipy import ndimage as ndi
    inner = lambda n: ndi.binary_erosion(cls == ID[n])
    wm = float(np.median(s["chi"][inner("wm")]))
    for n in ("cortex", "pallidum", "caudate"):
        assert float(np.median(s["chi"][inner(n)])) - wm == pytest.approx(offs[n], abs=0.003)
    # the source χ sets the centres: the pallidum's draw is a multiple of its source offset
    assert h["info"]["centres_from"].startswith("source")
    assert h["info"]["class_centres_ppm"]["pallidum"] == pytest.approx(0.17, abs=0.01)


def test_texture_options(src):
    m = heads.generate_head(src, 3, warp=False, texture="marques")
    c = heads.generate_head(src, 3, warp=False, texture="chi")
    assert m["info"]["class_offsets_from_wm_ppm"] == c["info"]["class_offsets_from_wm_ppm"]
    # marques: inside white matter χ rises with the head's R2*, where R2* is trusted
    cls, r2 = m["classes"], m["r2star"]
    wm = (cls == ID["wm"]) & (m["trust"] > 0.9)
    assert np.corrcoef(m["subject"]["chi"][wm], r2[wm])[0, 1] > 0.5
    # chi: the texture is the source χ's own residual
    wm2 = cls == ID["wm"]
    assert np.corrcoef(c["subject"]["chi"][wm2], src.chi[wm2])[0, 1] > 0.8
    assert "vessel_amp" in c["info"]["texture_params"]
    # without a χ map: marques works (centres from the texture model), chi does not
    nochi = _source(with_chi=False)
    h = heads.generate_head(nochi, 3, warp=False)
    assert h["info"]["centres_from"] == "texture model"
    with pytest.raises(InputError, match="needs a source head with a χ map"):
        heads.generate_head(nochi, 3, texture="chi")
    # without phase: no trust weighting, said so in the info
    nophase = _source(with_phase=False)
    assert heads.generate_head(nophase, 3, warp=False)["info"]["trust"]["from"] is None


def test_nuclei_r2star_follows_the_redraw(src):
    h = heads.generate_head(src, 8, warp=False, ranges={"texture_amp": [0.0, 0.0]})
    cp = h["info"]["r2star_coupling"]
    gp = (h["classes"] == ID["pallidum"])
    d = cp["delta_r2star_per_s"]["pallidum"]
    ratio = h["subject"]["magnitude"][..., -1][gp].mean() / src.magnitude[..., -1][gp].mean()
    ratio0 = h["subject"]["magnitude"][..., 0][gp].mean() / src.magnitude[..., 0][gp].mean()
    assert ratio / ratio0 == pytest.approx(np.exp(-d * (TES[-1] - TES[0])), rel=0.03)


def test_ranges_are_checked(src):
    with pytest.raises(InputError, match="unknown head range"):
        heads.generate_head(src, 1, ranges={"rotation": [0, 1]})
    with pytest.raises(InputError, match="texture"):
        heads.generate_head(src, 1, texture="wavelet")


def test_save_head(src, tmp_path):
    import nibabel as nib
    h = heads.generate_head(src, 4)
    heads.save_head(h, str(tmp_path / "h"))
    for f in ("chi", "mask", "classes", "regions", "r2star", "trust"):
        assert nib.load(str(tmp_path / "h" / f"{f}.nii.gz")).shape == SHAPE
    assert json.load(open(tmp_path / "h" / "head.json"))["seed"] == 4


def test_case_on_a_warped_head(src, tmp_path):
    """make_case with a source head: the head is warped by default, the intact twin has the same
    head, and the answers record the head."""
    from qsm_forward import cases
    aug = {"region_offsets": {"count": 2, "size_ppm": [0.05, 0.08]}}
    kw = dict(source_head=src, noise_sigma=0.0, upsample=1.0, log=lambda *a: None)
    a = cases.make_case(str(tmp_path / "a"), 9, aug, **kw)
    b = cases.make_case(str(tmp_path / "b"), 9, "intact", **kw)
    ha = json.load(open(tmp_path / "a" / "answers" / "head.json"))
    hb = json.load(open(tmp_path / "b" / "answers" / "head.json"))
    assert ha == hb and ha["warp"] and "warp_params" in ha
    assert json.load(open(tmp_path / "a" / "answers" / "grading_spec.json"))["head"]["warped"]
    assert a["plan"]["values"]["regions"] and b["plan"]["values"] is None
    # region edits are applied after the redraw: the edited region's mean moved by the edit
    import yaml
    used = yaml.safe_load(open(tmp_path / "a" / "answers" / "values_used.yaml"))
    rows_a = {r["region"]: r for r in a["answer_key"]["regions"]}
    rows_b = {r["region"]: r for r in b["answer_key"]["regions"]}
    for name, e in used["regions"].items():
        assert rows_a[name]["true_mean_ppm"] - rows_b[name]["true_mean_ppm"] == pytest.approx(e["value"], abs=0.01)
    c = cases.make_case(str(tmp_path / "c"), 9, "intact", warp=False, **kw)
    assert c["head"] is None and not (tmp_path / "c" / "answers" / "head.json").exists()


def test_cli_flags(tmp_path):
    a = challenge._parser().parse_args(["case", "--shi-raw", "r", "--shi-processed", "p", "--out", "o"])
    assert a.warp is True and a.texture == "marques" and a.labels is None
    a = challenge._parser().parse_args(["case", "--shi-raw", "r", "--shi-processed", "p", "--out", "o",
                                        "--no-warp", "--texture", "chi", "--label-mapping", "synthseg"])
    assert a.warp is False and a.texture == "chi"
    h = challenge._parser().parse_args(["head", "--shi-raw", "r", "--shi-processed", "p", "--out", "o", "--seed", "3"])
    assert h.seed == 3 and h.warp
    # a missing Shi file or label map stops before anything is loaded
    assert challenge.main(["head", "--shi-raw", str(tmp_path / "x.mat"), "--shi-processed", str(tmp_path),
                           "--out", str(tmp_path / "h")]) == 2


def test_no_warp_on_a_head_without_chi(tmp_path):
    """--no-warp on a head without χ keeps the anatomy and redraws the values; the answers say so."""
    from qsm_forward import cases
    src = _source(with_chi=False)
    kw = dict(source_head=src, noise_sigma=0.0, upsample=1.0, log=lambda *a: None)
    c = cases.make_case(str(tmp_path / "c"), 9, "intact", warp=False, **kw)
    spec = json.load(open(tmp_path / "c" / "answers" / "grading_spec.json"))
    assert spec["head"]["warped"] is False and spec["head"]["values_redrawn"] is True
    assert c["head"]["warp"] is False and "warp_params" not in c["head"]
    # head_options warp=False is recorded the same way
    cases.make_case(str(tmp_path / "d"), 9, "intact", head_options={"warp": False}, **kw)
    assert json.load(open(tmp_path / "d" / "answers" / "grading_spec.json"))["head"]["warped"] is False


def test_noise_replicates_and_noiseless_twin(tmp_path):
    """noise_seed gives the same truth with new noise; noise_sigma=0 the noiseless twin."""
    import nibabel as nib
    from qsm_forward import cases
    src = _source()
    aug = {"region_offsets": {"count": 1, "size_ppm": [0.06, 0.06]}}
    kw = dict(source_head=src, upsample=1.0, log=lambda *a: None, cache_subject=True)
    a = cases.make_case(str(tmp_path / "a"), 9, aug, **kw)
    b = cases.make_case(str(tmp_path / "b"), 9, aug, noise_seed=1, **kw)
    c = cases.make_case(str(tmp_path / "c"), 9, aug, noise_seed=1, **kw)
    z = cases.make_case(str(tmp_path / "z"), 9, aug, noise_sigma=0.0, **kw)
    ld = lambda d, f: np.asarray(nib.load(str(tmp_path / d / f)).dataobj)
    for d in "bcz":
        assert np.array_equal(ld("a", "answers/chi.nii.gz"), ld(d, "answers/chi.nii.gz"))
    echo = "task/sub-01/anat/sub-01_echo-1_part-mag_MEGRE.nii.gz"
    assert not np.array_equal(ld("a", echo), ld("b", echo)) and np.array_equal(ld("b", echo), ld("c", echo))
    assert json.load(open(tmp_path / "b" / "answers" / "grading_spec.json"))["noise_seed"] == 1
    assert json.load(open(tmp_path / "z" / "answers" / "generation.json"))["noise_sigma"] == 0.0
    assert a["plan"]["values"] == z["plan"]["values"]


def _write_bids(root, src, sub="01", integer_phase=True):
    import nibabel as nib
    anat = root / f"sub-{sub}" / "anat"
    anat.mkdir(parents=True)
    aff = np.diag(list(VOX) + [1.0])
    for e, t in enumerate(src.TEs, 1):
        stem = anat / f"sub-{sub}_echo-{e}_part-"
        ph = src.phase[..., e - 1]
        if integer_phase:
            ph = np.round(ph / np.pi * 4096).clip(-4096, 4095).astype(np.int16)
        nib.save(nib.Nifti1Image(src.magnitude[..., e - 1], aff), f"{stem}mag_MEGRE.nii.gz")
        nib.save(nib.Nifti1Image(ph, aff), f"{stem}phase_MEGRE.nii.gz")
        for part in ("mag", "phase"):
            json.dump({"EchoTime": t, "MagneticFieldStrength": 3, "RepetitionTime": 0.03, "FlipAngle": 12},
                      open(f"{stem}{part}_MEGRE.json", "w"))
    lab = root / f"sub-{sub}-synthseg.nii.gz"
    nib.save(nib.Nifti1Image(src.labels.astype(np.int16), aff), str(lab))
    return str(lab)


def test_bids_head_and_case_cli(tmp_path):
    """A BIDS multi-echo GRE with a SynthSeg label map is a source head: the protocol comes from the
    sidecars, Siemens integer phase is scaled, and the mask is the label outline by default."""
    src = _source(with_chi=False)
    lab = _write_bids(tmp_path / "bids", src)
    h = heads.load_bids_head(str(tmp_path / "bids"), "01", lab)
    assert h.TEs == TES and h.TR == 0.03 and h.flip_angle == 12
    assert h.source["phase_scale"] == pytest.approx(np.pi / 4096)
    assert np.abs(np.angle(np.exp(1j * (h.phase - src.phase)))).max() < 2e-3
    assert np.array_equal(h.mask, heads.label_mask(src.labels)) and h.mask.sum() == (src.labels > 0).sum()
    assert heads.auto_phase_scale(src.phase) is None
    with pytest.raises(InputError):
        heads.find_bids_gre(str(tmp_path / "bids"), "02")
    out = tmp_path / "case"
    assert challenge.main(["case", "--bids", str(tmp_path / "bids"), "--bids-subject", "01", "--labels", lab,
                           "--out", str(out), "--seed", "5", "--no-warp", "--augmentations", "intact",
                           "--noise-sigma", "0"]) == 0
    spec = json.load(open(out / "answers" / "grading_spec.json"))
    assert spec["head"] == {"warped": False, "values_redrawn": True, "texture": "marques", "details": "head.json"}
    # a BIDS source without labels, or two sources at once, is refused
    assert challenge.main(["case", "--bids", str(tmp_path / "bids"), "--bids-subject", "01", "--out",
                           str(tmp_path / "x")]) == 2
    assert challenge.main(["case", "--bids", str(tmp_path / "bids"), "--bids-subject", "01", "--labels", lab,
                           "--shi-raw", "r", "--shi-processed", "p", "--out", str(tmp_path / "y")]) == 2
