"""Hidden-truth QSM cases: random, seeded augmentations of an in vivo χ truth, and map-based grading.

A *case* is a challenge (:func:`qsm_forward.challenge.make_challenge`) whose edits are drawn at
random from the seed instead of written by hand:

- ``region_offsets``: ``count`` atlas regions, chosen at random (each side of a bilateral
  structure separately), each shifted by a random amount of random sign;
- ``focal_sources``: ``count`` small ellipsoids of random sign placed in deep tissue, away from
  the brain edge and from the atlas regions, as an iron deposit (positive) or a calcification
  (negative) would be. The magnitude gets the same R2* increase for either sign and no proton
  density change, so it shows where a source is but not its sign.

Edited regions also get the R2* change their χ change implies (iron raises both; slope fitted on
the source subject, see :func:`qsm_forward.challenge.fit_r2star_chi_slope`).

By default (``warp=True``) a case is not built on the source head itself but on a new head made
from it for this seed (:mod:`qsm_forward.heads`): warped, with redrawn tissue values and a texture
from the head's own R2* (``texture="marques"``) or from the source χ (``texture="chi"``). The edits
are applied to that head, after the redraw. The intact twin (same seed) has the same head. The
warp, the drawn values and the texture coefficients are written to ``answers/head.json``.

None of these can be read off literature values or left-right symmetry, so a solver has to
reconstruct the data to get them right. :func:`grade_case` grades a χ map (the solver's output on
the task grid), or region means, against the answer key without depending on the χ reference:
left-right differences, focal-region contrasts against the tissue around them, and the slope of
the region means against the truth after removing the mean.

Python::

    from qsm_forward.cases import make_case, grade_case
    from qsm_forward.cases import download_shi
    paths = download_shi(1, "shi")       # shi/raw/subject1/1.mat and shi/processed/Subject1
    case = make_case("cases/c001", **paths)
    # hand case["task_dir"] to the solver; it writes a χ map, e.g. chi.nii.gz
    result = grade_case(case["answer_dir"], chi_map="chi.nii.gz")

Command line: ``qsm-forward-challenge case`` and ``qsm-forward-challenge grade --chi-map``.
"""

from __future__ import annotations

import copy
import json
import os
from typing import Optional, Union

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

from . import challenge, heads, phantoms
from .checks import InputError

# Each entry is drawn per case from the seed. Sizes are absolute (sign drawn separately).
PRESETS = {
    # the default: 6 region shifts, 4 focal sources
    "standard": {
        "region_offsets": {"count": 6, "size_ppm": [0.04, 0.10]},
        "focal_sources": {"count": 4, "radius_mm": [2.5, 4.0], "size_ppm": [0.15, 0.40]},
    },
    # region shifts only
    "regions": {
        "region_offsets": {"count": 8, "size_ppm": [0.04, 0.10]},
        "focal_sources": None,
    },
    # no edits: the intact twin of a case with the same seed (same noise draw)
    "intact": {"region_offsets": None, "focal_sources": None},
}

# Structures edited by default: the Shi atlas nuclei with at least about 250 voxels per side at
# 1 mm. Smaller ones (ventral pallidum, subthalamic nucleus, habenula, anterior thalamic nucleus;
# 30-170 voxels) are measured with errors close to the edit sizes, so they are graded but not edited.
DEFAULT_EDIT_STRUCTURES = ("PU", "CN", "NAC", "GP", "SN", "RN", "MN", "IML", "LN", "Pul", "DN")

# Tolerances for grade_case. Every threshold is reference-free. Set from QSMxT 12.0.0 runs (iLSQR,
# RTS, TV, MEDI, NeXtQSM; defaults otherwise) on 5 cases from Shi subjects 1, 3 and 6, all of which
# passed: edited left-right errors up to 0.044 ppm (at most 0.015 ppm + 33 % of the difference for
# the nuclei edited by default), focal ratios 0.70-1.08, slopes 0.74-0.96. The slope band agrees
# with QSM-CI's deep grey matter linearity on its own simulated head (|1 - slope| within 0.4 for
# 47/50 dipole inversions and 95 % of 4,129 full pipelines within 0.6).
DEFAULT_TOLERANCES = {
    # left-right difference of an edited region: |error| <= abs + rel * |true|
    "contrast_abs_ppm": challenge.CONTRAST_TOLERANCE_PPM,     # 0.015
    "contrast_rel": challenge.CONTRAST_TOLERANCE_REL,         # 0.40
    # focal source: measured contrast against the tissue 1-3 mm around it, as a fraction of the
    # true contrast measured the same way, and the sign must match
    "focal_ratio": [0.6, 1.4],
    "focal_shell_mm": [1.0, 3.0],
    # slope of the demeaned region means against the truth (Theil-Sen)
    "slope": [0.6, 1.25],
}


def _resolve_preset(augmentations):
    if augmentations is None:
        return copy.deepcopy(PRESETS["intact"])
    if isinstance(augmentations, str):
        if augmentations not in PRESETS:
            raise InputError(f"unknown augmentation preset {augmentations!r}; use one of {', '.join(sorted(PRESETS))} "
                             f"or a YAML/JSON file with region_offsets and focal_sources")
        return copy.deepcopy(PRESETS[augmentations])
    out = copy.deepcopy(PRESETS["intact"])
    out.update(copy.deepcopy(augmentations))
    return out


def draw_augmentations(region_names: dict, augmentations, seed: int) -> dict:
    """Draw the concrete edits of one case from ``seed``: a values dict for
    :func:`qsm_forward.challenge.make_challenge`, the focal source specs and the global scale.
    Uses its own random stream (not the challenge's), so the same seed gives the same draws."""
    aug = _resolve_preset(augmentations)
    unknown = set(aug) - {"region_offsets", "focal_sources"}
    if unknown:
        raise InputError(f"unknown augmentations {sorted(unknown)}; use region_offsets and focal_sources")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x51CA5E]))
    plan = {"augmentations": aug, "values": None, "sources": []}

    ro = aug.get("region_offsets")
    if ro and ro.get("count", 0) > 0:
        names = sorted(n for n, _ in region_names.values())
        both = lambda b: f"{b}_L" in names and f"{b}_R" in names
        pool = ro.get("structures") or [b for b in DEFAULT_EDIT_STRUCTURES if both(b)] or None
        if pool is None:        # another label map: any bilateral structure, or any region
            pool = sorted({n[:-2] for n in names if n.endswith(("_L", "_R")) and both(n[:-2])}) or names
        pick = rng.choice(sorted(pool), size=min(int(ro["count"]), len(pool)), replace=False)
        lo, hi = ro["size_ppm"]
        regions = {}
        for base in sorted(pick):
            # one side only, so the left-right difference is the edit (both sides moved the same way
            # would leave a difference a symmetric guess can pass)
            name = f"{base}_{'L' if rng.random() < 0.5 else 'R'}" if both(base) else base
            v = float(rng.uniform(lo, hi)) * (1 if rng.random() < 0.5 else -1)
            regions[str(name)] = {"action": "offset", "value": round(v, 5)}
        plan["values"] = {"regions": regions, "path": None}

    fs = aug.get("focal_sources")
    if fs and fs.get("count", 0) > 0:
        lo, hi = fs["size_ppm"]
        for _ in range(int(fs["count"])):
            d = float(rng.uniform(lo, hi)) * (1 if rng.random() < 0.5 else -1)
            r = float(rng.uniform(*fs["radius_mm"]))
            # an additive ellipsoid (the ms_lesion kind without rim or central vein); the same M0
            # range for both signs so the magnitude does not give the sign away
            plan["sources"].append(phantoms.SourceSpec(
                "ms_lesion", count=1, radius_mm=r, core_chi_ppm=d, m0_scale=(0.95, 1.05),
                rim_probability=0.0, central_vein_probability=0.0, elongation=(1.0, 1.4),
                gap_mm=float(fs.get("gap_mm", 8.0))))

    return plan


_SUBJECT_CACHE = {}

SHI_OSF_RAW = "y6rc3"
SHI_OSF_PROCESSED = "yfms7"
SHI_PROCESSED_FILES = ("cosmos1.nii.gz", "mask1.nii.gz", "atlas_modified_1.nii.gz")


def _osf_find(node: str, path: str) -> dict:
    import urllib.request

    def listing(u):
        while u:
            d = json.load(urllib.request.urlopen(u, timeout=60))
            yield from d["data"]
            u = d["links"].get("next")

    u = f"https://api.osf.io/v2/nodes/{node}/files/osfstorage/"
    parts = path.strip("/").split("/")
    for i, part in enumerate(parts):
        hit = next((x for x in listing(u) if x["attributes"]["name"] == part), None)
        if hit is None:
            raise FileNotFoundError(f"osf.io/{node}: {path} not found")
        if i == len(parts) - 1:
            return hit
        u = hit["relationships"]["files"]["links"]["related"]["href"]


def download_shi(subject: int, dest: str, log=print) -> dict:
    """Download what one Shi et al. 2022 subject needs (about 330 MB) from OSF into ``dest``:
    ``raw/subjectN/1.mat`` (OSF y6rc3) and ``processed/SubjectN/{cosmos1, mask1,
    atlas_modified_1}.nii.gz`` (OSF yfms7). Files already present are kept. Returns the
    ``shi_raw`` and ``shi_processed`` paths for :func:`make_case`."""
    import urllib.request

    subject = int(subject)
    split = "train_data" if subject <= 5 else "test_data"
    raw = os.path.join(dest, "raw", f"subject{subject}", "1.mat")
    proc = os.path.join(dest, "processed", f"Subject{subject}")
    jobs = [(SHI_OSF_RAW, f"subject{subject}/1.mat", raw)]
    jobs += [(SHI_OSF_PROCESSED, f"{split}/Subject{subject}/{f}", os.path.join(proc, f)) for f in SHI_PROCESSED_FILES]
    for node, path, out in jobs:
        if os.path.exists(out):
            continue
        hit = _osf_find(node, path)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        log(f"downloading osf.io/{node}/{path} ({hit['attributes']['size'] / 1e6:.0f} MB)")
        tmp = out + ".part"
        urllib.request.urlretrieve(hit["links"]["download"], tmp)
        os.replace(tmp, out)
    return {"shi_raw": raw, "shi_processed": proc}


def new_seed() -> int:
    """A random 128-bit seed. Use it (or ``seed=None``) for cases handed to solvers: a short seed
    such as 7 can be found by matching the noise in the air of the task images, and with it the
    edits."""
    import secrets
    return secrets.randbits(128)


def make_case(out: str, seed: Optional[int] = None, augmentations: Union[str, dict, None] = "standard",
              shi_raw: Optional[str] = None, shi_processed: Optional[str] = None,
              subject: Optional[dict] = None, give_labels: bool = False, cache_subject: bool = False,
              overwrite: bool = False, warp: bool = True, texture: str = "marques", labels: Optional[str] = None,
              label_mapping: Union[str, dict] = "synthseg", source_head: Optional["heads.SourceHead"] = None,
              head_options: Optional[dict] = None, **challenge_kwargs) -> dict:
    """Make one hidden-truth case in ``out``: ``out/task`` (hand this to the solver) and
    ``out/answers`` (keep it). The source is a Shi et al. 2022 subject (``shi_raw`` +
    ``shi_processed``, see :func:`qsm_forward.challenge.load_shi_subject`) or a ``subject`` dict
    in the same form. ``augmentations`` is a :data:`PRESETS` name or a dict with the keys
    ``region_offsets`` and ``focal_sources``. ``give_labels`` adds the region label map to the task
    (default: magnitude, phase and sidecars only). Other keyword arguments go to
    :func:`qsm_forward.challenge.make_challenge` (e.g. ``acq_TEs``, ``acq_B0``, ``noise_sigma``).

    ``warp`` (default True): build the case on a new head made from the source for this seed
    (:func:`qsm_forward.heads.generate_head`, with ``texture`` ``"marques"`` or ``"chi"`` and
    ``head_options`` such as ``ranges``); False uses the source head as it is. ``labels``: a label
    map of the Shi subject (NIfTI on its grid, e.g. SynthSeg; ``label_mapping`` says what its labels
    are); without one, white and grey matter come from the GRE (:func:`qsm_forward.heads.gre_classes`).
    ``source_head`` (a :class:`qsm_forward.heads.SourceHead`) replaces the Shi files.

    The same source, augmentations and seed give the same case. A case made with
    ``augmentations="intact"`` and the same seed has the same noise draw: it is the unedited twin.
    ``seed=None`` draws a secret 128-bit seed (:func:`new_seed`); it is written to the answers only.
    ``out/task`` or ``out/answers`` that already hold files are an error unless ``overwrite`` (which
    removes what an earlier case wrote there). Returns the paths, the seed and the drawn plan.
    """
    _resolve_preset(augmentations)          # an unknown preset fails before the subject is loaded
    task_dir, answer_dir = os.path.join(out, "task"), os.path.join(out, "answers")
    challenge._check_outputs(task_dir, answer_dir, bool(overwrite), challenge_kwargs.get("log", print))
    if seed is None:
        seed = new_seed()
    if texture not in heads.TEXTURES:
        raise InputError(f"texture {texture!r}: use one of {', '.join(heads.TEXTURES)}")
    head = None
    if warp:
        src = source_head
        if src is None and subject is not None:
            lab = None
            if labels is not None:
                lab = np.asarray(nib.load(labels).dataobj).astype(np.int32) if isinstance(labels, str) else labels
            src = heads.SourceHead.from_subject(subject, lab, label_mapping)
        if src is None:
            if not (shi_raw and shi_processed):
                raise ValueError("give shi_raw and shi_processed, subject or source_head")
            key = ("head", os.path.abspath(shi_raw), os.path.abspath(shi_processed),
                   None if labels is None else os.path.abspath(labels), str(label_mapping))
            src = _SUBJECT_CACHE.get(key) or heads.load_shi_head(shi_raw, shi_processed, labels, label_mapping)
            if cache_subject:
                _SUBJECT_CACHE[key] = src
        head = heads.generate_head(src, heads.head_seed(seed), texture=texture, **(head_options or {}))
        subject = head["subject"]
        del src
    elif source_head is not None:
        subject = source_head.as_subject()
    elif subject is None:
        if not (shi_raw and shi_processed):
            raise ValueError("give shi_raw and shi_processed, or subject")
        key = (os.path.abspath(shi_raw), os.path.abspath(shi_processed))
        subject = _SUBJECT_CACHE.get(key) or challenge.load_shi_subject(shi_raw, shi_processed)
        if cache_subject:
            _SUBJECT_CACHE[key] = subject
    plan = draw_augmentations(subject["region_names"], augmentations, seed)
    res = challenge.make_challenge(
        subject["chi"], subject["magnitude"], subject["mask"], subject["regions"], subject["region_names"],
        subject["TEs"], subject["voxel_size"], task_dir=task_dir, answer_dir=answer_dir, values=plan["values"],
        seed=seed, B0=subject["B0"], B0_dir=subject["B0_dir"], TR=subject["TR"],
        flip_angle=subject["flip_angle"], affine=subject["affine"],
        noise_sigma=challenge_kwargs.pop("noise_sigma", subject.get("noise_sigma")),
        tissue_labels=subject.get("tissue_labels"), give_labels=give_labels, source=subject.get("source"),
        sources=plan["sources"] or None, **challenge_kwargs)
    spec = {"what": "hidden-truth QSM case; grade with qsm_forward.cases.grade_case or "
                    "'qsm-forward-challenge grade <answers> --chi-map <map>'",
            "seed": int(seed), "augmentations": plan["augmentations"],
            "r2star_coupling": res["generation"].get("r2star_coupling"), "tolerances": DEFAULT_TOLERANCES,
            "head": {"warped": True, "texture": texture, "details": "head.json"} if head else {"warped": False}}
    with open(os.path.join(answer_dir, "grading_spec.json"), "w") as fh:
        json.dump(spec, fh, indent=1)
    if head is not None:
        with open(os.path.join(answer_dir, "head.json"), "w") as fh:
            json.dump(head["info"], fh, indent=1)
    return {"task_dir": task_dir, "answer_dir": answer_dir, "seed": int(seed), "plan": plan,
            "answer_key": res["answer_key"], "head": None if head is None else head["info"]}


# ---------------------------------------------------------------------------------------------
# grading


def _theil_sen(x, y):
    from scipy.stats import theilslopes
    if len(x) < 3:
        return None
    return float(theilslopes(y, x)[0])


def region_means(chi: np.ndarray, regions: np.ndarray, names: dict, support: Optional[np.ndarray] = None) -> dict:
    """Mean of ``chi`` over each labelled region (inside ``support``; default: finite, non-zero
    voxels, since QSM maps are zero outside their mask). Regions with no voxels are left out."""
    if support is None:
        support = np.isfinite(chi) & (chi != 0)
    out = {}
    for lab, name in names.items():
        r = (regions == lab) & support
        if r.any():
            out[name] = float(chi[r].mean())
    return out


def focal_contrasts(chi: np.ndarray, regions: np.ndarray, focal_labels: dict, mask: np.ndarray, voxel_size,
                    shell_mm=(1.0, 3.0), support: Optional[np.ndarray] = None) -> dict:
    """For each focal region: mean χ inside minus mean χ in a shell ``shell_mm`` around it (inside
    ``mask``, outside every labelled region). Reference-free: a constant offset cancels."""
    if support is None:
        support = np.isfinite(chi) & (chi != 0)
    vox = np.asarray(voxel_size, float)[:3]
    out = {}
    for lab, name in focal_labels.items():
        r = regions == lab
        if not r.any():
            continue
        sl = ndi.find_objects(r.astype(np.int8))[0]
        pad = int(np.ceil(shell_mm[1] / vox.min())) + 1
        box = tuple(slice(max(s.start - pad, 0), min(s.stop + pad, n)) for s, n in zip(sl, r.shape))
        d = ndi.distance_transform_edt(~r[box], sampling=vox)
        shell = (d > shell_mm[0]) & (d <= shell_mm[1]) & mask[box] & (regions[box] == 0) & support[box]
        inner = r[box] & support[box]
        if inner.any() and shell.any():
            out[name] = float(chi[box][inner].mean() - chi[box][shell].mean())
    return out


def grade_case(answer_dir: str, chi_map: Optional[str] = None, submission: Optional[dict] = None,
               tolerances: Optional[dict] = None) -> dict:
    """Grade a χ map (NIfTI on the task grid, ppm) or region means (``{name: ppm}``) against a
    case's answers. With a map, region means and focal contrasts are measured from it with the
    answer key's labels, so the solver does not need the labels. Checks:

    - ``contrasts``: left - right difference of every bilateral region; edited ones must be within
      ``contrast_abs_ppm + contrast_rel * |true|``;
    - ``focal`` (map only): each focal region's contrast against the tissue around it, as a
      fraction of the true contrast; right sign and within ``focal_ratio``;
    - ``slope``: Theil-Sen slope of the demeaned region means against the demeaned truth, within
      ``slope`` (catches maps on the wrong scale, e.g. TE in ms, and guesses that ignore a global
      scale); offset-free MAE and Pearson r are reported.

    ``passed`` is true when every check passes. ``score`` is the fraction of checks passed.
    """
    tol = dict(DEFAULT_TOLERANCES)
    tol.update(tolerances or {})
    key = challenge.load_answer_key(answer_dir)
    rows = [r for r in key["regions"] if r["true_mean_ppm"] is not None]
    names = {int(r["label"]): r["region"] for r in rows}
    truth_means = {r["region"]: r["true_mean_ppm"] for r in rows}
    focal_rows = {int(r["label"]): r["region"] for r in rows if r["action"] == "focal"}
    edited = {r["region"] for r in rows if r["action"] not in ("keep",)}
    res = {"tolerances": tol}

    measured = {k: v for k, v in (submission or {}).items() if v is not None and np.isfinite(v)}
    if chi_map is not None:
        img = nib.load(chi_map)
        chi = np.asarray(img.dataobj, np.float32)
        if chi.ndim == 4:
            chi = chi[..., 0]
        reg_img = nib.load(os.path.join(answer_dir, "regions.nii.gz"))
        regions = np.asarray(reg_img.dataobj).astype(np.int32)
        if chi.shape != regions.shape:
            raise ValueError(f"χ map shape {chi.shape} differs from the task grid {regions.shape}")
        if not np.allclose(img.affine, reg_img.affine, atol=1e-3):
            res["warning"] = "the χ map's affine differs from the task's; compared voxel by voxel"
        mask = np.asarray(nib.load(os.path.join(answer_dir, "mask.nii.gz")).dataobj) > 0
        truth = np.asarray(nib.load(os.path.join(answer_dir, "chi.nii.gz")).dataobj, np.float32)
        measured = region_means(chi, regions, names)
        vox = reg_img.header.get_zooms()[:3]
        if focal_rows:
            got = focal_contrasts(chi, regions, focal_rows, mask, vox, tol["focal_shell_mm"])
            want = focal_contrasts(truth, regions, focal_rows, mask, vox, tol["focal_shell_mm"],
                                   support=np.ones(truth.shape, bool))
            fo = []
            for name in sorted(want):
                g = got.get(name)
                ratio = None if g is None or want[name] == 0 else g / want[name]
                ok = ratio is not None and tol["focal_ratio"][0] <= ratio <= tol["focal_ratio"][1]
                fo.append({"region": name, "true_contrast_ppm": round(want[name], 5),
                           "measured_contrast_ppm": None if g is None else round(g, 5),
                           "ratio": None if ratio is None else round(ratio, 3), "pass": bool(ok)})
            res["focal"] = fo
        ins = mask & np.isfinite(chi) & (chi != 0)
        if ins.sum() > 10:
            res["map_pearson_r"] = round(float(np.corrcoef(chi[ins], truth[ins])[0, 1]), 4)
        res["map_coverage"] = round(float(ins.sum() / max(mask.sum(), 1)), 4)
        if submission:
            diffs = [abs(submission[k] - measured[k]) for k in submission if k in measured]
            res["submission_vs_map_max_abs_ppm"] = round(max(diffs), 5) if diffs else None
    res["measured_means_ppm"] = {k: round(v, 5) for k, v in measured.items()}

    common = sorted(set(truth_means) & set(measured))
    res["n_regions"] = len(common)
    res["missing"] = sorted(set(truth_means) - set(measured))
    if len(common) >= 3:
        t = np.array([truth_means[k] for k in common])
        s = np.array([measured[k] for k in common])
        tc, sc = t - t.mean(), s - s.mean()
        slope = _theil_sen(tc, sc)
        res["slope"] = round(slope, 4)
        res["slope_pass"] = bool(tol["slope"][0] <= slope <= tol["slope"][1])
        res["offset_free_mae_ppm"] = round(float(np.abs(sc - tc).mean()), 5)
        res["pearson_r"] = round(float(np.corrcoef(t, s)[0, 1]), 4)
    cons = []
    for c in key["contrasts_left_minus_right"]:
        base = c["contrast"].split("_L-")[0]
        l, r = f"{base}_L", f"{base}_R"
        ed = l in edited or r in edited
        if l in measured and r in measured and np.isfinite(measured[l] - measured[r]):
            got = measured[l] - measured[r]
            err = got - c["true_ppm"]
            cons.append({"contrast": c["contrast"], "true_ppm": c["true_ppm"], "measured_ppm": round(got, 5),
                         "error_ppm": round(err, 5), "edited": ed,
                         "pass": bool(abs(err) <= tol["contrast_abs_ppm"] + tol["contrast_rel"] * abs(c["true_ppm"]))})
        else:      # a missing side counts as a fail, so leaving out a hard region does not help
            cons.append({"contrast": c["contrast"], "true_ppm": c["true_ppm"], "measured_ppm": None,
                         "error_ppm": None, "edited": ed, "pass": False})
    res["contrasts"] = cons

    checks = [c["pass"] for c in cons if c["edited"]] + [f["pass"] for f in res.get("focal", [])]
    if chi_map is None and focal_rows:     # region means only: a focal region counts by its presence
        checks += [name in measured for name in focal_rows.values()]
    checks.append(bool(res.get("slope_pass", False)))
    res["checks_passed"] = f"{sum(checks)}/{len(checks)}"
    res["score"] = round(sum(checks) / len(checks), 4) if checks else None
    res["passed"] = bool(checks) and all(checks)
    return res


def format_grade(res: dict) -> str:
    """A short text report of :func:`grade_case`'s result."""
    out = []
    if "slope" in res:
        out.append(f"regions: {res['n_regions']} measured; slope {res['slope']:.3f} "
                   f"({'PASS' if res['slope_pass'] else 'FAIL'}), offset-free MAE {res['offset_free_mae_ppm']:.4f} ppm, "
                   f"r {res['pearson_r']:.3f}")
    for c in res["contrasts"]:
        if c["edited"]:
            m = "missing" if c["measured_ppm"] is None else f"{c['measured_ppm']:+.4f}"
            out.append(f"  {c['contrast']:<14} true {c['true_ppm']:+.4f}  measured {m}  {'PASS' if c['pass'] else 'FAIL'}")
    for f in res.get("focal", []):
        m = "none" if f["measured_contrast_ppm"] is None else f"{f['measured_contrast_ppm']:+.4f}"
        out.append(f"  {f['region']:<14} true {f['true_contrast_ppm']:+.4f}  measured {m}  ratio {f['ratio']}  "
                   f"{'PASS' if f['pass'] else 'FAIL'}")
    out.append(f"checks passed: {res['checks_passed']}{'  (all passed)' if res['passed'] else ''}")
    return "\n".join(out)
