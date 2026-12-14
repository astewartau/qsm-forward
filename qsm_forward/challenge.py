"""QSM challenge datasets with known, edited regional susceptibility.

A challenge is a simulated multi-echo GRE scan (magnitude + phase NIfTI with BIDS sidecars, like a
real acquisition) whose χ truth is an in vivo map with some regions deliberately changed: a region's
mean set to a chosen value, offset, or scaled, so the left and right side of a structure can differ
by a chosen amount. Recovering those values from the data needs a real QSM reconstruction; reading
values from the literature does not give them. Answers (the true region means on the task grid,
the truth χ, mask and labels) go to a separate folder, so the task folder can be handed out alone.

Pipeline (:func:`make_challenge`):

1. inputs: an in vivo χ map (COSMOS preferred), its multi-echo magnitude, a brain mask and a region
   label map with names; :func:`load_shi_subject` reads them from the Shi et al. 2022 data as
   downloaded from OSF (raw orientation 1 + processed COSMOS, mask and χ atlas);
2. phantom: :func:`qsm_forward.phantoms.build_invivo_phantom` (cleaned χ truth, head model, M0,
   R2*), as the COSMOS-derived phantoms of qsm-qc were built;
3. region edits (:func:`edit_regions`) from a values file (:func:`load_values`), on the truth's grid
   before upsampling: inside a region the change is uniform (``set``, ``offset``) or proportional
   (``scale``), so the region's own texture is kept; unlabelled brain voxels within ``halo_mm`` of
   an edited region get the change with a Gaussian fall-off, so the boundary is a blend rather than
   a step. Values can be fixed or drawn from a seeded distribution;
4. simulation: :func:`qsm_forward.phantoms.upsample_phantom` (1.5x finer grid) and
   :func:`qsm_forward.phantoms.simulate_acquisition` (k-space crop to the acquisition voxel size,
   complex noise with σ calibrated on the source data);
5. outputs: the task folder (BIDS echoes with plain sidecars, optionally the region labels) and the
   answer folder (region means of the partial-volume truth on the task grid, L - R differences,
   χ, mask, labels, local field, the values used and every setting).

Everything random (value draws, noise) comes from ``seed``, so a challenge is reproducible from its
inputs, values file and seed. :func:`grade` scores a submission (region means) against the answers.

Command line: ``qsm-forward-challenge make | values | grade`` (see ``docs/challenges.md``).
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
from typing import Optional, Sequence

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

from . import phantoms
from .checks import InputError, check_acquisition, nonempty

# ---------------------------------------------------------------------------------------------
# Shi et al. 2022 χ atlas (atlas_modified_N.nii.gz; ids and abbreviations from the dataset's
# atlas_label_modified.txt)

SHI_ATLAS = {
    1: ("PU_L", "putamen, left"), 2: ("PU_R", "putamen, right"),
    3: ("CN_L", "caudate nucleus, left"), 4: ("CN_R", "caudate nucleus, right"),
    5: ("NAC_L", "nucleus accumbens, left"), 6: ("NAC_R", "nucleus accumbens, right"),
    7: ("VeP_L", "ventral pallidum, left"), 8: ("VeP_R", "ventral pallidum, right"),
    9: ("GP_L", "globus pallidus, left"), 10: ("GP_R", "globus pallidus, right"),
    13: ("SN_L", "substantia nigra, left"), 14: ("SN_R", "substantia nigra, right"),
    17: ("RN_L", "red nucleus, left"), 18: ("RN_R", "red nucleus, right"),
    19: ("STN_L", "subthalamic nucleus, left"), 20: ("STN_R", "subthalamic nucleus, right"),
    21: ("HN_L", "habenular nuclei, left"), 22: ("HN_R", "habenular nuclei, right"),
    23: ("AN_L", "thalamus, AN (atlas abbreviation), left"), 24: ("AN_R", "thalamus, AN (atlas abbreviation), right"),
    25: ("MN_L", "thalamus, MN (atlas abbreviation), left"), 26: ("MN_R", "thalamus, MN (atlas abbreviation), right"),
    27: ("IML_L", "thalamus, IML (atlas abbreviation), left"), 28: ("IML_R", "thalamus, IML (atlas abbreviation), right"),
    29: ("LN_L", "thalamus, LN (atlas abbreviation), left"), 30: ("LN_R", "thalamus, LN (atlas abbreviation), right"),
    31: ("Pul_L", "pulvinar, left"), 32: ("Pul_R", "pulvinar, right"),
    33: ("DN_L", "dentate nucleus, left"), 34: ("DN_R", "dentate nucleus, right"),
}
# Shi atlas id -> the head phantom's tissue label (caudate 1, globus pallidus 2, putamen 3, red
# nucleus 4, dentate 5, substantia nigra 6), for per-tissue R1, as the qsm-qc phantoms were built
SHI_ATLAS_TO_PHANTOM = {1: 3, 2: 3, 3: 1, 4: 1, 9: 2, 10: 2, 17: 4, 18: 4, 33: 5, 34: 5, 13: 6, 14: 6}
# Shi raw files do not record these; values from a later description of the protocol (unverified).
# They cancel when the challenge is simulated with the source protocol (the default).
SHI_TR_S = 0.044
SHI_FLIP_DEG = 20.0

# R2* rise per ppm of χ across deep grey nuclei at 3 T (median over the 8 Shi subjects, class means;
# qsm_forward/head_data/texture-model-shi-3T.json), when a subject has too few regions to fit its own
R2STAR_CHI_SLOPE_DEFAULT = 136.0

ACTIONS = ("keep", "set", "offset", "scale", "reference")
TASK_SUBJECT = "01"

# Default pass threshold of a left-right contrast, for both graders (grade for region means,
# qsm_forward.cases.grade_case for χ maps): |error| <= abs + rel x |true difference|. Calibrated on
# QSMxT runs with five dipole inversions (see qsm_forward.cases.DEFAULT_TOLERANCES).
CONTRAST_TOLERANCE_PPM = 0.015
CONTRAST_TOLERANCE_REL = 0.40

# What make_challenge writes, so --overwrite removes only these
_TASK_ENTRIES = (f"sub-{TASK_SUBJECT}", "dataset_description.json", os.path.join("derivatives", "regions"))
_ANSWER_FILES = ("answer_key.csv", "answer_key.json", "chi.nii.gz", "mask.nii.gz", "regions.nii.gz",
                 "local_field.nii.gz", "regions.tsv", "values_used.yaml", "generation.json", "grading_spec.json", "head.json")


def clear_outputs(task_dir: str, answer_dir: str) -> None:
    """Remove what :func:`make_challenge` writes to ``task_dir`` and ``answer_dir`` (nothing else)."""
    for e in _TASK_ENTRIES:
        p = os.path.join(task_dir, e)
        if os.path.isdir(p):
            shutil.rmtree(p)
        elif os.path.exists(p):
            os.remove(p)
    for f in _ANSWER_FILES:
        p = os.path.join(answer_dir, f)
        if os.path.exists(p):
            os.remove(p)


def _check_outputs(task_dir, answer_dir, overwrite, log):
    full = [d for d in (task_dir, answer_dir) if nonempty(d)]
    if not full:
        return
    if overwrite:
        clear_outputs(task_dir, answer_dir)
    elif overwrite is None:
        log(f"WARNING: {' and '.join(full)} already hold files; files from an earlier run that this run "
            f"does not write (e.g. later echoes) stay. Use --overwrite (overwrite=True) to remove them first.")
    else:
        raise InputError(f"{' and '.join(full)} already hold files. Choose another output folder, or use "
                         f"--overwrite (overwrite=True) to replace them.")


# ---------------------------------------------------------------------------------------------
# inputs


def estimate_noise_sigma(magnitude: np.ndarray, TEs: Sequence[float], mask: np.ndarray) -> float:
    """Complex noise σ (signal units) from multi-echo magnitude: the median over ``mask`` of the RMS
    residual of a signal-weighted log-linear mono-exponential fit, divided by 0.918 (the median of
    that residual for pure Gaussian noise with 6 echoes, n - 2 degrees of freedom). Real data add
    model error, so this is an upper bound; it is how the qsm-qc phantoms were calibrated."""
    te = np.asarray(TEs, float)
    X = np.asarray(magnitude, np.float64)[np.asarray(mask, bool)]
    Y = np.log(np.maximum(X, 1e-6))
    W = X ** 2
    sw, st, stt = W.sum(1), (W * te).sum(1), (W * te ** 2).sum(1)
    sy, sty = (W * Y).sum(1), (W * te * Y).sum(1)
    det = sw * stt - st ** 2
    b = (sw * sty - st * sy) / det
    a = (sy - b * st) / sw
    r = X - np.exp(a[:, None] + b[:, None] * te)
    s = np.sqrt((r ** 2).sum(1) / max(len(te) - 2, 1))
    return float(np.median(s) / 0.918)


def _shi_affine(shape, atlas):
    """1 mm, centred; axis 1 posterior -> anterior, axis 2 inferior -> superior (B0 along it). The
    sign of axis 0 is set so that the atlas's left structures are on the left (RAS world)."""
    a = np.eye(4)
    left = np.isin(atlas, [k for k, (n, _) in SHI_ATLAS.items() if n.endswith("_L")])
    right = np.isin(atlas, [k for k, (n, _) in SHI_ATLAS.items() if n.endswith("_R")])
    if left.any() and right.any():
        xl = np.nonzero(left)[0].mean()
        xr = np.nonzero(right)[0].mean()
        if xl > xr:                      # left at higher index: world x must decrease along axis 0
            a[0, 0] = -1.0
    c = (np.array(shape) - 1) / 2.0
    a[:3, 3] = -a[:3, :3] @ c
    return a


def _shi_subject_number(path: str, pattern: str):
    import re
    nums = [int(m.group(1)) for part in os.path.normpath(os.path.abspath(path)).split(os.sep)
            for m in [re.fullmatch(pattern, part)] if m]
    return nums[-1] if nums else None


def check_shi_paths(raw_mat: str, processed_dir: str) -> None:
    """Raise :class:`qsm_forward.checks.InputError` if a Shi subject's files are missing or the raw
    file and the processed folder name different subjects (``.../subjectN/1.mat`` and
    ``.../SubjectN``). All Shi subjects share one grid, so a mix-up would otherwise run and pair one
    subject's magnitude with another's χ."""
    hint = " 'qsm-forward-challenge download-shi N' (or qsm_forward.cases.download_shi) fetches a subject."
    if not os.path.isfile(raw_mat):
        raise InputError(f"no Shi raw file at {raw_mat}.{hint}")
    missing = [f for f in ("cosmos1.nii.gz", "mask1.nii.gz", "atlas_modified_1.nii.gz")
               if not os.path.isfile(os.path.join(processed_dir, f))]
    if missing:
        raise InputError(f"{processed_dir} is missing {', '.join(missing)}; it should be one subject's "
                         f"processed folder (shi/processed/SubjectN).{hint}")
    a = _shi_subject_number(raw_mat, r"subject(\d+)")
    b = _shi_subject_number(processed_dir, r"Subject(\d+)")
    if a is not None and b is not None and a != b:
        raise InputError(f"the raw file is subject {a} ({raw_mat}) but the processed folder is subject {b} "
                         f"({processed_dir}); give the same subject's files")


def load_shi_subject(raw_mat: str, processed_dir: str, orientation: int = 1, with_phase: bool = False) -> dict:
    """Read one Shi et al. 2022 subject as downloaded from OSF.

    ``raw_mat``: the raw file of head orientation 1 (OSF y6rc3, ``subjectN/1.mat``, MATLAB v7.3:
    ``data`` echoes x 160 x 224 x 210 complex, coil-combined; ``TE``, ``B0``). ``processed_dir``:
    the subject's folder of the processed set (OSF yfms7, ``train_data/SubjectN`` or
    ``test_data/SubjectN``: ``cosmos1``, ``mask1``, ``atlas_modified_1``).

    The processed maps are on orientation 1's grid; the raw orientation-1 data are the same grid
    after transposing to (210, 224, 160) and flipping axis 1, with the opposite phase sign (checked
    on all 8 subjects). Only orientation 1 pairs with COSMOS without registration.
    ``with_phase`` also returns ``phase`` (radians, echoes last, sign as in the raw file), which
    :mod:`qsm_forward.heads` uses for field gradients.
    """
    try:
        import h5py
    except ImportError as e:  # pragma: no cover
        raise ImportError("reading the Shi raw .mat files needs h5py (pip install h5py)") from e
    if orientation != 1:
        raise ValueError("only orientation 1 is on the COSMOS grid")
    check_shi_paths(raw_mat, processed_dir)
    cos_img = nib.load(os.path.join(processed_dir, "cosmos1.nii.gz"))
    chi = cos_img.get_fdata(dtype=np.float32)
    mask = np.asarray(nib.load(os.path.join(processed_dir, "mask1.nii.gz")).dataobj) > 0
    atlas = np.asarray(nib.load(os.path.join(processed_dir, "atlas_modified_1.nii.gz")).dataobj).astype(np.int32)
    with h5py.File(raw_mat, "r") as f:
        TEs = np.array(f["TE"]).ravel().astype(float)
        B0 = float(np.array(f["B0"]).ravel()[0])
        d = f["data"]
        mags, phases = [], []
        for i in range(d.shape[0]):
            e = d[i]
            z = np.flip(np.transpose(e["real"] + 1j * e["imag"], (2, 1, 0)), 1)
            mags.append(np.abs(z).astype(np.float32))
            if with_phase:
                phases.append(np.angle(z).astype(np.float32))
            del z
    mag = np.stack(mags, -1)
    del mags
    if mag.shape[:3] != chi.shape:
        raise ValueError(f"raw data {mag.shape[:3]} and COSMOS {chi.shape} grids differ: wrong subject or orientation?")
    regions = np.where(mask, atlas, 0).astype(np.int32)
    regions[~np.isin(regions, list(SHI_ATLAS))] = 0
    sigma = estimate_noise_sigma(mag, TEs, ndi.binary_erosion(mask, iterations=3))
    tissue = np.zeros(chi.shape, np.int16)
    for k, lab in SHI_ATLAS_TO_PHANTOM.items():
        tissue[regions == k] = lab
    out = {"chi": chi, "magnitude": mag, "mask": mask, "regions": regions,
          "region_names": {k: v for k, v in SHI_ATLAS.items()}, "TEs": TEs.tolist(), "B0": B0,
          "B0_dir": [0.0, 0.0, 1.0], "TR": SHI_TR_S, "flip_angle": SHI_FLIP_DEG,
          "voxel_size": [float(v) for v in cos_img.header.get_zooms()[:3]],
          "affine": _shi_affine(chi.shape, regions), "noise_sigma": sigma, "tissue_labels": tissue,
          "source": {"dataset": "Shi et al. 2022, NeuroImage 261:119522 (doi:10.1016/j.neuroimage.2022.119522)",
                     "raw": os.path.abspath(raw_mat), "processed": os.path.abspath(processed_dir),
                     "chi": "cosmos1 (COSMOS, orientation-1 frame)", "magnitude": "raw orientation 1",
                     "regions": "atlas_modified_1 (Shi χ atlas)"}}
    if with_phase:
        out["phase"] = np.stack(phases, -1)
    return out


def read_region_names(path: str) -> dict:
    """Region names from a TSV/CSV with columns ``index``, ``name`` and optionally ``description``."""
    with open(path, newline="", encoding="utf-8-sig") as fh:     # utf-8-sig: Excel's BOM
        dialect = csv.Sniffer().sniff(fh.read(4096), delimiters="\t,")
        fh.seek(0)
        rows = list(csv.DictReader(fh, dialect=dialect))
    return {int(r["index"]): (r["name"], r.get("description") or r["name"]) for r in rows}


# ---------------------------------------------------------------------------------------------
# values file


def default_values_path(name: str = "shi-default") -> str:
    """Path of a values file shipped with the package (``shi-default``, ``shi-example-asymmetry``)."""
    return os.path.join(os.path.dirname(__file__), "challenge_values", f"regions-{name}.yaml")


def load_values(path: str) -> dict:
    """Read a values file (YAML): ``regions: {NAME: {action, value, reference_ppm, ...}}``.

    ``action`` is one of ``keep`` (the subject's own values), ``set`` (region mean = value, ppm),
    ``offset`` (add value, ppm), ``scale`` (multiply by value), ``reference`` (region mean =
    ``reference_ppm``). ``value`` is a number or a seeded draw: ``{uniform: [lo, hi]}`` or
    ``{normal: [mean, sd]}``, optionally with ``sign: random`` (the drawn value's sign flipped with
    probability 1/2). Regions not listed are kept. A file may name another with
    ``base: <file>`` (relative to itself, or ``shi-default``); its regions are read first and the
    file's own entries update them."""
    import yaml

    with open(path) as fh:
        spec = yaml.safe_load(fh) or {}
    regions = {}
    base = spec.get("base")
    if base:
        bp = default_values_path(base) if not os.path.splitext(base)[1] else os.path.join(os.path.dirname(os.path.abspath(path)), base)
        regions.update(load_values(bp)["regions"])
    for name, entry in (spec.get("regions") or {}).items():
        entry = dict(entry or {})
        merged = dict(regions.get(name, {}))
        merged.update(entry)
        action = merged.get("action", "keep")
        if action not in ACTIONS:
            raise ValueError(f"{path}: region {name}: action {action!r} is not one of {ACTIONS}")
        if action in ("set", "offset", "scale") and "value" not in merged:
            raise ValueError(f"{path}: region {name}: action {action!r} needs a value")
        if action == "reference" and "reference_ppm" not in merged:
            raise ValueError(f"{path}: region {name}: action 'reference' needs reference_ppm")
        regions[name] = merged
    return {"regions": regions, "path": os.path.abspath(path)}


def _draw(v, rng):
    if isinstance(v, dict):
        if "uniform" in v:
            lo, hi = v["uniform"]
            x = float(rng.uniform(lo, hi))
        elif "normal" in v:
            mu, sd = v["normal"]
            x = float(rng.normal(mu, sd))
        else:
            raise ValueError(f"unknown distribution {v}")
        if v.get("sign") == "random":       # e.g. a size of 0.03-0.08 ppm, either direction
            x = x if rng.random() < 0.5 else -x
        return x
    return float(v)


def resolve_values(values: dict, region_names: dict, rng) -> dict:
    """{label: {name, action, value}} for the edited regions, with random values drawn in region
    order (so the draws depend only on the values file and the seed)."""
    by_name = {n: k for k, (n, _) in region_names.items()}
    unknown = sorted(set(values["regions"]) - set(by_name))
    if unknown:
        raise ValueError(f"values file names regions not in the label map: {unknown}; known: {sorted(by_name)}")
    out = {}
    for name in sorted(values["regions"], key=lambda n: by_name[n]):
        e = values["regions"][name]
        action = e.get("action", "keep")
        if action == "keep":
            continue
        if action == "reference":
            out[by_name[name]] = {"name": name, "action": "set", "value": float(e["reference_ppm"]),
                                  "requested": "reference"}
        else:
            out[by_name[name]] = {"name": name, "action": action, "value": _draw(e["value"], rng),
                                  "requested": e["value"]}
    return out


# ---------------------------------------------------------------------------------------------
# region edits


def edit_regions(chi: np.ndarray, mask: np.ndarray, regions: np.ndarray, resolved: dict, voxel_size,
                 halo_mm: float = 1.5, halo_sigma_mm: float = 0.75) -> tuple:
    """Apply the resolved edits to ``chi`` (ppm) inside ``mask``.

    Inside region r: ``set`` adds (value - mean_r), ``offset`` adds value, ``scale`` multiplies by
    value, so the region's own texture is kept and its mean becomes exactly what was asked.
    Unlabelled brain voxels (label 0) within ``halo_mm`` of an edited region get its additive change
    (for ``scale``: (value - 1) mean_r) times exp(-d^2 / 2 halo_sigma_mm^2), d the distance to the
    region, so the boundary blends; voxels of other regions are not changed. Returns
    (edited chi, {label: {mean_before, mean_after, delta, n_voxels}})."""
    chi = np.asarray(chi, np.float32)
    mask = np.asarray(mask, bool)
    regions = np.asarray(regions)
    out = chi.copy()
    info = {}
    add = np.zeros(chi.shape, np.float32)          # additive change per edited region, for the halo
    for lab, e in resolved.items():
        r = (regions == lab) & mask
        n = int(r.sum())
        if n == 0:
            info[lab] = {"n_voxels": 0, "mean_before": None, "mean_after": None, "delta": None}
            continue
        m = float(chi[r].mean())
        if e["action"] == "set":
            d = e["value"] - m
            out[r] = chi[r] + d
        elif e["action"] == "offset":
            d = e["value"]
            out[r] = chi[r] + d
        elif e["action"] == "scale":
            d = (e["value"] - 1.0) * m
            out[r] = chi[r] * e["value"]
        else:
            raise ValueError(e["action"])
        add[r] = d
        info[lab] = {"n_voxels": n, "mean_before": m, "mean_after": float(out[r].mean()), "delta": float(d)}
    edited = np.isin(regions, [k for k, v in info.items() if v["n_voxels"]]) & mask
    if halo_mm > 0 and edited.any():
        vox = np.asarray(voxel_size, float)[:3]
        dist, idx = ndi.distance_transform_edt(~edited, sampling=vox, return_indices=True)
        halo = mask & (regions == 0) & (dist > 0) & (dist <= halo_mm)
        near = tuple(i[halo] for i in idx)
        w = np.exp(-dist[halo] ** 2 / (2.0 * halo_sigma_mm ** 2)).astype(np.float32)
        out[halo] = chi[halo] + w * add[near]
    return out, info


def fit_r2star_chi_slope(r2star: np.ndarray, chi: np.ndarray, regions: np.ndarray, mask: np.ndarray,
                         min_voxels: int = 50) -> dict:
    """Slope of R2* (1/s) against χ (ppm) across the labelled regions of one subject: the mean R2* and
    mean χ of every region with at least ``min_voxels`` voxels in ``mask``, fitted with a robust
    (Theil-Sen) line. In deep grey matter both rise with iron, so the slope is how much R2* a χ edit
    should bring. An approximation: the real relation varies by nucleus (myelin, calcium), field
    strength and orientation. Returns the slope, intercept, Pearson r and the regions used."""
    from scipy.stats import theilslopes
    mask = np.asarray(mask, bool)
    xs, ys, names = [], [], []
    for lab in np.unique(regions[mask]):
        if lab == 0:
            continue
        r = (regions == lab) & mask
        if r.sum() < min_voxels:
            continue
        xs.append(float(chi[r].mean()))
        ys.append(float(r2star[r].mean()))
        names.append(int(lab))
    if len(xs) < 3:
        raise ValueError("need at least 3 labelled regions to fit the R2*-χ slope")
    x, y = np.array(xs), np.array(ys)
    slope, intercept, lo, hi = theilslopes(y, x)
    return {"slope_per_ppm": round(float(slope), 3), "intercept_per_s": round(float(intercept), 3),
            "slope_95ci_per_ppm": [round(float(lo), 3), round(float(hi), 3)],
            "pearson_r": round(float(np.corrcoef(x, y)[0, 1]), 4), "n_regions": len(xs),
            "regions": names, "fit": "Theil-Sen, region means of R2* (source magnitude fit) against source χ"}


# ---------------------------------------------------------------------------------------------
# challenge


def _md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _save_gz(src_nii: str, dst: str, dtype=None):
    img = nib.load(src_nii)
    data = np.asanyarray(img.dataobj)
    if dtype is not None:
        data = data.astype(dtype)
    out = nib.Nifti1Image(data, img.affine)
    out.header.set_zooms(img.header.get_zooms()[:3])
    out.header.set_xyzt_units("mm")
    out.set_qform(img.affine, code=1)
    out.set_sform(img.affine, code=1)
    nib.save(out, dst)


def _write_tsv(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def _pairs(region_names: dict) -> list:
    """(left label, right label, base name) for names ending in _L / _R."""
    by_name = {n: k for k, (n, _) in region_names.items()}
    out = []
    for n, k in sorted(by_name.items(), key=lambda t: t[1]):
        if n.endswith("_L") and n[:-2] + "_R" in by_name:
            out.append((k, by_name[n[:-2] + "_R"], n[:-2]))
    return out


def make_challenge(chi: np.ndarray, magnitude: np.ndarray, mask: np.ndarray, regions: np.ndarray,
                   region_names: dict, TEs: Sequence[float], voxel_size, task_dir: str, answer_dir: str,
                   values: Optional[dict] = None, seed: Optional[int] = None, B0: float = 3.0, B0_dir=(0.0, 0.0, 1.0),
                   TR: float = 0.035, flip_angle: float = 15.0, affine: Optional[np.ndarray] = None,
                   noise_sigma: Optional[float] = None, acq_voxel_size=None, acq_TEs: Optional[Sequence[float]] = None,
                   acq_B0: Optional[float] = None, upsample: float = 1.5, tissue_labels: Optional[np.ndarray] = None,
                   give_labels: bool = False, halo_mm: float = 1.5, work_dir: Optional[str] = None,
                   keep_work: bool = False, source: Optional[dict] = None, clean: Optional[dict] = None,
                   workers: int = 2, r2star_coupling: bool = True, sources: Optional[list] = None,
                   source_edge_mm: float = 15.0, source_region_gap_mm: float = 6.0, log=print,
                   overwrite: Optional[bool] = None, noise_seed: Optional[int] = None) -> dict:
    """Build one challenge: task folder (handed to the solver) and answer folder (kept back).

    ``chi``, ``magnitude`` (echoes last), ``mask``, ``regions`` are on one grid of ``voxel_size``
    mm with ``affine``; ``region_names`` maps label -> (name, description); ``TEs`` (s), ``B0``
    (T), ``TR`` (s), ``flip_angle`` (degrees) describe the source acquisition. ``acq_*`` override
    the simulated protocol (default: the source's). ``noise_sigma`` is the complex noise σ in the
    magnitude's units (None: estimated from the magnitude, :func:`estimate_noise_sigma`; 0: no
    noise). ``values`` from :func:`load_values` (None: no edits). ``tissue_labels``: head phantom
    tissue labels inside the brain (for per-tissue R1; matter only if TR or flip angle change).

    ``r2star_coupling``: an edited region's R2* changes with its χ, as iron raises both. The slope
    is fitted on the source subject (:func:`fit_r2star_chi_slope`: R2* against χ over the atlas
    regions' means), scaled to the simulated field strength, and ΔR2* = slope x Δχ is added where χ
    was edited (with the halo). False keeps the source R2*, which leaves the edited regions with
    their old R2* (a sign of which ones were edited). ``sources`` is a list of :class:`qsm_forward.phantoms.SourceSpec`
    inserted after the region edits (:func:`qsm_forward.phantoms.insert_sources`); a spec without a
    ``region`` is placed at least ``source_edge_mm`` inside the brain and ``source_region_gap_mm``
    from every labelled region. Each inserted source becomes a graded region ``focal_NN`` in the
    answer key (and in the task's label map if ``give_labels``).

    ``give_labels`` (default False) puts the region label map in the task folder. Without it the task
    holds only what a scanner gives (magnitude, phase, sidecars); grading from a χ map works either way.

    ``noise_seed``: draw the noise from this seed instead of ``seed``, so the same edits (and sources)
    get a new noise draw: a noise replicate. Default: the noise follows ``seed``.

    ``overwrite``: if the task or answer folder already holds files, remove what an earlier run wrote
    (True), refuse with :class:`qsm_forward.checks.InputError` (False), or carry on with a warning
    (None, default; files this run does not write stay).
    """
    t_start = _now()
    check_acquisition(TEs=TEs, TR=TR, B0=B0, voxel_size=voxel_size, flip_angle=flip_angle, B0_dir=B0_dir,
                      what="source")
    check_acquisition(TEs=acq_TEs, B0=acq_B0, voxel_size=acq_voxel_size, what="simulated")
    if acq_TEs is not None:
        check_acquisition(TEs=acq_TEs, TR=TR, what="simulated")
    _check_outputs(task_dir, answer_dir, overwrite, log)
    if seed is None:          # a short seed can be recovered from the noise in the task images
        import secrets
        seed = secrets.randbits(128)
    vox = np.asarray(voxel_size, float)[:3]
    affine = np.diag(list(vox) + [1.0]) if affine is None else np.asarray(affine, float)
    mag = np.asarray(magnitude, np.float32)
    if mag.ndim == 3:
        mag = mag[..., None]
    mask = np.asarray(mask, bool)
    regions = np.where(mask, np.asarray(regions), 0).astype(np.int32)
    ss = np.random.SeedSequence(int(seed))
    # spawn(3)[:2] equals spawn(2): tasks without sources keep their values and noise draws
    rng_values, rng_noise, rng_sources = [np.random.default_rng(s) for s in ss.spawn(3)]
    # 63 bits: a short noise seed could be found by matching the noise in the air of the task images
    noise_seed_given = noise_seed
    if noise_seed is not None:        # a noise replicate: values and sources from seed, noise from its own seed
        rng_noise = np.random.default_rng(np.random.SeedSequence([int(noise_seed), 0x4015E]))
    noise_seed = int(rng_noise.integers(2 ** 63 - 1, dtype=np.int64))
    region_names = dict(region_names)
    if noise_sigma is None:
        noise_sigma = estimate_noise_sigma(mag, TEs, ndi.binary_erosion(mask, iterations=3))
    resolved = resolve_values(values, region_names, rng_values) if values else {}

    # 1. phantom on the source grid (cleaned truth, head model), as the qsm-qc phantoms
    log(f"building phantom ({chi.shape}, {vox.tolist()} mm)")
    ph = phantoms.build_invivo_phantom(
        chi, mag, TEs, vox, mask, affine=affine, chi_support=mask, TR=TR, flip_angle=flip_angle,
        B0_dir=B0_dir, seg=tissue_labels, clean=clean, neck_mm=40.0, cut_extend_mm=20.0, name="challenge")
    del mag
    box = tuple(slice(lo, hi) for lo, hi in ph.fov)
    reg_ext = np.zeros(ph.chi.shape, np.int32)
    reg_ext[box] = regions

    # 2. region edits on the cleaned truth, inside the brain
    chi_before = ph.chi.copy()
    edited, edit_info = edit_regions(ph.chi, ph.mask, reg_ext, resolved, vox, halo_mm=halo_mm)
    ph.chi = np.where(ph.mask, edited, ph.chi).astype(np.float32)
    # nothing about the edits goes to the log: it is often saved or seen by the solver; the edits,
    # skipped regions and seed are in the answer folder (values_used.yaml, generation.json)

    # 2a. R2* follows the χ edits (iron raises both), with a slope fitted on this subject
    coupling = None
    if r2star_coupling and resolved:
        try:
            coupling = fit_r2star_chi_slope(ph.R2star, chi_before, reg_ext, ph.mask)
        except ValueError:      # too few regions with enough voxels (small or heavily warped heads)
            coupling = {"slope_per_ppm": R2STAR_CHI_SLOPE_DEFAULT, "fit": "default: too few regions to fit "
                        "(median nuclei slope of the 8 Shi subjects at 3 T, scaled with B0)"}
            coupling["slope_per_ppm"] = round(R2STAR_CHI_SLOPE_DEFAULT * float(B0) / 3.0, 3)
        sim_B0 = float(acq_B0 or B0)
        coupling.update(source_B0=float(B0), simulated_B0=sim_B0,
                        slope_applied_per_ppm=round(coupling["slope_per_ppm"] * sim_B0 / float(B0), 3))
        dchi = np.where(ph.mask, ph.chi - chi_before, 0.0)
        ph.R2star = np.maximum(ph.R2star + coupling["slope_applied_per_ppm"] * dchi, 1.0).astype(np.float32)

    # 2b. focal sources, away from the brain edge and from the labelled regions
    focal = {}
    if sources:
        import dataclasses
        dist_edge = ndi.distance_transform_edt(ph.mask, sampling=vox)
        near_reg = ndi.distance_transform_edt(reg_ext == 0, sampling=vox) < source_region_gap_mm
        allowed = ph.mask & (dist_edge >= source_edge_mm) & ~near_reg
        specs = [dataclasses.replace(sp, region=allowed) if sp.region is None else sp for sp in sources]
        n_before = len(ph.sources)
        ph = phantoms.insert_sources(ph, specs, seed=int(rng_sources.integers(2 ** 63 - 1, dtype=np.int64)))
        base = 100 * (max(region_names) // 100 + 1)
        for i, rec in enumerate(ph.sources[n_before:], 1):
            lab = base + i
            name = f"focal_{i:02d}"
            reg_ext[(ph.source_labels == rec["id"]) & ph.mask & (reg_ext == 0)] = lab
            region_names[lab] = (name, "focal region")
            delta = rec.get("core_delta_chi_ppm", rec.get("delta_chi_ppm"))
            if delta is None and "chi_ppm" in rec:
                delta = rec["chi_ppm"] - rec["tissue_chi_ppm"]
            focal[lab] = {"name": name, "kind": rec["kind"], "delta_ppm": delta,
                          "radius_mm": rec["radius_mm"], "center_vox_source_grid": rec["center_vox"],
                          "volume_ml": rec["volume_ml"]}

    # 3. finer grid, simulation
    f = float(upsample)
    pad = []
    for n in ph.chi.shape:                         # pad so factor x shape is whole (1.5: even sizes)
        k = 0
        while abs((n + k) * f - round((n + k) * f)) > 1e-6:
            k += 1
        pad.append(k)
    if any(pad):
        ph, reg_ext = _pad_phantom(ph, reg_ext, pad)
    log(f"upsampling x{f}")
    fine = phantoms.upsample_phantom(ph, f) if f != 1.0 else ph
    if f != 1.0:
        reg_fine = phantoms._affine_zoom(reg_ext.astype(np.float32), f, fine.chi.shape, 0).astype(np.int32)
        reg_fine[~fine.mask] = 0
    else:
        reg_fine = reg_ext
    del ph, chi_before
    parent = os.path.dirname(os.path.abspath(task_dir))
    os.makedirs(parent, exist_ok=True)
    work = work_dir or tempfile.mkdtemp(prefix=".challenge-work-", dir=parent)
    bids = os.path.join(work, "bids")
    log(f"simulating ({fine.chi.shape} at {fine.voxel_size.round(3).tolist()} mm)")
    sim = phantoms.simulate_acquisition(
        fine, bids, acq_TEs or TEs, B0=acq_B0 or B0, TR=TR, flip_angle=flip_angle,
        voxel_size=acq_voxel_size if acq_voxel_size is not None else vox, B0_dir=B0_dir,
        noise_sigma=noise_sigma or None, seed=noise_seed, subject="1", workers=workers,
        extra_labels={"regions": reg_fine})
    del fine, reg_fine

    # 4. answers: truth region means on the task grid
    der = sim["derivatives"]
    truth = np.asarray(nib.load(sim["chi"]).dataobj, np.float32)
    tmask = np.asarray(nib.load(sim["mask"]).dataobj) > 0
    treg = np.asarray(nib.load(os.path.join(der, "sub-1_desc-regions_dseg.nii")).dataobj).astype(np.int32)
    treg[~tmask] = 0
    os.makedirs(answer_dir, exist_ok=True)
    os.makedirs(task_dir, exist_ok=True)
    rows = []
    means = {}
    for lab in sorted(region_names):
        name, desc = region_names[lab]
        r = treg == lab
        n = int(r.sum())
        mean = float(truth[r].mean()) if n else None
        means[lab] = mean
        e = resolved.get(lab)
        fo = focal.get(lab)
        rows.append({"region": name, "label": int(lab), "description": desc, "n_voxels": n,
                     "true_mean_ppm": None if mean is None else round(mean, 5),
                     "action": e["action"] if e else ("focal" if fo else "keep"),
                     "value": round(e["value"], 5) if e else (round(float(fo["delta_ppm"]), 5) if fo else None),
                     "mean_before_edit_ppm": None if not e or edit_info[lab]["mean_before"] is None
                     else round(edit_info[lab]["mean_before"], 5)})
    contrasts = []
    for l, r_, base in _pairs(region_names):
        if means[l] is not None and means[r_] is not None:
            contrasts.append({"contrast": f"{base}_L-{base}_R", "true_ppm": round(means[l] - means[r_], 5),
                              "edited": bool(l in resolved or r_ in resolved)})
    with open(os.path.join(answer_dir, "answer_key.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    key = {"units": "ppm", "r2star_coupling": coupling, "chi_reference": "the truth's zero is the median χ over the source brain mask "
           "before editing; compare differences between regions (reference-free), not absolute values",
           "region_mean": "mean of the partial-volume truth χ over the region's voxels on the task grid, "
           "inside the truth mask", "regions": rows, "contrasts_left_minus_right": contrasts}
    with open(os.path.join(answer_dir, "answer_key.json"), "w") as fh:
        json.dump(key, fh, indent=1)
    for name, dst, dt in (("Chimap", "chi.nii.gz", np.float32), ("mask", "mask.nii.gz", np.uint8),
                          ("desc-regions_dseg", "regions.nii.gz", np.int16),
                          ("fieldmap-local", "local_field.nii.gz", np.float32)):
        _save_gz(os.path.join(der, f"sub-1_{name}.nii"), os.path.join(answer_dir, dst), dt)
    _write_tsv(os.path.join(answer_dir, "regions.tsv"), ["index", "name", "description"],
               [(k, *region_names[k]) for k in sorted(region_names)])
    import yaml
    with open(os.path.join(answer_dir, "values_used.yaml"), "w") as fh:
        used = {"seed": int(seed), "regions": {e["name"]: {"action": e["action"], "value": round(e["value"], 6)}
                                               for e in resolved.values()}}
        if coupling:
            used["r2star_per_ppm"] = coupling["slope_applied_per_ppm"]
        if focal:
            used["focal"] = {f["name"]: {"kind": f["kind"], "delta_ppm": round(float(f["delta_ppm"]), 6),
                                         "radius_mm": f["radius_mm"]} for f in focal.values()}
        yaml.safe_dump(used, fh, sort_keys=False)

    # 5. task folder: echoes with plain sidecars, nothing about the truth or the edits
    anat_src = sim["anat"]
    anat = os.path.join(task_dir, f"sub-{TASK_SUBJECT}", "anat")
    os.makedirs(anat, exist_ok=True)
    keep_keys = ("EchoTime", "MagneticFieldStrength", "EchoNumber", "RepetitionTime", "FlipAngle", "ImageType")
    TEs_out = [float(t) for t in (acq_TEs or TEs)]
    for i in range(1, len(TEs_out) + 1):
        for part in ("mag", "phase"):
            stem = f"_echo-{i}_part-{part}_MEGRE"
            _save_gz(os.path.join(anat_src, f"sub-1{stem}.nii"), os.path.join(anat, f"sub-{TASK_SUBJECT}{stem}.nii.gz"))
            side = json.load(open(os.path.join(anat_src, f"sub-1{stem}.json")))
            side = {k: side[k] for k in keep_keys if k in side}
            if list(np.round(np.asarray(B0_dir, float) / np.linalg.norm(B0_dir), 6)) != [0.0, 0.0, 1.0]:
                side["B0_dir"] = [float(v) for v in B0_dir]
            with open(os.path.join(anat, f"sub-{TASK_SUBJECT}{stem}.json"), "w") as fh:
                json.dump(side, fh, indent=1)
    with open(os.path.join(task_dir, "dataset_description.json"), "w") as fh:
        json.dump({"Name": "QSM task", "BIDSVersion": "1.9.0", "DatasetType": "raw"}, fh, indent=1)
    if give_labels:
        lab_dir = os.path.join(task_dir, "derivatives", "regions", f"sub-{TASK_SUBJECT}", "anat")
        os.makedirs(lab_dir, exist_ok=True)
        _save_gz(os.path.join(der, "sub-1_desc-regions_dseg.nii"),
                 os.path.join(lab_dir, f"sub-{TASK_SUBJECT}_desc-regions_dseg.nii.gz"), np.int16)
        _write_tsv(os.path.join(lab_dir, f"sub-{TASK_SUBJECT}_desc-regions_dseg.tsv"), ["index", "name", "description"],
                   [(k, *region_names[k]) for k in sorted(region_names)])

    gen = {"qsm_forward_version": _version(), "seed": int(seed), "noise_seed": noise_seed,
           "noise_seed_given": None if noise_seed_given is None else int(noise_seed_given),
           "values_file": (values or {}).get("path"), "noise_sigma": float(noise_sigma or 0.0),
           "upsample": f, "halo_mm": halo_mm, "give_labels": bool(give_labels),
           "r2star_coupling": coupling, "focal": list(focal.values()),
           "source": source or {}, "source_protocol": {"TEs": [float(t) for t in TEs], "B0": B0, "TR": TR,
                                                      "flip_angle": flip_angle, "voxel_size": vox.tolist()},
           "simulation": sim["simulation"], "edits": {e["name"]: {**{k: v for k, v in e.items() if k != "name"},
                                                               **edit_info[lab]} for lab, e in resolved.items()},
           "task_files_md5": {os.path.relpath(p, task_dir): _md5(p) for p in _files(task_dir)},
           "runtime_s": round(_now() - t_start, 1)}
    with open(os.path.join(answer_dir, "generation.json"), "w") as fh:
        json.dump(gen, fh, indent=1, default=phantoms._json_default)
    if not keep_work and work_dir is None:
        shutil.rmtree(work, ignore_errors=True)
    log(f"done in {gen['runtime_s']} s")
    log(f"task (give to the solver): {task_dir}")
    log(f"answers (keep back; the edits, seed and truth are here): {answer_dir}")
    return {"task_dir": task_dir, "answer_dir": answer_dir, "answer_key": key, "generation": gen}


def _pad_phantom(ph, reg, pad):
    """Pad every array of the phantom (and the region map) at the far end of each axis by ``pad``
    slices, replicating the edge (air stays air); the field of view is unchanged."""
    widths = [(0, int(k)) for k in pad]
    for key in ("chi", "M0", "R1", "R2star", "mask", "seg", "filled", "source_labels"):
        a = getattr(ph, key)
        if a is not None:
            setattr(ph, key, np.pad(a, widths, mode="edge"))
    return ph, np.pad(reg, widths, mode="constant")


def _files(d):
    for root, _, files in os.walk(d):
        for fn in sorted(files):
            yield os.path.join(root, fn)


def _now():
    import time
    return time.time()


def _version():
    try:
        from .qsm_forward import get_version
        return get_version()
    except Exception:  # pragma: no cover
        return "unknown"


# ---------------------------------------------------------------------------------------------
# grading


def load_answer_key(answer_dir: str) -> dict:
    """The answer key (``answer_key.json``) of an answer folder written by :func:`make_challenge`."""
    p = os.path.join(answer_dir, "answer_key.json")
    if not os.path.exists(p):
        raise InputError(f"{answer_dir} is not an answer folder (it has no answer_key.json). Give the "
                         f"'answers' folder that 'make' or 'case' wrote, e.g. cases/c001/answers.")
    with open(p) as fh:
        return json.load(fh)


def read_submission(path: str) -> dict:
    """Region means from a CSV/TSV with columns ``region`` and ``chi_ppm`` (or ``mean_ppm``)."""
    with open(path, newline="", encoding="utf-8-sig") as fh:     # utf-8-sig: Excel's BOM
        dialect = csv.Sniffer().sniff(fh.read(4096), delimiters="\t,")
        fh.seek(0)
        rows = list(csv.DictReader(fh, dialect=dialect))
    col = "chi_ppm" if rows and "chi_ppm" in rows[0] else "mean_ppm"
    out = {}
    for r in rows:
        v = (r.get(col) or "").strip()
        name = (r.get("region") or "").strip()
        if name in out:
            raise ValueError(f"{path}: region {name} is listed twice")
        if v and v.lower() not in ("nan", "na"):
            try:
                out[name] = float(v)
            except ValueError:
                raise ValueError(f"{path}: region {name}: {v!r} is not a number") from None
    return out


def grade(answer_dir: str, submission: dict, tolerance_ppm: float = CONTRAST_TOLERANCE_PPM,
          relative_tolerance: float = CONTRAST_TOLERANCE_REL) -> dict:
    """Score region means against the answer key, without depending on the χ reference.

    - ``contrasts``: each left - right difference of the answer key; a contrast passes if
      |error| <= ``tolerance_ppm`` + ``relative_tolerance`` x |true difference| (QSM
      reconstructions typically underestimate contrast by 10-35 %). A contrast with a missing or
      non-numeric side fails. Edited contrasts are the ones that cannot be guessed from left-right
      symmetry or literature values.
    - ``regions``: errors after removing the mean over the submitted regions from both sides (so
      any constant reference offset cancels): MAE, RMSE and Pearson r; ``coverage`` is the fraction
      of the answer key's regions submitted.
    """
    key = load_answer_key(answer_dir)
    truth = {r["region"]: r["true_mean_ppm"] for r in key["regions"] if r["true_mean_ppm"] is not None}
    edited = {r["region"] for r in key["regions"] if r["action"] != "keep"}
    sub = {k: v for k, v in submission.items() if v is not None and np.isfinite(v)}
    common = sorted(set(truth) & set(sub))
    res = {"n_regions_graded": len(common), "missing": sorted(set(truth) - set(sub)),
           "coverage": round(len(common) / max(len(truth), 1), 4),
           "tolerance_ppm": tolerance_ppm, "relative_tolerance": relative_tolerance}
    if common:
        t = np.array([truth[k] for k in common])
        s_ = np.array([sub[k] for k in common])
        e = (s_ - s_.mean()) - (t - t.mean())
        res["regions"] = {"mae_ppm": float(np.abs(e).mean()), "rmse_ppm": float(np.sqrt((e ** 2).mean())),
                          "pearson_r": float(np.corrcoef(t, s_)[0, 1]) if len(common) > 2 else None,
                          "per_region_error_ppm": {k: round(float(v), 5) for k, v in zip(common, e)}}
    cons = []
    for c in key["contrasts_left_minus_right"]:
        base = c["contrast"].split("_L-")[0]
        l, r = f"{base}_L", f"{base}_R"
        ed = bool(c["edited"] or l in edited or r in edited)
        if l in sub and r in sub:
            got = sub[l] - sub[r]
            err = got - c["true_ppm"]
            cons.append({"contrast": c["contrast"], "true_ppm": c["true_ppm"], "submitted_ppm": round(got, 5),
                         "error_ppm": round(err, 5), "edited": ed,
                         "pass": bool(abs(err) <= tolerance_ppm + relative_tolerance * abs(c["true_ppm"]))})
        else:
            cons.append({"contrast": c["contrast"], "true_ppm": c["true_ppm"], "submitted_ppm": None,
                         "error_ppm": None, "edited": ed, "pass": False})
    res["contrasts"] = cons
    ed = [c for c in cons if c["edited"]]
    res["edited_contrasts_passed"] = f"{sum(c['pass'] for c in ed)}/{len(ed)}"
    res["all_contrasts_passed"] = f"{sum(c['pass'] for c in cons)}/{len(cons)}"
    return res


# ---------------------------------------------------------------------------------------------
# command line


def _parser():
    import argparse

    from .checks import help_formatter
    from .qsm_forward import get_version
    fmt = help_formatter()
    ap = argparse.ArgumentParser(prog="qsm-forward-challenge", formatter_class=fmt, description="QSM challenge "
                                 "datasets with edited regional susceptibility (see docs/challenges.md).")
    ap.add_argument("--version", action="version", version=f"%(prog)s {get_version()}")
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="{make,case,head,download-shi,values,grade}")

    m = sub.add_parser("make", formatter_class=fmt, help="build a task folder and an answer folder "
                       "(without --values: a plain simulation of the source, no edits)")
    src = m.add_argument_group("source (Shi et al. 2022 as downloaded from OSF, or generic NIfTI)")
    src.add_argument("--shi-raw", help="raw orientation-1 file of one subject, e.g. shi/raw/subject1/1.mat "
                     "(from 'download-shi')")
    src.add_argument("--shi-processed", help="the same subject's processed folder, e.g. shi/processed/Subject1")
    src.add_argument("--chi", help="generic: χ map (ppm), e.g. COSMOS")
    src.add_argument("--magnitude", help="generic: multi-echo magnitude, echoes last (4-D)")
    src.add_argument("--mask", help="generic: brain mask")
    src.add_argument("--regions", help="generic: region label map")
    src.add_argument("--region-names", help="generic: TSV/CSV with index, name[, description]")
    src.add_argument("--source-TEs", type=float, nargs="+", help="generic: echo times of the magnitude (s)")
    src.add_argument("--source-B0", type=float, default=3.0, help="generic: field strength (T)")
    src.add_argument("--source-TR", type=float, default=0.035, help="generic: TR (s)")
    src.add_argument("--source-flip-angle", type=float, default=15.0, help="generic: flip angle (degrees)")
    m.add_argument("--values", default=None, help="region values file (YAML); default: no edits. "
                   "'qsm-forward-challenge values' writes the default to edit")
    m.add_argument("--seed", type=int, default=None, help="seeds value draws and noise. Default: a random 128-bit "
                   "seed, written to the answers only. Keep any seed you give secret: a short one can be found from "
                   "the noise in the task images, and the edits with it")
    m.add_argument("--out", required=True, help="output folder: <out>/task and <out>/answers")
    m.add_argument("--task-dir", default=None, help="task folder (default <out>/task)")
    m.add_argument("--answer-dir", default=None, help="answer folder (default <out>/answers)")
    m.add_argument("--TEs", type=float, nargs="+", default=None, help="simulated echo times (s); default the source's")
    m.add_argument("--B0", type=float, default=None, help="simulated field strength (T); default the source's")
    m.add_argument("--voxel-size", type=float, nargs=3, default=None, help="simulated voxel size (mm); default the source's")
    m.add_argument("--noise-sigma", type=float, default=None,
                   help="complex noise σ in the source magnitude's units; default: estimated from the source; 0: none")
    m.add_argument("--upsample", type=float, default=1.5, help="simulate on a grid this many times finer")
    m.add_argument("--halo-mm", type=float, default=1.5, help="blend edits into unlabelled tissue within this distance (mm)")
    m.add_argument("--with-labels", action="store_true", help="also put the region label map in the task folder "
                   "(default: only magnitude, phase and sidecars, as from a scanner)")
    m.add_argument("--no-r2star-coupling", action="store_true", help="keep the source R2* in edited regions")
    m.add_argument("--workers", type=int, default=2, help="FFT threads")
    m.add_argument("--keep-work", action="store_true", help="keep the intermediate simulation folder")
    m.add_argument("--overwrite", action="store_true", help="remove the files of an earlier run in the task and "
                   "answer folders first (without it, an earlier run's files are kept, with a warning)")

    c = sub.add_parser("case", formatter_class=fmt,
                       help="build a hidden-truth case with random, seeded edits (qsm_forward.cases)")
    cs = c.add_argument_group("source head: a Shi et al. 2022 subject, a BIDS multi-echo GRE, or NIfTI files")
    cs.add_argument("--shi-raw", help="raw orientation-1 file of one subject, e.g. shi/raw/subject1/1.mat "
                    "(from 'download-shi')")
    cs.add_argument("--shi-processed", help="the same subject's processed folder, e.g. shi/processed/Subject1")
    cs.add_argument("--bids", metavar="DIR", help="a BIDS dataset; the subject's *_echo-N_part-{mag,phase}_MEGRE "
                    "files and sidecars (echo times, field strength, TR, flip angle) are the source. Needs --labels")
    cs.add_argument("--bids-subject", help="subject label (with or without 'sub-')")
    cs.add_argument("--bids-session", default=None, help="session label, if the subject has several")
    cs.add_argument("--bids-acq", default=None, help="acq label, if the subject has several GRE runs")
    cs.add_argument("--bids-run", default=None, help="run label, if the subject has several GRE runs")
    cs.add_argument("--magnitude", nargs="+", help="NIfTI source: magnitude, one 4-D file (echoes last) or one file "
                    "per echo. Needs --phase, --source-TEs and --labels")
    cs.add_argument("--phase", nargs="+", help="NIfTI source: phase in the same form (radians, or scanner "
                    "integers, scaled to radians automatically)")
    cs.add_argument("--source-TEs", type=float, nargs="+", help="NIfTI source: echo times (s)")
    cs.add_argument("--source-B0", type=float, default=3.0, help="NIfTI source: field strength (T)")
    cs.add_argument("--source-TR", type=float, default=0.035, help="NIfTI source: TR (s)")
    cs.add_argument("--source-flip-angle", type=float, default=15.0, help="NIfTI source: flip angle (degrees)")
    cs.add_argument("--mask", default=None, help="BIDS/NIfTI source: brain mask on the GRE grid. Default: the "
                    "outline of --labels (every labelled voxel, holes filled)")
    c.add_argument("--seed", type=int, default=None, help="seeds every random choice: head, regions, values, sources, "
                   "noise. Default: a random 128-bit seed, recorded only in the answers. A short seed can be found "
                   "from the noise in the task images, so keep any seed you give secret")
    c.add_argument("--noise-seed", type=int, default=None, help="draw the noise from this seed instead of --seed: "
                   "the same case with new noise (a noise replicate)")
    c.add_argument("--noise-sigma", type=float, default=None, help="complex noise σ in the source magnitude's units; "
                   "default: estimated from the source; 0: no noise (the noiseless twin)")
    c.add_argument("--out", required=True, help="output folder: <out>/task and <out>/answers")
    c.add_argument("--augmentations", default="standard",
                   help="preset (standard, regions, intact) or a YAML/JSON file with region_offsets and focal_sources")
    c.add_argument("--with-labels", action="store_true", help="also put the region label map in the task folder")
    c.add_argument("--TEs", type=float, nargs="+", default=None, help="simulated echo times (s); default the source's")
    c.add_argument("--B0", type=float, default=None, help="simulated field strength (T); default the source's")
    c.add_argument("--workers", type=int, default=2, help="FFT threads")
    c.add_argument("--overwrite", action="store_true", help="replace a case already in --out (without it, a "
                   "non-empty task or answers folder is an error)")
    _head_args(c)
    c.add_argument("--warp", action=argparse.BooleanOptionalAction, default=True,
                   help="build the case on a new head made from the subject for this seed (warped, tissue values "
                   "and texture redrawn; qsm_forward.heads). --no-warp: a Shi subject is used as it is (its own "
                   "head and COSMOS χ); a BIDS/NIfTI head keeps its anatomy and gets new values and texture")

    h = sub.add_parser("head", formatter_class=fmt, help="make one warped head from a Shi subject and write its "
                       "maps (χ, mask, classes, regions, R2*, trust) to look at; 'case' makes and simulates one itself")
    h.add_argument("--shi-raw", required=True, help="raw orientation-1 file of one subject, e.g. shi/raw/subject1/1.mat")
    h.add_argument("--shi-processed", required=True, help="the same subject's processed folder, e.g. shi/processed/Subject1")
    h.add_argument("--out", required=True, help="output folder")
    h.add_argument("--seed", type=int, default=None, help="seeds the warp, values and texture. Default: random")
    _head_args(h)
    h.add_argument("--warp", action=argparse.BooleanOptionalAction, default=True,
                   help="warp the head (--no-warp: same geometry, values and texture redrawn)")
    h.add_argument("--save-magnitude", action="store_true", help="also write the warped magnitude echoes")
    h.add_argument("--overwrite", action="store_true", help="write into a folder that already holds files")

    dl = sub.add_parser("download-shi", formatter_class=fmt,
                        help="download one Shi et al. 2022 subject from OSF (about 330 MB)")
    dl.add_argument("subject", type=int, choices=range(1, 9), metavar="N", help="subject number, 1-8")
    dl.add_argument("--out", default="shi", help="folder; writes <out>/raw/subjectN/1.mat and <out>/processed/SubjectN")

    v = sub.add_parser("values", formatter_class=fmt, help="write a values file to edit")
    v.add_argument("--example", default="shi-default", choices=["shi-default", "shi-example-asymmetry"],
                   help="which example to write")
    v.add_argument("-o", "--output", default="-", help="file to write (default: print)")

    g = sub.add_parser("grade", formatter_class=fmt, help="score a submission against an answer folder")
    g.add_argument("answers", help="answer folder")
    g.add_argument("submission", nargs="?", default=None, help="CSV/TSV with columns region, chi_ppm")
    g.add_argument("--chi-map", default=None, help="grade a χ map (NIfTI, ppm, task grid) with the hidden-truth "
                   "checks of qsm_forward.cases.grade_case (left-right differences, focal contrasts, slope)")
    g.add_argument("--tolerance", type=float, default=CONTRAST_TOLERANCE_PPM,
                   help="absolute part of a left-right contrast's pass threshold (ppm); applies to CSV and --chi-map grading")
    g.add_argument("--relative-tolerance", type=float, default=CONTRAST_TOLERANCE_REL,
                   help="relative part: a contrast passes if |error| <= tolerance + this x |true difference|")
    g.add_argument("--json", action="store_true", help="print the full result as JSON")
    return ap


def _head_args(p):
    p.add_argument("--texture", default="marques", choices=["marques", "chi"],
                   help="texture inside each tissue class: 'marques' follows the head's own R2* (Marques et al. "
                   "2021 model, coefficients fitted on the Shi subjects); 'chi' uses the subject's COSMOS χ")
    p.add_argument("--labels", default=None, help="label map of the subject on its grid (NIfTI), e.g. SynthSeg of the "
                   "first echo; needed for BIDS/NIfTI sources; for Shi subjects optional (default: white and grey matter "
                   "from the GRE itself, cruder)")
    p.add_argument("--label-mapping", default="synthseg", help="what the --labels values are: 'synthseg' "
                   "(FreeSurfer aseg ids) or a YAML/JSON file of label: class")


def _load_nii(path, dtype=np.float32):
    img = nib.load(path)
    return np.asarray(img.dataobj).astype(dtype), img


def _check_head_args(a):
    if a.labels is not None and not os.path.isfile(a.labels):
        raise InputError(f"--labels {a.labels}: no such file")
    from .heads import load_label_mapping
    load_label_mapping(a.label_mapping)


def main(argv=None):
    from .checks import run_cli
    return run_cli("qsm-forward-challenge", _main, argv)


def _main(argv=None):
    a = _parser().parse_args(argv)
    if a.cmd == "values":
        text = open(default_values_path(a.example)).read()
        if a.output == "-":
            sys.stdout.write(text)
        else:
            with open(a.output, "w") as fh:
                fh.write(text)
        return 0
    if a.cmd == "download-shi":
        from . import cases
        p = cases.download_shi(a.subject, a.out)
        print(f"--shi-raw {p['shi_raw']} --shi-processed {p['shi_processed']}")
        return 0
    if a.cmd == "case":
        from . import cases
        aug = a.augmentations
        if os.path.isfile(aug):
            import yaml
            aug = yaml.safe_load(open(aug))
        elif aug not in cases.PRESETS:
            raise InputError(f"--augmentations {aug!r} is neither a preset ({', '.join(sorted(cases.PRESETS))}) "
                             f"nor a file")
        check_acquisition(TEs=a.TEs, B0=a.B0, what="case")
        _check_head_args(a)
        kinds = [k for k, given in (("Shi", a.shi_raw or a.shi_processed), ("BIDS", a.bids),
                                    ("NIfTI", a.magnitude or a.phase)) if given]
        if len(kinds) != 1:
            raise InputError("give one source head: --shi-raw and --shi-processed, --bids and --bids-subject, or "
                             "--magnitude, --phase and --source-TEs (each BIDS/NIfTI source with --labels)"
                             + (f"; got {' and '.join(kinds)}" if kinds else ""))
        kw = dict(give_labels=a.with_labels, acq_TEs=a.TEs, acq_B0=a.B0, workers=a.workers, overwrite=a.overwrite,
                  warp=a.warp, texture=a.texture, noise_seed=a.noise_seed)
        if a.noise_sigma is not None:
            kw["noise_sigma"] = a.noise_sigma
        if kinds[0] == "Shi":
            if not (a.shi_raw and a.shi_processed):
                raise InputError("--shi-raw and --shi-processed go together")
            check_shi_paths(a.shi_raw, a.shi_processed)
            cases.make_case(a.out, a.seed, aug, shi_raw=a.shi_raw, shi_processed=a.shi_processed, labels=a.labels,
                            label_mapping=a.label_mapping, **kw)
            return 0
        from . import heads
        if a.labels is None:
            raise InputError(f"a {kinds[0]} source needs --labels (a label map on the GRE grid, e.g. SynthSeg from "
                             f"'qsmxt segment' of the first echo)")
        if a.mask is not None and not os.path.isfile(a.mask):
            raise InputError(f"--mask {a.mask}: no such file")
        if kinds[0] == "BIDS":
            if not a.bids_subject:
                raise InputError("--bids needs --bids-subject")
            src = heads.load_bids_head(a.bids, a.bids_subject, a.labels, mask=a.mask, label_mapping=a.label_mapping,
                                       session=a.bids_session, acq=a.bids_acq, run=a.bids_run)
        else:
            if not (a.magnitude and a.phase and a.source_TEs):
                raise InputError("a NIfTI source needs --magnitude, --phase and --source-TEs")
            mag = a.magnitude[0] if len(a.magnitude) == 1 else a.magnitude
            ph = a.phase[0] if len(a.phase) == 1 else a.phase
            src = heads.load_nifti_head(mag, a.source_TEs, a.labels, mask=a.mask, label_mapping=a.label_mapping,
                                        phase=ph, B0=a.source_B0, TR=a.source_TR, flip_angle=a.source_flip_angle)
        cases.make_case(a.out, a.seed, aug, source_head=src, **kw)
        return 0
    if a.cmd == "head":
        from . import heads
        check_shi_paths(a.shi_raw, a.shi_processed)
        _check_head_args(a)
        if nonempty(a.out) and not a.overwrite:
            raise InputError(f"{a.out} already holds files. Choose another folder, or use --overwrite.")
        seed = a.seed if a.seed is not None else int(np.random.SeedSequence().entropy % (2 ** 63))
        print("loading the subject")
        src = heads.load_shi_head(a.shi_raw, a.shi_processed, a.labels, a.label_mapping)
        print("making the head")
        head = heads.generate_head(src, seed, texture=a.texture, warp=a.warp)
        heads.save_head(head, a.out, save_magnitude=a.save_magnitude)
        print(f"head written to {a.out} (draws in head.json)")
        return 0
    if a.cmd == "grade" and a.chi_map:
        from . import cases
        res = cases.grade_case(a.answers, chi_map=a.chi_map,
                               submission=read_submission(a.submission) if a.submission else None,
                               tolerances={"contrast_abs_ppm": a.tolerance, "contrast_rel": a.relative_tolerance})
        print(json.dumps(res, indent=1) if a.json else cases.format_grade(res))
        return 0
    if a.cmd == "grade":
        if not a.submission:
            raise InputError("give a submission CSV or --chi-map")
        res = grade(a.answers, read_submission(a.submission), a.tolerance, a.relative_tolerance)
        if a.json:
            print(json.dumps(res, indent=1))
        else:
            if "regions" in res:
                r = res["regions"]
                print(f"regions graded: {res['n_regions_graded']} (missing {len(res['missing'])}); offset-free MAE "
                      f"{r['mae_ppm']:.4f} ppm, RMSE {r['rmse_ppm']:.4f}, r {r['pearson_r']}")
            for c in res["contrasts"]:
                got = "missing" if c["submitted_ppm"] is None else f"{c['submitted_ppm']:+.4f}  error {c['error_ppm']:+.4f}"
                print(f"  {c['contrast']:<14} true {c['true_ppm']:+.4f}  submitted {got}  "
                      f"{'PASS' if c['pass'] else 'FAIL'}{'  (edited)' if c['edited'] else ''}")
            print(f"edited contrasts passed: {res['edited_contrasts_passed']}; all contrasts: {res['all_contrasts_passed']}")
        return 0

    check_acquisition(TEs=a.TEs, B0=a.B0, voxel_size=a.voxel_size, what="make")
    if a.shi_raw or a.shi_processed:
        if not (a.shi_raw and a.shi_processed):
            raise InputError("--shi-raw and --shi-processed go together")
        s = load_shi_subject(a.shi_raw, a.shi_processed)
    else:
        need = ("chi", "magnitude", "mask", "regions", "region_names", "source_TEs")
        missing = [n for n in need if getattr(a, n) is None]
        if missing:
            raise InputError("give --shi-raw and --shi-processed, or all of: " + ", ".join("--" + n.replace("_", "-") for n in need))
        chi, img = _load_nii(a.chi)
        s = {"chi": chi, "magnitude": _load_nii(a.magnitude)[0], "mask": _load_nii(a.mask)[0] > 0,
             "regions": _load_nii(a.regions, np.int32)[0], "region_names": read_region_names(a.region_names),
             "TEs": a.source_TEs, "B0": a.source_B0, "B0_dir": [0.0, 0.0, 1.0], "TR": a.source_TR,
             "flip_angle": a.source_flip_angle, "voxel_size": [float(v) for v in img.header.get_zooms()[:3]],
             "affine": img.affine, "noise_sigma": None, "tissue_labels": None,
             "source": {"chi": os.path.abspath(a.chi), "magnitude": os.path.abspath(a.magnitude)}}
    values = load_values(a.values) if a.values else None
    make_challenge(
        s["chi"], s["magnitude"], s["mask"], s["regions"], s["region_names"], s["TEs"], s["voxel_size"],
        task_dir=a.task_dir or os.path.join(a.out, "task"), answer_dir=a.answer_dir or os.path.join(a.out, "answers"),
        values=values, seed=a.seed, B0=s["B0"], B0_dir=s["B0_dir"], TR=s["TR"], flip_angle=s["flip_angle"],
        affine=s["affine"], noise_sigma=a.noise_sigma if a.noise_sigma is not None else s["noise_sigma"],
        acq_voxel_size=a.voxel_size, acq_TEs=a.TEs, acq_B0=a.B0, upsample=a.upsample,
        tissue_labels=s["tissue_labels"], give_labels=a.with_labels, r2star_coupling=not a.no_r2star_coupling, halo_mm=a.halo_mm, workers=a.workers,
        keep_work=a.keep_work, source=s["source"], overwrite=True if a.overwrite else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
