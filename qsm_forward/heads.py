"""Warped heads: new χ truths with known anatomy, made from any multi-echo GRE head.

A hidden-truth case built on one of a few public heads can be learned: after a few cases a solver
(or an agent) knows the anatomy and the χ of every region. This module makes a new head from a
*source head* for every seed:

1. **Warp.** A random affine (rotation, scale, shear) and a smooth elastic displacement move every
   source map together: magnitude echoes, R2*, the brain mask, the tissue classes, the region labels
   and (if given) the χ map. The head stays in the same field of view and voxel grid.
2. **Tissue values.** Each tissue class gets a new mean χ, drawn around the source's class offsets
   from white matter (from its own χ map when it has one, otherwise from offsets measured on the
   8 Shi et al. 2022 subjects, :data:`TEXTURE_MODEL_FILE`). The ranges are :data:`RANGES`. Class
   edges are blended (partial volume).
3. **Texture.** Within each class:

   - ``"marques"`` (default): χ follows the head's own R2*, χ = χ_class + b_class (R2* - median
     R2*_class) [+ c_class (R1 - median R1_class)], the model of Marques et al. 2021 (MRM 86:526,
     the QSM challenge 2.0 head phantom). The coefficients b (and c) are fitted by
     :func:`fit_texture_model` on data with both χ and R2*; the defaults were fitted on the 8 Shi
     subjects (COSMOS χ and R2* from their own magnitude, see ``docs/challenges.md``). Near air
     and sinuses, R2* is raised by the dephasing of the macroscopic field gradient across the
     voxel rather than by tissue; there the R2* term is turned down with a weight from the head's
     own phase (:func:`r2star_trust`). Works for any multi-echo GRE source, with or without a χ map.
   - ``"chi"``: the within-class residual of a real χ map (the source χ minus its blended class
     means, warped with the head), with vessels (bright outliers) scaled separately. Needs a χ map.

4. Deep grey nuclei whose χ was redrawn get the R2* change that goes with it (ΔR2* = slope x Δχ,
   the slope of R2* against χ across nuclei), applied to the magnitude echoes, so χ and the
   magnitude decay stay consistent.

The result is a subject dict in the form :func:`qsm_forward.challenge.load_shi_subject` returns,
so :func:`qsm_forward.challenge.make_challenge` and :func:`qsm_forward.cases.make_case` simulate
it as they would the source (cleaned truth, head model outside the brain, upsampling, k-space crop,
noise), and region edits are applied after the redraw.

Source head (:class:`SourceHead`)
  required: multi-echo GRE magnitude (echoes last, at least 2 echoes; for R2* and the head model),
  echo times, field strength, a brain mask, and a label map with a mapping from its labels to
  :data:`CLASSES` (SynthSeg/FreeSurfer built in, ``label_mapping="synthseg"``).
  needed for the trust weighting: the multi-echo phase (or an unwrapped total field map in ppm).
  Without it the R2* term is used everywhere, so R2* raised near the sinuses becomes χ texture.
  optional: R1 (adds the R1 term when the texture model has R1 coefficients, fitted by
  :func:`fit_texture_model` from data with R1), a χ map (class offsets measured on the head
  itself, ``texture="chi"``, and fitting texture coefficients), and region labels with names
  (for region edits and grading; built from the label map for SynthSeg).

Adapters: :func:`load_shi_head` (Shi et al. 2022 as downloaded by ``download-shi``, optionally
with a SynthSeg label map; without one, :func:`gre_classes` splits the brain into white matter,
grey matter and CSF from R2* and the first echo) and :func:`load_nifti_head` (any dataset as
NIfTI files).

Caveats (see ``docs/challenges.md``): the ``marques`` texture has a recognisable style (a model
trained on such heads learned "built this way" rather than anatomy, in a QSM QC pilot); white
matter R2* depends on fibre orientation to B0 and χ much less, which the linear model does not
separate; the head stays in the source's field of view. Benchmarks should include some ``chi``
texture cases.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Optional, Union

import numpy as np
from scipy import ndimage as ndi

from .checks import InputError

GAMMA_BAR_HZ_PER_T_PPM = 42.576      # Hz per T per ppm (42.576 MHz/T x 1e-6)

# ---------------------------------------------------------------------------------------------
# tissue classes

CLASSES = ("wm", "cortex", "csf", "cb_wm", "cb_gm", "brainstem", "hippo_amyg", "ventral_dc", "thalamus",
           "accumbens", "caudate", "putamen", "pallidum", "red_nucleus", "sn_stn", "dentate", "unsegmented")
CLASS_ID = {n: i + 1 for i, n in enumerate(CLASSES)}
# groups for the value draws: white matter, grey matter, deep grey nuclei, CSF, other
GROUP = {"wm": "wm", "cb_wm": "wm", "brainstem": "wm", "cortex": "gm", "cb_gm": "gm", "hippo_amyg": "gm",
         "accumbens": "gm", "thalamus": "gm", "ventral_dc": "other", "unsegmented": "other", "csf": "csf",
         "caudate": "dgm", "pallidum": "dgm", "putamen": "dgm", "red_nucleus": "dgm", "dentate": "dgm",
         "sn_stn": "dgm"}
DGM = tuple(c for c in CLASSES if GROUP[c] == "dgm")
# class -> the head phantom's seg label (for per-tissue R1 in the simulation; see phantoms.T1_3T_BY_LABEL)
CLASS_TO_PHANTOM = {"caudate": 1, "pallidum": 2, "putamen": 3, "red_nucleus": 4, "dentate": 5, "sn_stn": 6,
                    "thalamus": 7, "wm": 8, "cb_wm": 8, "brainstem": 8, "ventral_dc": 8, "cortex": 9, "cb_gm": 9,
                    "hippo_amyg": 9, "accumbens": 9, "csf": 10, "unsegmented": 17}

# Built-in label mappings: label id -> class name.
# SynthSeg / FreeSurfer aseg (SynthSeg 2.0 labels; aseg extras: choroid plexus, WM hypointensities,
# optic chiasm, corpus callosum)
SYNTHSEG = {2: "wm", 41: "wm", 77: "wm", 85: "wm", 251: "wm", 252: "wm", 253: "wm", 254: "wm", 255: "wm",
            3: "cortex", 42: "cortex",
            4: "csf", 5: "csf", 14: "csf", 15: "csf", 24: "csf", 43: "csf", 44: "csf", 31: "csf", 63: "csf",
            7: "cb_wm", 46: "cb_wm", 8: "cb_gm", 47: "cb_gm", 16: "brainstem",
            17: "hippo_amyg", 53: "hippo_amyg", 18: "hippo_amyg", 54: "hippo_amyg",
            28: "ventral_dc", 60: "ventral_dc", 10: "thalamus", 49: "thalamus", 26: "accumbens", 58: "accumbens",
            11: "caudate", 50: "caudate", 12: "putamen", 51: "putamen", 13: "pallidum", 52: "pallidum"}
# Shi et al. 2022 χ atlas (challenge.SHI_ATLAS ids)
SHI_ATLAS_CLASSES = {1: "putamen", 2: "putamen", 3: "caudate", 4: "caudate", 5: "accumbens", 6: "accumbens",
                     7: "pallidum", 8: "pallidum", 9: "pallidum", 10: "pallidum", 13: "sn_stn", 14: "sn_stn",
                     17: "red_nucleus", 18: "red_nucleus", 19: "sn_stn", 20: "sn_stn", 21: "thalamus",
                     22: "thalamus", 23: "thalamus", 24: "thalamus", 25: "thalamus", 26: "thalamus",
                     27: "thalamus", 28: "thalamus", 29: "thalamus", 30: "thalamus", 31: "thalamus",
                     32: "thalamus", 33: "dentate", 34: "dentate"}
# region name (without _L/_R) -> class: the Shi atlas abbreviations and SYNTHSEG_REGIONS below
REGION_NAME_CLASSES = {"PU": "putamen", "CN": "caudate", "NAC": "accumbens", "VeP": "pallidum", "GP": "pallidum",
                       "SN": "sn_stn", "STN": "sn_stn", "RN": "red_nucleus", "DN": "dentate", "HN": "thalamus",
                       "AN": "thalamus", "MN": "thalamus", "IML": "thalamus", "LN": "thalamus", "Pul": "thalamus",
                       "TH": "thalamus", "HC": "hippo_amyg", "AM": "hippo_amyg", "VDC": "ventral_dc"}
LABEL_MAPPINGS = {"synthseg": SYNTHSEG, "freesurfer": SYNTHSEG, "shi-atlas": SHI_ATLAS_CLASSES}
# region names for edits and grading when the regions come from a SynthSeg/FreeSurfer label map
SYNTHSEG_REGIONS = {
    11: ("CN_L", "caudate, left"), 50: ("CN_R", "caudate, right"),
    12: ("PU_L", "putamen, left"), 51: ("PU_R", "putamen, right"),
    13: ("GP_L", "pallidum, left"), 52: ("GP_R", "pallidum, right"),
    10: ("TH_L", "thalamus, left"), 49: ("TH_R", "thalamus, right"),
    26: ("NAC_L", "accumbens, left"), 58: ("NAC_R", "accumbens, right"),
    17: ("HC_L", "hippocampus, left"), 53: ("HC_R", "hippocampus, right"),
    18: ("AM_L", "amygdala, left"), 54: ("AM_R", "amygdala, right"),
    28: ("VDC_L", "ventral diencephalon, left"), 60: ("VDC_R", "ventral diencephalon, right"),
}

TEXTURE_MODEL_FILE = os.path.join(os.path.dirname(__file__), "head_data", "texture-model-shi-3T.json")

# Draw ranges. (kind, a, b): uniform [a, b], loguniform [a, b], normal (mean a, SD b).
RANGES = {
    # warp
    "rotation_deg": ("uniform", -6.0, 6.0),          # per axis
    "scale": ("loguniform", 0.92, 1.08),             # per axis
    "shear": ("uniform", -0.03, 0.03),               # per off-diagonal pair
    "elastic_sd_mm": ("uniform", 0.0, 2.5),          # SD of the control-point displacements
    # tissue values: offset from WM = centre offset x global x group factor x class jitter + small shift
    "global_contrast": ("loguniform", 0.7, 1.4),
    "gm_wm": ("loguniform", 0.5, 2.0),               # grey matter classes (cortex, cerebellar GM, thalamus, ...)
    "dgm_iron": ("loguniform", 0.5, 1.8),            # deep grey nuclei together (age, iron)
    "dgm_nucleus_jitter": ("loguniform", 0.8, 1.25), # each nucleus on top
    "csf": ("uniform", 0.5, 1.5),
    "class_jitter": ("loguniform", 0.85, 1.18),
    "class_shift_ppm": ("normal", 0.0, 0.002),
    # texture amplitudes
    "texture_amp": ("uniform", 0.7, 1.3),            # marques: the R2* (R1) term; chi: the non-vessel residual
    "vessel_amp": ("uniform", 0.5, 1.5),             # chi: vessels
}
DGM_TOTAL = (0.3, 1.8)              # clip of the product of the deep grey multipliers
ELASTIC_SPACING_MM = 24.0
PV_SIGMA_VOX = 0.5                  # partial-volume blend of the class values (Gaussian SD, voxels)
TRUST_MAX_BIAS_PER_S = 4.0          # at 3 T: R2* bias from field gradients at which the R2* term is off
VESSEL_SD = 4.0                     # chi texture: residual above this many robust SDs (outside nuclei) = vessel


def _draw(rng, spec):
    kind, a, b = spec
    if kind == "uniform":
        return float(rng.uniform(a, b))
    if kind == "loguniform":
        return float(math.exp(rng.uniform(math.log(a), math.log(b))))
    if kind == "normal":
        return float(rng.normal(a, b))
    raise ValueError(f"unknown distribution {kind!r}")


def _ranges(overrides=None) -> dict:
    r = dict(RANGES)
    for k, v in (overrides or {}).items():
        if k not in RANGES:
            raise InputError(f"unknown head range {k!r}; known: {', '.join(sorted(RANGES))}")
        if isinstance(v, (int, float)):
            v = ("uniform", float(v), float(v))
        v = tuple(v)
        if len(v) == 2:
            v = (RANGES[k][0],) + v
        r[k] = (str(v[0]), float(v[1]), float(v[2]))
    return r


def load_label_mapping(spec: Union[str, dict]) -> dict:
    """A label mapping (label id -> class name in :data:`CLASSES`) from a built-in name
    (``synthseg``, ``freesurfer``, ``shi-atlas``), a dict, or a YAML/JSON file with ``id: class``
    entries. A class name ``null`` (or ``none``) leaves that label out of the brain classes."""
    if isinstance(spec, str):
        if spec in LABEL_MAPPINGS:
            return dict(LABEL_MAPPINGS[spec])
        if not os.path.isfile(spec):
            raise InputError(f"label mapping {spec!r} is neither a built-in ({', '.join(sorted(LABEL_MAPPINGS))}) "
                             f"nor a file")
        import yaml
        with open(spec) as fh:
            spec = yaml.safe_load(fh) or {}
        spec = spec.get("labels", spec)
    out = {}
    for k, v in dict(spec).items():
        try:
            k = int(k)
        except (TypeError, ValueError):
            raise InputError(f"label mapping: {k!r} is not an integer label") from None
        if v is None or str(v).lower() == "none":
            continue
        if v not in CLASS_ID:
            raise InputError(f"label mapping: label {k} -> {v!r} is not a class; classes: {', '.join(CLASSES)}")
        out[k] = v
    return out


def tissue_classes(labels: np.ndarray, mapping: Union[str, dict], mask: Optional[np.ndarray] = None,
                   overlay: Optional[np.ndarray] = None, overlay_mapping: Union[str, dict, None] = None,
                   overlay_replaces=("caudate", "putamen", "pallidum", "accumbens")) -> np.ndarray:
    """Class map (values :data:`CLASS_ID`, 0 outside the brain) from a label map and a mapping.

    ``overlay`` (e.g. a χ atlas with nuclei SynthSeg lacks) is laid on top with its own mapping.
    Voxels the base map gives a class in ``overlay_replaces`` but the overlay does not cover take
    the nearest other class, so the overlay's nuclei outlines win. Brain voxels (``mask``) without a
    class become ``unsegmented``; voxels outside ``mask`` are 0."""
    mp = load_label_mapping(mapping)
    lab = np.asarray(labels).astype(np.int64)
    lut = np.zeros(max(int(lab.max()) if lab.size else 0, max(mp, default=0)) + 1, np.int16)
    for k, v in mp.items():
        if k >= 0:
            lut[k] = CLASS_ID[v]
    cls = lut[np.clip(lab, 0, None)]
    if overlay is not None:
        om = load_label_mapping(overlay_mapping if overlay_mapping is not None else "shi-atlas")
        ov = np.asarray(overlay).astype(np.int64)
        olut = np.zeros(max(int(ov.max()), max(om, default=0)) + 1, np.int16)
        for k, v in om.items():
            olut[k] = CLASS_ID[v]
        ocls = olut[np.clip(ov, 0, None)]
        rep = np.isin(cls, [CLASS_ID[c] for c in overlay_replaces]) & (ocls == 0)
        if rep.any():
            keep = (cls > 0) & ~np.isin(cls, [CLASS_ID[c] for c in overlay_replaces])
            if keep.any():
                _, ind = ndi.distance_transform_edt(~keep, return_indices=True)
                cls[rep] = cls[tuple(i[rep] for i in ind)]
            else:
                cls[rep] = 0
        cls[ocls > 0] = ocls[ocls > 0]
    if mask is not None:
        mask = np.asarray(mask, bool)
        cls[mask & (cls == 0)] = CLASS_ID["unsegmented"]
        cls[~mask] = 0
    return cls.astype(np.int16)


def gre_classes(s0: np.ndarray, r2star: np.ndarray, mask: np.ndarray, voxel_size, B0: float = 3.0,
                keep: Optional[np.ndarray] = None) -> np.ndarray:
    """A coarse white matter / grey matter / CSF split of the brain from the GRE itself, for heads
    without a label map. ``s0`` and ``r2star`` from :func:`qsm_forward.phantoms.fit_r2star`; both are
    high-passed (20 mm Gaussian: S0 divided, R2* subtracted) to remove receive bias and slow
    field-gradient trends. CSF: S0 below 0.75 of its surroundings or R2* below 6 s⁻¹ (at 3 T, scaled
    with B0). The rest: two-class k-means on robust z-scores of S0 and (half-weighted) R2*; the class
    with the brighter S0 is white matter (spoiled GRE with T1 weighting), then a 3x3x3 majority vote.
    Voxels where ``keep`` is non-zero keep that class (e.g. atlas nuclei).

    On the 8 Shi subjects against SynthSeg, 92-95 % of white matter, 57-65 % of cortex and 60-84 % of
    CSF voxels get the same class; much cruder than a real segmentation, and it assumes the first echo
    is T1-weighted (white matter brighter than grey)."""
    mask = np.asarray(mask, bool)
    vox = np.asarray(voxel_size, float)[:3]
    sig = 20.0 / vox
    w = ndi.gaussian_filter(mask.astype(np.float32), sig)
    low = lambda x: ndi.gaussian_filter(np.where(mask, x, 0).astype(np.float32), sig) / np.maximum(w, 1e-3)
    s0 = np.asarray(s0, np.float32)
    r2 = np.asarray(r2star, np.float32)
    a = s0 / np.maximum(low(s0), 1e-6)
    b = r2 - low(r2)
    csf = mask & ((a < 0.75) | (r2 < 6.0 * float(B0) / 3.0))
    tissue = mask & ~csf
    if keep is not None:
        tissue &= np.asarray(keep) == 0
    out = np.zeros(mask.shape, np.int16)
    if tissue.sum() > 10:
        rz = lambda x: (x - np.median(x)) / max(1.4826 * float(np.median(np.abs(x - np.median(x)))), 1e-9)
        X = np.clip(np.stack([rz(a[tissue]), 0.5 * rz(b[tissue])], 1), -3, 3)
        c = np.percentile(X, [30, 70], axis=0)
        for _ in range(30):
            lab = ((X[:, None] - c[None]) ** 2).sum(-1).argmin(1)
            c = np.array([X[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(2)])
        bright = int(np.argmax(c[:, 0]))
        out[tissue] = np.where(lab == bright, CLASS_ID["wm"], CLASS_ID["cortex"])
        fw = ndi.uniform_filter((out == CLASS_ID["wm"]).astype(np.float32), 3)
        fg = ndi.uniform_filter((out == CLASS_ID["cortex"]).astype(np.float32), 3)
        out[tissue] = np.where(fw[tissue] >= fg[tissue], CLASS_ID["wm"], CLASS_ID["cortex"])
    out[csf] = CLASS_ID["csf"]
    if keep is not None:
        k = np.asarray(keep)
        out[k > 0] = k[k > 0]
    out[~mask] = 0
    out[mask & (out == 0)] = CLASS_ID["unsegmented"]
    return out


# ---------------------------------------------------------------------------------------------
# field gradients and the R2* trust weight


def field_gradient(voxel_size, TEs: Optional[list] = None, B0: Optional[float] = None,
                   phase: Optional[np.ndarray] = None, magnitude: Optional[np.ndarray] = None,
                   field_ppm: Optional[np.ndarray] = None, echoes=(0, 1)) -> np.ndarray:
    """|∂f/∂x_a| per axis (ppm/mm, shape (3,) + grid) of the total field.

    From an unwrapped ``field_ppm`` by finite differences, or from the multi-echo ``phase``
    (radians, echoes last) without unwrapping: the phase difference of two echoes as a complex
    product d = z2 conj(z1), then the angle of d(x+1) conj(d(x)) (summed with the backward
    difference and over a 3-voxel box), divided by 2π γ̄ B0 ΔTE Δx. Valid while the field changes by
    less than half a cycle of ΔTE per voxel. ``magnitude`` weights the products (default 1)."""
    vox = np.asarray(voxel_size, float)[:3]
    out = []
    if field_ppm is not None:
        f = np.asarray(field_ppm, np.float32)
        for a in range(3):
            out.append(np.abs(np.gradient(f, axis=a)) / vox[a])
        return np.stack(out).astype(np.float32)
    if phase is None or TEs is None or B0 is None:
        raise ValueError("field_gradient needs field_ppm, or phase with TEs and B0")
    i, j = echoes
    p = np.asarray(phase)
    m1 = 1.0 if magnitude is None else np.asarray(magnitude[..., i], np.float32)
    m2 = 1.0 if magnitude is None else np.asarray(magnitude[..., j], np.float32)
    d = (m2 * np.exp(1j * p[..., j].astype(np.float32))) * np.conj(m1 * np.exp(1j * p[..., i].astype(np.float32)))
    d = d.astype(np.complex64)
    dte = float(TEs[j]) - float(TEs[i])
    for a in range(3):
        f = np.moveaxis(d, a, 0)
        prod = f[1:] * np.conj(f[:-1])
        s = np.zeros(f.shape, np.complex64)
        s[1:] += prod
        s[:-1] += prod
        s = np.moveaxis(s, 0, a)
        s = ndi.uniform_filter(s.real, 3) + 1j * ndi.uniform_filter(s.imag, 3)
        g = np.abs(np.angle(s)) / (2 * np.pi * GAMMA_BAR_HZ_PER_T_PPM * float(B0) * dte * vox[a])
        out.append(g.astype(np.float32))
    return np.stack(out)


def r2star_trust(gradient: np.ndarray, voxel_size, TEs, B0: float, max_bias_per_s: Optional[float] = None) -> np.ndarray:
    """Weight in [0, 1] of the R2* term of the texture: 1 where R2* reflects tissue, 0 where the
    dephasing of a field gradient across the voxel adds more than ``max_bias_per_s`` to R2*
    (default :data:`TRUST_MAX_BIAS_PER_S` at 3 T, scaled with B0).

    A linear field gradient G across a voxel of width Δ gives the signal a factor sinc(φ/2),
    φ = 2π γ̄ B0 G Δ TE (Yablonskiy, MRM 1998 39:417), so at the last echo the apparent extra R2* is
    about -ln(sinc(φ/2)) / TE, summed over the three axes; the weight falls linearly from 1 (no bias)
    to 0 (``max_bias_per_s``)."""
    vox = np.asarray(voxel_size, float)[:3]
    te = float(np.max(TEs))
    mb = (TRUST_MAX_BIAS_PER_S * float(B0) / 3.0) if max_bias_per_s is None else float(max_bias_per_s)
    bias = np.zeros(gradient.shape[1:], np.float32)
    for a in range(3):
        half = np.minimum(np.pi * GAMMA_BAR_HZ_PER_T_PPM * float(B0) * gradient[a] * vox[a] * te, 0.95 * np.pi)
        sinc = np.where(half > 1e-6, np.sin(half) / np.maximum(half, 1e-6), 1.0)
        bias += -np.log(np.maximum(sinc, 1e-3)) / te
    return np.clip(1.0 - bias / mb, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------------------------
# the texture model: fitting


def _huber(X, y, n_iter=20, k=1.345):
    """Huber regression by iteratively reweighted least squares (scale: MAD of the residuals)."""
    w = np.ones(len(y))
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    for _ in range(n_iter):
        r = y - X @ beta
        s = 1.4826 * np.median(np.abs(r - np.median(r))) or 1e-12
        u = np.abs(r) / (k * s)
        w = np.where(u <= 1, 1.0, 1.0 / np.maximum(u, 1e-12))
        sw = np.sqrt(w)
        nb = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
        if np.allclose(nb, beta, rtol=1e-6, atol=1e-12):
            beta = nb
            break
        beta = nb
    return beta


def fit_texture_model(chi: np.ndarray, r2star: np.ndarray, classes: np.ndarray, mask: np.ndarray,
                      trust: Optional[np.ndarray] = None, r1: Optional[np.ndarray] = None, voxel_size=(1, 1, 1),
                      erode_mm: float = 1.0, min_trust: float = 0.9, min_voxels: int = 200,
                      max_voxels: int = 200_000, seed: int = 0) -> dict:
    """Fit χ = a + b (R2* - median) [+ c (R1 - median)] within each tissue class (Huber regression).

    Voxels: the class eroded by ``erode_mm`` (no partial volume with the next class), inside
    ``mask``, with ``trust`` >= ``min_trust`` (R2* not raised by field gradients); at most
    ``max_voxels`` per class (random subset, ``seed``). Classes with fewer than ``min_voxels``
    are left out. Returns ``{class: {...}}`` with the slope ``b`` (ppm per s⁻¹), ``c`` (ppm per s⁻¹ of
    R1, with ``r1``), the class median R2*, the class mean χ, Pearson r and R² of the fit, and n."""
    vox = np.asarray(voxel_size, float)[:3]
    mask = np.asarray(mask, bool)
    rng = np.random.default_rng(seed)
    out = {}
    for name in CLASSES:
        k = CLASS_ID[name]
        m = (classes == k) & mask
        if m.sum() < min_voxels:
            continue
        if erode_mm > 0:
            m = ndi.distance_transform_edt(m, sampling=vox) > erode_mm
        if trust is not None:
            m &= trust >= min_trust
        m &= np.isfinite(chi) & np.isfinite(r2star)
        n = int(m.sum())
        if n < min_voxels:
            continue
        idx = np.flatnonzero(m)
        if n > max_voxels:
            idx = np.sort(rng.choice(idx, max_voxels, replace=False))
        y = np.asarray(chi).ravel()[idx].astype(np.float64)
        x2 = np.asarray(r2star).ravel()[idx].astype(np.float64)
        med2 = float(np.median(x2))
        cols = [np.ones_like(y), x2 - med2]
        med1 = None
        if r1 is not None:
            x1 = np.asarray(r1).ravel()[idx].astype(np.float64)
            med1 = float(np.median(x1))
            cols.append(x1 - med1)
        X = np.stack(cols, 1)
        beta = _huber(X, y)
        pred = X @ beta
        ss = float(((y - y.mean()) ** 2).sum()) or 1e-30
        rec = {"b_ppm_per_r2star": round(float(beta[1]), 6), "intercept_ppm": round(float(beta[0]), 5),
               "r2star_median": round(med2, 3), "chi_mean_ppm": round(float(y.mean()), 5),
               "pearson_r": round(float(np.corrcoef(x2, y)[0, 1]), 4),
               "r_squared": round(1.0 - float(((y - pred) ** 2).sum()) / ss, 4),
               "resid_sd_ppm": round(float(np.std(y - pred)), 5), "n": n}
        if r1 is not None:
            rec["c_ppm_per_r1"] = round(float(beta[2]), 6)
            rec["r1_median"] = round(med1, 4)
        out[name] = rec
    return out


def class_means(chi: np.ndarray, classes: np.ndarray, mask: np.ndarray) -> dict:
    """Mean χ of each class present (``{class: ppm}``)."""
    sel = np.asarray(mask, bool) & (classes > 0)
    s = np.bincount(classes[sel], np.asarray(chi)[sel], len(CLASSES) + 1)
    c = np.bincount(classes[sel], None, len(CLASSES) + 1)
    return {n: float(s[CLASS_ID[n]] / c[CLASS_ID[n]]) for n in CLASSES if c[CLASS_ID[n]] > 0}


def load_texture_model(path: Optional[str] = None) -> dict:
    """The texture model file (default :data:`TEXTURE_MODEL_FILE`): pooled per-class R2* slopes, class
    offsets from WM and the nuclei R2*-χ slope, with the field strength they refer to."""
    with open(path or TEXTURE_MODEL_FILE) as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------------------------
# warp


def _rot(ax, deg):
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    R = np.eye(3)
    i, j = [k for k in range(3) if k != ax]
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return R


def draw_warp(rng, ranges=None) -> dict:
    """Draw the warp parameters: rotations (degrees, about each array axis), scales, shears and the
    elastic SD; ``A = R S Sh`` acts on millimetre coordinates about the brain centre."""
    r = _ranges(ranges)
    rot = [_draw(rng, r["rotation_deg"]) for _ in range(3)]
    sc = [_draw(rng, r["scale"]) for _ in range(3)]
    sh = [_draw(rng, r["shear"]) for _ in range(3)]
    el = _draw(rng, r["elastic_sd_mm"])
    R = _rot(0, rot[0]) @ _rot(1, rot[1]) @ _rot(2, rot[2])
    Sh = np.eye(3)
    for v, (i, j) in zip(sh, ((0, 1), (0, 2), (1, 2))):
        Sh[i, j] = v
    A = R @ np.diag(sc) @ Sh
    return {"rotation_deg": rot, "scale": sc, "shear": sh, "elastic_sd_mm": el, "A": A}


def elastic_field(rng, shape, voxel_size, sd_mm, spacing_mm=ELASTIC_SPACING_MM):
    """Smooth displacement (mm, one array per axis): Gaussian control-point displacements every
    ``spacing_mm``, cubic-spline upsampled to the grid."""
    vox = np.asarray(voxel_size, float)[:3]
    cs = [max(int(math.ceil(n * v / spacing_mm)) + 1, 2) for n, v in zip(shape, vox)]
    out = []
    for _ in range(3):
        c = rng.normal(0, sd_mm, cs).astype(np.float32)
        z = ndi.zoom(c, [n / m for n, m in zip(shape, cs)], order=3, mode="nearest", grid_mode=True)
        out.append(z[: shape[0], : shape[1], : shape[2]].astype(np.float32))
    return out


def warp_coords(shape, voxel_size, A, centre_mm, disp=None) -> np.ndarray:
    """Source voxel coordinates (3, *shape) of every output voxel: q = c + A⁻¹ (p - c) + disp(p), in mm."""
    vox = np.asarray(voxel_size, float)[:3]
    Ai = np.linalg.inv(np.asarray(A, float)).astype(np.float32)
    g = [(np.arange(n, dtype=np.float32) * np.float32(v) - np.float32(c)) for n, v, c in zip(shape, vox, centre_mm)]
    co = np.empty((3,) + tuple(shape), np.float32)
    for i in range(3):
        v = (Ai[i, 0] * g[0][:, None, None] + Ai[i, 1] * g[1][None, :, None] + Ai[i, 2] * g[2][None, None, :]
             + np.float32(centre_mm[i]))
        if disp is not None:
            v = v + disp[i]
        co[i] = v / np.float32(vox[i])
    return co


def _jacobian_min(A, disp, voxel_size, step=4):
    vox = np.asarray(voxel_size, float)[:3]
    Ai = np.linalg.inv(A)
    sl = (slice(None, None, step),) * 3
    J = np.zeros((3, 3) + disp[0][sl].shape, np.float32)
    for i in range(3):
        gr = np.gradient(disp[i], *vox)
        for j in range(3):
            J[i, j] = Ai[i, j] + gr[j][sl]
    return float(np.linalg.det(np.moveaxis(J, (0, 1), (-2, -1))).min())


def warp_array(a: np.ndarray, coords: np.ndarray, order: int = 1, cval: float = 0.0) -> np.ndarray:
    """``a`` sampled at ``coords`` (nearest for order 0, linear 1, cubic 3), ``cval`` outside."""
    if order == 0:
        return ndi.map_coordinates(np.asarray(a), coords, order=0, mode="constant", cval=cval)
    return ndi.map_coordinates(np.asarray(a, np.float32), coords, order=order, mode="constant", cval=cval,
                               prefilter=order > 1).astype(np.float32)


# ---------------------------------------------------------------------------------------------
# values and texture


def blend(classes: np.ndarray, values: np.ndarray, mask: np.ndarray, sigma_vox: float = PV_SIGMA_VOX) -> np.ndarray:
    """Per-class values (``values[class id]``) blended at class edges: a Gaussian of the piecewise
    image normalised within ``mask`` (partial volume)."""
    pw = np.where(mask, np.asarray(values, np.float32)[classes], 0).astype(np.float32)
    if sigma_vox <= 0:
        return pw
    num = ndi.gaussian_filter(pw, sigma_vox)
    den = ndi.gaussian_filter(np.asarray(mask, np.float32), sigma_vox)
    return np.where(mask, num / np.maximum(den, 1e-3), 0).astype(np.float32)


def draw_class_values(rng, centres: dict, ranges=None) -> tuple:
    """New class offsets from white matter: ``centre x global x group factor x jitter + shift``
    (deep grey multipliers clipped to :data:`DGM_TOTAL`). ``centres`` maps class -> offset from WM
    (ppm). Returns ({class: offset}, {draw: value})."""
    r = _ranges(ranges)
    g = _draw(rng, r["global_contrast"])
    k = {"wm": 1.0, "gm": _draw(rng, r["gm_wm"]), "dgm": _draw(rng, r["dgm_iron"]), "csf": _draw(rng, r["csf"]),
         "other": 1.0}
    offs = {}
    for name in CLASSES:
        if name == "wm":
            offs[name] = 0.0
            continue
        j = _draw(rng, r["class_jitter"])
        if GROUP[name] == "dgm":
            j *= _draw(rng, r["dgm_nucleus_jitter"])
        mult = g * k[GROUP[name]] * j
        if GROUP[name] == "dgm":
            mult = float(np.clip(mult, *DGM_TOTAL))
        offs[name] = float(mult * centres.get(name, 0.0) + _draw(rng, r["class_shift_ppm"]))
    return offs, {"global_contrast": g, "group_factor": k}


def marques_texture(classes: np.ndarray, r2star: np.ndarray, coefficients: dict, trust: Optional[np.ndarray] = None,
                    r1: Optional[np.ndarray] = None, amp: float = 1.0, cap_ppm: float = 0.3) -> np.ndarray:
    """Within-class χ modulation b (R2* - median R2*) w [+ c (R1 - median R1)], per class, with
    ``coefficients[class]["b_ppm_per_r2star"]`` (and ``"c_ppm_per_r1"``), ``w`` the trust weight
    (1 if None). Medians are taken over the class's trusted voxels. The result is scaled by ``amp``
    and clipped to ±``cap_ppm`` (an R2* fit outlier should not become a large χ source)."""
    out = np.zeros(classes.shape, np.float32)
    r2 = np.asarray(r2star, np.float32)
    for name, co in coefficients.items():
        if name not in CLASS_ID:
            continue
        m = classes == CLASS_ID[name]
        if not m.any():
            continue
        t = None if trust is None else trust[m]
        ref = r2[m] if t is None or (t > 0.5).sum() < 20 else r2[m][t > 0.5]
        mod = float(co.get("b_ppm_per_r2star", 0.0)) * (r2[m] - float(np.median(ref)))
        if t is not None:
            mod = mod * t
        c = co.get("c_ppm_per_r1")
        if r1 is not None and c is not None:
            v = np.asarray(r1, np.float32)[m]
            mod = mod + float(c) * (v - float(np.median(v)))
        out[m] = mod
    return np.clip(amp * out, -cap_ppm, cap_ppm).astype(np.float32)


def chi_residual(chi: np.ndarray, classes: np.ndarray, mask: np.ndarray, sigma_vox: float = PV_SIGMA_VOX):
    """The within-class residual of a χ map (χ minus its blended class means) and a vessel weight
    (bright residual outliers, more than :data:`VESSEL_SD` robust SDs, outside the deep grey nuclei,
    softened by 0.5 voxel). Returns (residual, vessel weight, robust SD)."""
    mask = np.asarray(mask, bool)
    mu = np.zeros(len(CLASSES) + 1, np.float32)
    for n, v in class_means(chi, classes, mask).items():
        mu[CLASS_ID[n]] = v
    res = np.where(mask, chi - blend(classes, mu, mask, sigma_vox), 0).astype(np.float32)
    v = res[mask]
    sd = float(1.4826 * np.median(np.abs(v - np.median(v)))) if v.size else 0.0
    dgm = np.isin(classes, [CLASS_ID[c] for c in DGM])
    ves = mask & ~dgm & (res > VESSEL_SD * sd)
    w = np.clip(ndi.gaussian_filter(ves.astype(np.float32), 0.5) * 2.0, 0, 1) * mask
    return res, w.astype(np.float32), sd


# ---------------------------------------------------------------------------------------------
# source heads


@dataclass
class SourceHead:
    """A head to make warped heads from. See the module docstring for what each input enables.

    Arrays share one grid (``voxel_size`` mm, ``affine``). ``magnitude`` and ``phase`` have echoes
    last; ``phase`` in radians (any offset or sign; only differences between neighbours are used).
    ``labels`` with ``label_mapping`` (built-in name, dict or file; see :func:`load_label_mapping`)
    give the tissue classes, or give ``classes`` directly (values :data:`CLASS_ID`). ``regions`` with
    ``region_names`` ({label: (name, description)}) are the regions cases edit and grade."""
    magnitude: np.ndarray
    TEs: list
    mask: np.ndarray
    voxel_size: list
    B0: float = 3.0
    labels: Optional[np.ndarray] = None
    label_mapping: Union[str, dict, None] = "synthseg"
    classes: Optional[np.ndarray] = None
    phase: Optional[np.ndarray] = None
    field_ppm: Optional[np.ndarray] = None
    chi: Optional[np.ndarray] = None
    r1: Optional[np.ndarray] = None
    regions: Optional[np.ndarray] = None
    region_names: Optional[dict] = None
    affine: Optional[np.ndarray] = None
    B0_dir: list = field(default_factory=lambda: [0.0, 0.0, 1.0])
    TR: float = 0.035
    flip_angle: float = 15.0
    noise_sigma: Optional[float] = None
    source: dict = field(default_factory=dict)

    def __post_init__(self):
        mag = np.asarray(self.magnitude)
        if mag.ndim != 4 or mag.shape[-1] < 2:
            raise InputError(f"a source head needs multi-echo magnitude (4-D, at least 2 echoes last); got {mag.shape}")
        if len(self.TEs) != mag.shape[-1]:
            raise InputError(f"{len(self.TEs)} echo times for {mag.shape[-1]} magnitude echoes")
        g = mag.shape[:3]
        for name in ("mask", "labels", "classes", "chi", "r1", "regions", "field_ppm"):
            a = getattr(self, name)
            if a is not None and not isinstance(a, str) and np.asarray(a).shape[:3] != g:
                raise InputError(f"source head: {name} has shape {np.asarray(a).shape}, magnitude {g}")
        if self.phase is not None and np.asarray(self.phase).shape != mag.shape:
            raise InputError(f"source head: phase {np.asarray(self.phase).shape} and magnitude {mag.shape} differ")
        if self.labels is None and self.classes is None:
            raise InputError("a source head needs a label map (labels + label_mapping) or a class map")

    def as_subject(self) -> dict:
        """The source as a subject dict for :func:`qsm_forward.challenge.make_challenge` (its own χ
        as the truth; needs ``chi``)."""
        if self.chi is None:
            raise InputError("this source head has no χ map to simulate as it is; make a warped head from it")
        tl = None
        if self.classes is not None and not isinstance(self.classes, str):
            tl = np.zeros(np.asarray(self.mask).shape, np.int16)
            for n in CLASSES:
                tl[self.classes == CLASS_ID[n]] = CLASS_TO_PHANTOM[n] if n != "unsegmented" else 0
        return {"chi": self.chi, "magnitude": self.magnitude, "mask": self.mask,
                "regions": self.regions if self.regions is not None else np.zeros(np.asarray(self.mask).shape, np.int32),
                "region_names": dict(self.region_names or {}), "TEs": list(self.TEs), "B0": self.B0,
                "B0_dir": list(self.B0_dir), "TR": self.TR, "flip_angle": self.flip_angle,
                "voxel_size": list(self.voxel_size), "affine": self.affine, "noise_sigma": self.noise_sigma,
                "tissue_labels": tl, "source": dict(self.source)}

    @classmethod
    def from_subject(cls, subject: dict, labels: Optional[np.ndarray] = None,
                     label_mapping: Union[str, dict, None] = "synthseg") -> "SourceHead":
        """From a subject dict (:func:`qsm_forward.challenge.load_shi_subject` form; ``phase`` and
        ``classes`` keys are used if present). Without ``labels`` or ``classes``, the classes come
        from :func:`gre_classes`, with the subject's regions as nuclei where the mapping knows them."""
        s = subject
        kw = dict(magnitude=s["magnitude"], TEs=list(s["TEs"]), mask=s["mask"], voxel_size=list(s["voxel_size"]),
                  B0=float(s["B0"]), phase=s.get("phase"), field_ppm=s.get("field_ppm"), chi=s.get("chi"),
                  r1=s.get("r1"), regions=s.get("regions"), region_names=s.get("region_names"),
                  affine=s.get("affine"), B0_dir=list(s.get("B0_dir") or [0.0, 0.0, 1.0]), TR=float(s.get("TR", 0.035)),
                  flip_angle=float(s.get("flip_angle", 15.0)), noise_sigma=s.get("noise_sigma"),
                  source=dict(s.get("source") or {}), classes=s.get("classes"))
        if labels is not None:
            kw.update(labels=labels, label_mapping=label_mapping)
        elif kw["classes"] is None:
            kw["classes"] = "gre"           # resolved in generate_head (needs R2*)
        return cls(**kw)


def region_class_mapping(region_names: dict) -> dict:
    """Label mapping for a region map from its names (``PU_L`` -> putamen, see
    :data:`REGION_NAME_CLASSES`); regions with other names are left out."""
    out = {}
    for k, (name, _) in (region_names or {}).items():
        base = name[:-2] if name.endswith(("_L", "_R")) else name
        if base in REGION_NAME_CLASSES:
            out[int(k)] = REGION_NAME_CLASSES[base]
    return out


def load_shi_head(shi_raw: str, shi_processed: str, labels: Optional[str] = None,
                  label_mapping: Union[str, dict] = "synthseg") -> SourceHead:
    """A Shi et al. 2022 subject as a source head: magnitude and phase of orientation 1, COSMOS χ,
    mask and χ atlas (regions) from :func:`qsm_forward.challenge.load_shi_subject`. ``labels``: a
    label map (NIfTI) on the processed grid, e.g. SynthSeg of the first echo; the atlas nuclei are
    laid on top. Without it, white matter / grey matter / CSF come from :func:`gre_classes`."""
    import nibabel as nib

    from . import challenge
    s = challenge.load_shi_subject(shi_raw, shi_processed, with_phase=True)
    s["source"]["label_map"] = None
    if labels is None:
        return SourceHead.from_subject(s)
    lab = np.asarray(nib.load(labels).dataobj).astype(np.int32)
    if lab.shape != s["mask"].shape:
        raise InputError(f"label map {labels} has shape {lab.shape}; the Shi grid is {s['mask'].shape}")
    s["classes"] = tissue_classes(lab, label_mapping, s["mask"], overlay=s["regions"],
                                  overlay_mapping=region_class_mapping(s["region_names"]))
    s["source"]["label_map"] = os.path.abspath(labels)
    return SourceHead.from_subject(s)


def label_mask(labels: np.ndarray) -> np.ndarray:
    """The brain mask a label map gives: every labelled voxel, with holes filled."""
    return ndi.binary_fill_holes(np.asarray(labels) > 0)


def auto_phase_scale(phase: np.ndarray) -> Optional[float]:
    """None for phase already in radians (|phase| <= π, to rounding); otherwise π / 2^n for the
    smallest 2^n >= max |phase| (scanner integers: Siemens -4096..4095 -> π/4096)."""
    m = float(np.nanmax(np.abs(phase)))
    if m <= math.pi + 1e-3:
        return None
    return math.pi / 2.0 ** math.ceil(math.log2(m))


def load_nifti_head(magnitude, TEs, labels: str, mask: Optional[str] = None, label_mapping: Union[str, dict] = "synthseg",
                    phase=None, field_ppm: Optional[str] = None, chi: Optional[str] = None,
                    r1: Optional[str] = None, regions: Optional[str] = None, region_names: Optional[dict] = None,
                    B0: float = 3.0, TR: float = 0.035, flip_angle: float = 15.0, B0_dir=(0.0, 0.0, 1.0),
                    phase_scale: Union[float, str, None] = "auto") -> SourceHead:
    """Any multi-echo GRE head from NIfTI files on one grid. ``magnitude`` and ``phase`` are 4-D
    (echoes last) or a list of 3-D files, one per echo; phase in radians, or scanner units mapped to
    [-π, π) with ``phase_scale`` (e.g. π/4096; ``"auto"``, the default: :func:`auto_phase_scale`).
    ``labels`` with ``label_mapping`` give the classes. ``mask`` (default: the outline of the label
    map, :func:`label_mask`): a brain mask that leaves voxels unlabelled puts them in the
    ``unsegmented`` class, which gets no anatomical χ. Without ``regions``, regions for edits and
    grading come from ``labels`` when the mapping is SynthSeg/FreeSurfer (:data:`SYNTHSEG_REGIONS`).
    ``r1`` in s⁻¹; ``chi`` and ``field_ppm`` in ppm."""
    import nibabel as nib

    def stack(p):
        if isinstance(p, (list, tuple)):
            imgs = [nib.load(q) for q in p]
            return np.stack([np.asarray(i.dataobj, np.float32) for i in imgs], -1), imgs[0]
        img = nib.load(p)
        return np.asarray(img.dataobj, np.float32), img
    mag, img = stack(magnitude)
    ph = None
    if phase is not None:
        ph = stack(phase)[0]
        if phase_scale == "auto":
            phase_scale = auto_phase_scale(ph)
        if phase_scale is not None:
            ph = ph * float(phase_scale)
    ld = lambda p, dt=np.float32: None if p is None else np.asarray(nib.load(p).dataobj).astype(dt)
    lab = ld(labels, np.int32)
    if lab.shape != mag.shape[:3]:
        raise InputError(f"label map {labels} has shape {lab.shape}; the magnitude grid is {mag.shape[:3]} "
                         f"(resample it onto the GRE grid first)")
    brain = label_mask(lab) if mask is None else ld(mask) > 0
    reg, names = ld(regions, np.int32), region_names
    mp = load_label_mapping(label_mapping)
    if reg is None and mp == SYNTHSEG:
        reg = np.where(np.isin(lab, list(SYNTHSEG_REGIONS)), lab, 0).astype(np.int32)
        names = dict(SYNTHSEG_REGIONS)
    return SourceHead(magnitude=mag, TEs=[float(t) for t in TEs], mask=brain,
                      voxel_size=[float(v) for v in img.header.get_zooms()[:3]], B0=float(B0), labels=lab,
                      label_mapping=mp, phase=ph, field_ppm=ld(field_ppm), chi=ld(chi), r1=ld(r1), regions=reg,
                      region_names=names, affine=img.affine, B0_dir=list(B0_dir), TR=float(TR),
                      flip_angle=float(flip_angle),
                      source={"magnitude": str(magnitude), "labels": os.path.abspath(labels),
                              "mask": "label map outline" if mask is None else os.path.abspath(mask),
                              "phase_scale": phase_scale, "chi": None if chi is None else os.path.abspath(chi)})


def find_bids_gre(bids_dir: str, subject: str, session: Optional[str] = None, acq: Optional[str] = None,
                  run: Optional[str] = None) -> dict:
    """The multi-echo GRE of one subject in a BIDS dataset (``*_echo-N_part-{mag,phase}_MEGRE``):
    magnitude and phase files in echo order and the protocol from the sidecars (EchoTime,
    MagneticFieldStrength, RepetitionTime, FlipAngle). ``session``, ``acq``, ``run`` pick one run when
    there are several."""
    import glob
    import re
    sub = subject if str(subject).startswith("sub-") else f"sub-{subject}"
    base = os.path.join(bids_dir, sub)
    if not os.path.isdir(base):
        raise InputError(f"{base}: no such subject folder")
    files = sorted(glob.glob(os.path.join(base, "**", "anat", "*_part-mag_MEGRE.nii*"), recursive=True))
    want = [("ses", session), ("acq", acq), ("run", run)]
    keep = []
    for f in files:
        n = os.path.basename(f)
        if all(v is None or re.search(rf"_{k}-{re.escape(str(v))}_", "_" + n) for k, v in want):
            keep.append(f)
    runs = {}
    for f in keep:
        m = re.search(r"_echo-(\d+)_part-mag_MEGRE", f)
        if m:
            runs.setdefault(f[:m.start()], {})[int(m.group(1))] = f
    if not runs:
        raise InputError(f"{base}: no *_echo-N_part-mag_MEGRE files" + (" matching the session/acq/run given" if keep != files else ""))
    if len(runs) > 1:
        raise InputError(f"{base}: {len(runs)} multi-echo GRE runs ({', '.join(os.path.basename(r) for r in sorted(runs))}); "
                         f"choose one with session, acq or run")
    stem, echoes = runs.popitem()
    mags = [echoes[e] for e in sorted(echoes)]
    phs = [m.replace("_part-mag_", "_part-phase_") for m in mags]
    for p in phs:
        if not os.path.exists(p):
            raise InputError(f"{p}: missing phase echo")
    side = lambda p: json.load(open(re.sub(r"\.nii(\.gz)?$", ".json", p))) if os.path.exists(
        re.sub(r"\.nii(\.gz)?$", ".json", p)) else {}
    js = [side(p) or side(m) for p, m in zip(phs, mags)]
    if any("EchoTime" not in j for j in js):
        raise InputError(f"{stem}: every echo needs a sidecar with EchoTime")
    j0 = js[0]
    return {"magnitude": mags, "phase": phs, "TEs": [float(j["EchoTime"]) for j in js],
            "B0": float(j0.get("MagneticFieldStrength", 3.0)), "TR": float(j0.get("RepetitionTime", 0.035)),
            "flip_angle": float(j0.get("FlipAngle", 15.0)), "stem": stem}


def load_bids_head(bids_dir: str, subject: str, labels: str, mask: Optional[str] = None,
                   label_mapping: Union[str, dict] = "synthseg", session: Optional[str] = None,
                   acq: Optional[str] = None, run: Optional[str] = None,
                   phase_scale: Union[float, str, None] = "auto") -> SourceHead:
    """A source head from one subject's multi-echo GRE in a BIDS dataset (:func:`find_bids_gre`) and
    a label map on its grid (e.g. SynthSeg of the first echo: ``qsmxt segment``)."""
    g = find_bids_gre(bids_dir, subject, session, acq, run)
    return load_nifti_head(g["magnitude"], g["TEs"], labels, mask=mask, label_mapping=label_mapping,
                           phase=g["phase"], B0=g["B0"], TR=g["TR"], flip_angle=g["flip_angle"],
                           phase_scale=phase_scale)


# ---------------------------------------------------------------------------------------------
# generation


def source_maps(source: SourceHead, max_bias_per_s: Optional[float] = None) -> tuple:
    """R2* (log-linear fit of the magnitude), the R2* trust weight (None without phase or field map)
    and the class map of a source head. Returns (r2star, trust, classes, info)."""
    from .phantoms import fit_r2star
    vox = np.asarray(source.voxel_size, float)[:3]
    mag = np.asarray(source.magnitude, np.float32)
    mask = np.asarray(source.mask, bool)
    B0 = float(source.B0)
    info = {}
    s0, r2s = fit_r2star(mag, source.TEs, mask=None)
    if source.phase is not None or source.field_ppm is not None:
        grad = field_gradient(vox, source.TEs, B0, phase=source.phase, magnitude=mag, field_ppm=source.field_ppm)
        trust = r2star_trust(grad, vox, source.TEs, B0, max_bias_per_s)
        del grad
        info["trust"] = {"from": "phase" if source.field_ppm is None else "field map",
                         "max_bias_per_s": max_bias_per_s or TRUST_MAX_BIAS_PER_S * B0 / 3.0,
                         "brain_fraction_below_0.5": round(float((trust[mask] < 0.5).mean()), 4)}
    else:
        trust = None
        info["trust"] = {"from": None, "note": "no phase or field map: R2* term used everywhere"}
    if source.classes is not None and not isinstance(source.classes, str):
        classes = np.asarray(source.classes, np.int16).copy()
        info["classes_from"] = "given class map"
    elif source.labels is not None:
        classes = tissue_classes(source.labels, source.label_mapping, mask)
        info["classes_from"] = "label map"
    else:
        keep = None
        rm = region_class_mapping(source.region_names) if source.regions is not None else {}
        if rm:
            keep = tissue_classes(source.regions, rm)
        classes = gre_classes(s0, r2s, mask, vox, B0, keep=keep)
        info["classes_from"] = "gre_classes (R2* and first echo; no label map)"
    classes[~mask] = 0
    return r2s, trust, classes, info


def nuclei_r2star_slope(chi, r2star, classes, mask) -> Optional[float]:
    """Theil-Sen slope of median R2* against mean χ across the deep grey classes (s⁻¹ per ppm), or None
    with fewer than 4 nuclei or under 0.03 ppm of spread."""
    cm = class_means(chi, classes, mask)
    xs = [cm[n] for n in DGM if n in cm]
    ys = [float(np.median(r2star[(classes == CLASS_ID[n]) & mask])) for n in DGM if n in cm]
    if len(xs) < 4 or np.ptp(xs) < 0.03:
        return None
    from scipy.stats import theilslopes
    return float(theilslopes(ys, xs)[0])


def fit_source_texture(source: SourceHead, max_bias_per_s: Optional[float] = None, **fit_kwargs) -> dict:
    """Everything a texture model needs, measured on one source head with a χ map: the per-class
    fit (:func:`fit_texture_model`), class offsets from WM and the nuclei R2*-χ slope. Pool several
    with :func:`pool_texture_fits`."""
    if source.chi is None:
        raise InputError("fitting a texture model needs a source head with a χ map")
    r2s, trust, classes, prep = source_maps(source, max_bias_per_s)
    mask = np.asarray(source.mask, bool)
    fits = fit_texture_model(source.chi, r2s, classes, mask, trust, source.r1, source.voxel_size, **fit_kwargs)
    cm = class_means(source.chi, classes, mask)
    return {"B0": float(source.B0), "classes": fits,
            "offsets_from_wm_ppm": {n: round(cm[n] - cm["wm"], 5) for n in cm} if "wm" in cm else {},
            "nuclei_r2star_chi_slope_per_ppm": nuclei_r2star_slope(source.chi, r2s, classes, mask),
            "source": source.source, **prep}


def pool_texture_fits(fits: list, name: str = "custom") -> dict:
    """A texture model from several :func:`fit_source_texture` results (one field strength): per
    class the median slope (and R1 coefficient) over sources, with their range and fit quality;
    class offsets from WM (median, min, max) and the median nuclei slope."""
    B0s = {f["B0"] for f in fits}
    if len(B0s) != 1:
        raise InputError(f"pool fits of one field strength; got {sorted(B0s)}")
    model = {"name": name, "B0": B0s.pop(), "n_sources": len(fits), "classes": {}, "offsets_from_wm_ppm": {}}
    for n in CLASSES:
        rows = [f["classes"][n] for f in fits if n in f["classes"]]
        if rows:
            b = [r["b_ppm_per_r2star"] for r in rows]
            rec = {"b_ppm_per_r2star": round(float(np.median(b)), 6), "b_range": [round(min(b), 6), round(max(b), 6)],
                   "pearson_r_median": round(float(np.median([r["pearson_r"] for r in rows])), 4),
                   "r_squared_median": round(float(np.median([r["r_squared"] for r in rows])), 4),
                   "n_sources": len(rows), "voxels_per_source_median": int(np.median([r["n"] for r in rows]))}
            c = [r["c_ppm_per_r1"] for r in rows if "c_ppm_per_r1" in r]
            if c:
                rec["c_ppm_per_r1"] = round(float(np.median(c)), 6)
            model["classes"][n] = rec
        offs = [f["offsets_from_wm_ppm"][n] for f in fits if n in f["offsets_from_wm_ppm"]]
        if offs:
            model["offsets_from_wm_ppm"][n] = {"median": round(float(np.median(offs)), 5),
                                               "min": round(min(offs), 5), "max": round(max(offs), 5)}
    sl = [f["nuclei_r2star_chi_slope_per_ppm"] for f in fits if f.get("nuclei_r2star_chi_slope_per_ppm")]
    model["nuclei_r2star_chi_slope_per_ppm"] = round(float(np.median(sl)), 2) if sl else 100.0
    model["nuclei_r2star_chi_slope_range"] = [round(min(sl), 2), round(max(sl), 2)] if sl else None
    return model


TEXTURES = ("marques", "chi")


def generate_head(source: SourceHead, seed: int, texture: str = "marques", warp: bool = True,
                  ranges: Optional[dict] = None, texture_model: Union[str, dict, None] = None,
                  max_bias_per_s: Optional[float] = None) -> dict:
    """Make one warped head from ``source`` (see the module docstring). Everything random comes from
    ``seed``. ``texture``: ``"marques"`` (R2*-based, default) or ``"chi"`` (residual of the source χ).
    ``warp=False`` keeps the source geometry (values and texture still redrawn). ``ranges`` overrides
    entries of :data:`RANGES` (``{name: [lo, hi]}``). ``texture_model``: a texture model dict or
    file (default :data:`TEXTURE_MODEL_FILE`); per-class coefficients fitted on the source itself
    (:func:`fit_texture_model`, when it has χ) can be given the same way.

    Returns ``{"subject": dict for make_challenge / make_case, "info": every draw and setting,
    "classes": class map, "trust": trust weight}``. Nothing is printed about the draws."""
    if texture not in TEXTURES:
        raise InputError(f"texture {texture!r}: use one of {', '.join(TEXTURES)}")
    if texture == "chi" and source.chi is None:
        raise InputError("texture 'chi' needs a source head with a χ map; use texture 'marques'")
    r = _ranges(ranges)
    ss = np.random.SeedSequence([int(seed), 0x4EAD])
    rng_warp, rng_vals, rng_tex = [np.random.default_rng(s) for s in ss.spawn(3)]
    vox = np.asarray(source.voxel_size, float)[:3]
    mag = np.asarray(source.magnitude, np.float32)
    shape = mag.shape[:3]
    mask = np.asarray(source.mask, bool)
    B0 = float(source.B0)
    model = texture_model if isinstance(texture_model, dict) else load_texture_model(texture_model)
    bscale = float(model.get("B0", 3.0)) / B0         # R2* grows about linearly with B0, χ does not
    info = {"seed": int(seed), "texture": texture, "warp": bool(warp), "ranges": {k: list(v) for k, v in r.items()},
            "texture_model": model.get("name", "custom"), "source_B0": B0}

    # 1. R2*, trust and classes on the source grid
    r2s, trust, classes, prep = source_maps(source, max_bias_per_s)
    info.update(prep)

    # class centres (offsets from WM) and the R2*-χ slope across nuclei: from the source χ if it has one
    pooled = {k: v["median"] for k, v in model["offsets_from_wm_ppm"].items()}
    if source.chi is not None:
        cm = class_means(source.chi, classes, mask)
        centres = {n: (cm[n] - cm["wm"]) if (n in cm and "wm" in cm) else pooled.get(n, 0.0) for n in CLASSES}
        info["centres_from"] = "source χ (classes without voxels: texture model)"
    else:
        centres = {n: pooled.get(n, 0.0) for n in CLASSES}
        info["centres_from"] = "texture model"
    slope = float(model["nuclei_r2star_chi_slope_per_ppm"]) * B0 / float(model.get("B0", 3.0))
    if source.chi is not None:
        fit = nuclei_r2star_slope(source.chi, r2s, classes, mask)
        if fit is not None and fit > 0:
            slope = fit
            info["nuclei_slope_from"] = "source"
    info.setdefault("nuclei_slope_from", "texture model")
    info["nuclei_r2star_chi_slope_per_ppm"] = round(slope, 3)

    # 3. warp everything together
    if warp:
        centre = np.argwhere(mask).mean(0) * vox
        best = None
        for attempt in range(12):
            w = draw_warp(rng_warp, r)
            disp = elastic_field(rng_warp, shape, vox, w["elastic_sd_mm"]) if w["elastic_sd_mm"] > 0 else None
            jmin = _jacobian_min(w["A"], disp, vox) if disp is not None else float(np.linalg.det(np.linalg.inv(w["A"])))
            co = warp_coords(shape, vox, w["A"], centre, disp)
            wm_ = warp_array(mask.astype(np.uint8), co, 0) > 0
            edge = max(int(wm_[:2].any() or wm_[-2:].any()), int(wm_[:, :2].any() or wm_[:, -2:].any()),
                       int(wm_[:, :, :2].any() or wm_[:, :, -2:].any()))
            ok = jmin > 0.5 and not edge
            if best is None or ok:
                best = (w, disp, jmin, co)
            if ok:
                break
            del co
        w, disp, jmin, co = best
        info["warp_params"] = {"rotation_deg": [round(v, 3) for v in w["rotation_deg"]],
                               "scale": [round(v, 4) for v in w["scale"]], "shear": [round(v, 4) for v in w["shear"]],
                               "elastic_sd_mm": round(w["elastic_sd_mm"], 3), "A": np.round(w["A"], 5).tolist(),
                               "centre_mm": np.round(centre, 2).tolist(), "jacobian_min": round(jmin, 3),
                               "attempts": attempt + 1, "elastic_spacing_mm": ELASTIC_SPACING_MM}
        W = lambda a, order=1, cval=0.0: warp_array(a, co, order, cval)
        mag = np.stack([W(mag[..., e]) for e in range(mag.shape[-1])], -1)
        r2s = W(r2s)
        trust = None if trust is None else np.clip(W(trust, 1, 1.0), 0, 1)
        new_mask = W(mask.astype(np.float32)) > 0.5
        classes = W(classes, 0).astype(np.int16)
        regions = None if source.regions is None else W(np.asarray(source.regions, np.int32), 0).astype(np.int32)
        chi_src = None if source.chi is None else W(np.where(mask, source.chi, 0), 3)
        r1 = None if source.r1 is None else W(source.r1)
        mask = ndi.binary_fill_holes(new_mask)
        del co, disp
        info["warp_params"]["brain_volume_ratio"] = round(float(mask.sum() / max(np.asarray(source.mask).sum(), 1)), 4)
    else:
        regions = None if source.regions is None else np.asarray(source.regions, np.int32)
        chi_src = None if source.chi is None else np.where(mask, source.chi, 0).astype(np.float32)
        r1 = source.r1
    # classes the warp left at 0 inside the mask: nearest class
    hole = mask & (classes == 0)
    if hole.any():
        _, ind = ndi.distance_transform_edt(classes == 0, return_indices=True)
        classes[hole] = classes[tuple(i[hole] for i in ind)]
    classes[~mask] = 0
    if regions is not None:
        regions[~mask] = 0

    # 4. class values
    offs, draws = draw_class_values(rng_vals, centres, r)
    wm_val = 0.0
    vals = np.zeros(len(CLASSES) + 1, np.float32)
    for n in CLASSES:
        vals[CLASS_ID[n]] = wm_val + offs[n]
    tissue = blend(classes, vals, mask)
    present = {n for n in CLASSES if (classes == CLASS_ID[n]).any()}
    info["class_offsets_from_wm_ppm"] = {n: round(offs[n], 5) for n in CLASSES if n in present}
    info["class_centres_ppm"] = {n: round(centres[n], 5) for n in CLASSES if n in present}
    info["value_draws"] = {"global_contrast": round(draws["global_contrast"], 4),
                           "group_factor": {k: round(v, 4) for k, v in draws["group_factor"].items()}}

    # 5. texture
    amp = _draw(rng_tex, r["texture_amp"])
    if texture == "marques":
        coefs = {n: {k: (v * bscale if k == "b_ppm_per_r2star" else v) for k, v in c.items()}
                 for n, c in model["classes"].items()}
        tex = marques_texture(classes, r2s, coefs, trust, r1, amp)
        info["texture_params"] = {"amp": round(amp, 4), "b_ppm_per_r2star": {n: round(c["b_ppm_per_r2star"], 6)
                                                                             for n, c in coefs.items() if n in present},
                                  "b_scaled_from_B0": float(model.get("B0", 3.0)),
                                  "uses_r1": bool(r1 is not None and any("c_ppm_per_r1" in c for c in coefs.values()))}
    else:
        vamp = _draw(rng_tex, r["vessel_amp"])
        res, vw, sd = chi_residual(chi_src, classes, mask)
        tex = amp * res * (1 - vw) + vamp * res * vw
        info["texture_params"] = {"amp": round(amp, 4), "vessel_amp": round(vamp, 4),
                                  "residual_robust_sd_ppm": round(sd, 5),
                                  "vessel_fraction": round(float((vw > 0.5)[mask].mean()), 5)}
    chi = np.where(mask, tissue + tex, 0).astype(np.float32)
    chi = np.where(mask, chi - float(np.median(chi[mask])), 0).astype(np.float32)

    # 6. R2* follows the redraw of the deep grey nuclei
    dchi = np.zeros(len(CLASSES) + 1, np.float32)
    for n in DGM:
        if n in present:
            dchi[CLASS_ID[n]] = offs[n] - centres[n]
    if np.any(dchi):
        dr2 = slope * blend(classes, dchi, mask)
        te = np.asarray(source.TEs, np.float32)
        mag = (mag * np.exp(-np.maximum(dr2, -r2s)[..., None] * te)).astype(np.float32)
        info["r2star_coupling"] = {"slope_per_ppm": round(slope, 3),
                                   "delta_r2star_per_s": {n: round(float(slope * dchi[CLASS_ID[n]]), 3)
                                                          for n in DGM if n in present}}

    tissue_labels = np.zeros(shape, np.int16)
    for n in CLASSES:
        tissue_labels[classes == CLASS_ID[n]] = CLASS_TO_PHANTOM[n]
    tissue_labels[tissue_labels == 17] = 0
    if regions is None:
        regions = np.zeros(shape, np.int32)
    present_regions = set(np.unique(regions).tolist())
    subject = {"chi": chi, "magnitude": mag, "mask": mask, "regions": regions,
               "region_names": {k: v for k, v in (source.region_names or {}).items() if k in present_regions},
               "TEs": list(source.TEs), "B0": B0, "B0_dir": list(source.B0_dir), "TR": source.TR,
               "flip_angle": source.flip_angle, "voxel_size": vox.tolist(),
               "affine": None if source.affine is None else np.asarray(source.affine, float),
               "noise_sigma": source.noise_sigma, "tissue_labels": tissue_labels,
               "source": {**source.source, "head": "warped head (qsm_forward.heads); see answers/head.json"}}
    return {"subject": subject, "info": info, "classes": classes, "trust": trust, "r2star": r2s}


def save_head(head: dict, out_dir: str, save_magnitude: bool = False) -> str:
    """Write a generated head: ``chi``, ``mask``, ``classes``, ``regions``, ``r2star`` (and ``trust``,
    ``magnitude`` if asked) as NIfTI, plus ``head.json`` (every draw) and ``classes.tsv``."""
    import nibabel as nib
    os.makedirs(out_dir, exist_ok=True)
    s = head["subject"]
    aff = s["affine"] if s["affine"] is not None else np.diag(list(s["voxel_size"]) + [1.0])
    items = [("chi", s["chi"], np.float32), ("mask", s["mask"], np.uint8), ("classes", head["classes"], np.int16),
             ("regions", s["regions"], np.int16), ("r2star", head["r2star"], np.float32)]
    if head.get("trust") is not None:
        items.append(("trust", head["trust"], np.float32))
    if save_magnitude:
        items.append(("magnitude", s["magnitude"], np.float32))
    for name, a, dt in items:
        img = nib.Nifti1Image(np.asarray(a).astype(dt), aff)
        img.header.set_xyzt_units("mm")
        nib.save(img, os.path.join(out_dir, f"{name}.nii.gz"))
    with open(os.path.join(out_dir, "classes.tsv"), "w") as fh:
        fh.write("index\tname\n" + "".join(f"{CLASS_ID[n]}\t{n}\n" for n in CLASSES))
    with open(os.path.join(out_dir, "head.json"), "w") as fh:
        json.dump(head["info"], fh, indent=1)
    return out_dir


def head_seed(case_seed: int) -> int:
    """The head seed of a case seed (its own stream, so the intact twin of a case has the same head)."""
    return int(np.random.SeedSequence([int(case_seed), 0x4EAD5EED]).generate_state(2, np.uint64)[0] >> 1)

