"""Susceptibility source-separation (chi-separation) phantoms on the QSM Challenge 2.0 head model.

Builds χ+ / χ- ground truth with the Ridani et al. (2026) construction [1], then simulates the
multi-echo GRE (and optional spin-echo) acquisition. Every phantom shares that χ+/χ- anatomy;
they differ only in how the sources relax, the signal model and the protocol. Named presets
(:data:`PRESETS`) hold the published Ridani configurations, the QSM-CI benchmark phantoms and
phantoms that each satisfy one family of methods' assumptions; :func:`generate_chisep_bids` runs
any preset or a custom :class:`ChisepConfig`.

Relaxation (``relaxation``), i.e. how χ+ and χ- set the reversible rate R2':
  ridani   region-disjoint, as in [1]: Dr+ acts outside white matter only and Dr-(θ) inside it
           only, R2' = Dr+|χ+| + Dr-|χ-|. The magnitude follows ``dr_model``:
             scaled  static-dephasing kernels, Dr+ = 2πγB0/(9√3) for spheres, Dr- = ½γB0·sin²θ for
                     cylinders (Dr+ = 107.84·B0, Dr- = 133.77·sin²θ·B0 Hz/ppm) [1, 4].
             fixed   Dr+ anchored at ``dr_fixed`` Hz/ppm; Dr- scaled by the same factor.
  linear   co-located and isotropic, the model of χ-separation [5] and the methods built on it:
           both sources relax in every voxel with one relaxivity ``dr``,
           R2' = dr·(|χ+| + |χ-|).

Irreversible R2 (``r2_model``):
  tissue   per-tissue literature T2 with R2*/M0 texture (T2_simulation.m of [1]).
  source   R2 = (r - dr)·(|χ+| + |χ-|) with r = ``r2star_relaxivity``, so that
           R2* = R2 + R2' = r·(|χ+| + |χ-|) holds exactly: the R2*-only separation model of
           Dimov et al. 2022 [6], which absorbs R2 into r. Requires ``relaxation="linear"``.
           R2 is then zero wherever the voxel has no susceptibility source (e.g. CSF), which is
           not physical; the phantom exists to satisfy that model, not to look like tissue.

Signal models (``signal_model``):
  mono             mono-exponential decay at R2* = R2 + R2', phase linear in TE [1].
  hollow-cylinder  white matter holds myelin, axonal and extra-axonal water pools (Wharton &
                   Bowtell 2012 [2]); elsewhere mono. Requires ``relaxation="ridani"``.
  mesoscopic       brain voxels get the signal of explicit sub-voxel sources from a look-up
                   table (:mod:`qsm_forward.mesoscopic`): myelinated axons as hollow cylinders
                   with the Wharton & Bowtell sheath tensor and iron as sphere populations,
                   diffusion Monte Carlo (``meso_table="diffusion"``, default) or static
                   dephasing (``"static"``). White matter uses its fibre angle, other tissue the
                   orientation average. Two χ- maps, on purpose:
                     ``*_Chimap-neg``  the input map as the orientation-independent sheath
                                       χ·MVF: the ground truth χ- is scored against.
                     ``*_desc-apparent_Chimap-neg``  the voxel-mean sheath tensor projected on
                                       B0 (equal to the above outside white matter; in white
                                       matter |apparent| ≈ 0.6·|χ-| at θ < 30°).
                   The field is computed from χ+ + apparent χ-, and ``*_Chimap`` (the χ input
                   every method gets) is that same total, so field and χ input agree with each
                   other and with the signal; consequently χ+ + χ- (scored) differs from
                   ``*_Chimap`` in white matter by the anisotropy. The extra-/intra-axonal
                   water's intrinsic R2 is the tissue R2 map minus the LUT's own spin-echo loss
                   (iron, myelin water), floored at the head model's CSF R2, so the simulated SE
                   reproduces ``*_R2map`` except where the floor binds (sidecar
                   ``SignalModel.IntrinsicR2``, ``*_desc-r2floor_mask``).
  spheres          brain voxels get the signal of water-containing para- and diamagnetic
                   spheres (Chen et al. 2021's simulation [7]), static dephasing, 3 T, with the
                   intra-source convention ``sphere_convention`` ("decompose": water inside a
                   source precesses at (2/3)χγB0; "lorentz": Lorentz-corrected). With
                   ``chimap_echoes`` the per-echo χ(TE) input of DECOMPOSE-QSM is written as
                   ``*_Chimap-echoes.nii``: the ground-truth χ plus [STAR(echo i) -
                   STAR_ref(echo i)], per-echo STAR-QSM of the noiseless local phase minus the
                   same reconstruction of a perfectly linear phase (ground-truth field × TE),
                   so STAR's own echo dependence cancels and only the tissue's remains (zero
                   for a linear phase; ≈ 0 with the Lorentz convention)
                   (:func:`qsm_forward.mesoscopic.star_chimap_echoes`).
                   Bulk χ± become sphere volume fractions ζ± and source susceptibilities χ_s±
                   (ζ·χ_s = bulk) by ``sphere_source_range``: "in-range" (the default) keeps
                   χ_s <= ``sphere_chi_s_max`` (default: the source-phase limit
                   π/((2/3)γB0·TE_max), 0.127 ppm for 16 echoes to 46.2 ms; inside Chen et al.
                   2021's simulated 0.01-0.15 ppm) and reaches the bulk by the fraction, up to a
                   total ζ+ + ζ- of ``sphere_zeta_total_max`` (0.60); beyond that χ_s rises and
                   the voxel is flagged in ``*_desc-sourcerange_mask`` (1; 2 = χ_s clipped at the
                   LUT's last node). "highchi" is the earlier mapping (ζ <= 0.35, χ_s up to 0.40
                   ppm in deep grey matter): outside the authors' validated range, a robustness
                   phantom only (presets ``spheres-3t-*-highchi``).
  Both need ``relaxation="linear"``: its ``dr`` is the nominal relaxivity recorded in the
  sidecar, used outside the brain labels and for the ``*_desc-formula_R2prime`` reference; the
  signal itself takes no relaxivity.
  Per-echo χ (``chimap_echoes``, "mesoscopic" and "spheres"): ``*_Chimap-echoes.nii`` =
  χ_GT + [STAR(echo i) - STAR_ref(echo i)] as above, the intra-voxel phase being the signal model's
  own (for "mesoscopic": the phase of the voxel factor beyond the macroscopic field, unwrapped along
  TE: myelin-water, sheath and iron frequency shifts). The mono-exponential models have a phase
  linear in TE, so their χ(TE) is χ repeated (the same definition gives exactly 0 extra) and nothing
  is written; consumers fall back to ``*_Chimap``.
New signal models plug in through :data:`SIGNAL_MODELS` and :func:`_signal_kwargs`.

Calcification (``calcification``; on for meso-3t and wm-micro-7t, off for the Ridani presets, which
stay as published): the challenge head's calcification (label 16) is restored as a purely diamagnetic
source, χ- = -3.3 ppm, χ+ = 0 (Marques et al. 2021, Table 1; Ridani's table has 0, see
:data:`qsm_forward.qsm_forward.CALCIFICATION_CHI_PPM`). It is in ``*_Chimap-neg`` (scored),
``*_Chimap`` and so in the field, and alone in ``*_desc-calcification_Chimap-neg``. Its signal, in
every signal model, is that of solid diamagnetic spheres in static dephasing
(:class:`qsm_forward.mesoscopic.CalcificationSignal`): no water inside (the mineral), the same physics
as the LUTs' iron spheres with the sign flipped, multiplied onto the tissue's own factor in the voxel
(the tissue model gets the voxel's χ- without the calcification), refocused by the spin echo. Its
R2' thus emerges from the simulated signal (long-TE limit 2πγB0/(9√3) = 323.5 Hz/ppm at 3 T, which
the formula R2' uses for the calcification's share).

Texture split (``texture_split``; on in qsm-forward's own presets, off in the Ridani presets, which
stay as published): Ridani's table
gives χ+ and χ- each the full R1 coefficient of the 2019 total-χ model in every label, and the full
R2* coefficient in labels 4-7 and 9-11, so χ+ + χ- carries twice the 2019 R1/R2* texture there
(and no R1 texture in the putamen, whose χ- copy has its sign flipped). With the option, each term
both components carry is the 2019 coefficient split by the components' shares of the tissue's base
susceptibility, so χ+ + χ- has the 2019 coefficients; terms held by one component stay there. A
deviation from Ridani's table; see :func:`qsm_forward.qsm_forward.split_texture_coefficients`.

The shipped R2' (``r2prime_source``):
  formula  the R2' the generator imposes (the relaxation formula above, or the hollow-cylinder
           white-matter equivalent).
  fitted   what an R2* - R2 pipeline measures from the simulated data: mono-exponential
           (log-linear) fits of the noiseless GRE over ``tes_ms`` and of the noiseless spin echo
           over ``se_tes_ms``. The formula map is then written as ``*_desc-formula_R2prime.nii``.

Resolution: the maps are built at the native 0.64 mm (the χ+/χ- texture construction needs the
real R1/R2* maps), downsampled once in image space to ``voxel`` mm, and the field and signals are
then simulated at that resolution, so the inputs and the ground truth share one PSF. ``voxel=0``
keeps the native grid.

  [1] Ridani D., De Leener B., Alonso-Ortiz E. Magn Reson Med 2026. doi:10.1002/mrm.70468
  [2] Wharton S., Bowtell R. PNAS 2012;109(45):18559-18564. doi:10.1073/pnas.1211075109
  [3] Kim M. et al. Hum Brain Mapp 2025;46(4):e70136. doi:10.1002/hbm.70136 (χ-sepnet)
  [4] Yablonskiy D.A., Haacke E.M. Magn Reson Med 1994;32(6):749-763. doi:10.1002/mrm.1910320610
  [5] Shin H.G. et al. NeuroImage 2021;240:118371. doi:10.1016/j.neuroimage.2021.118371
  [6] Dimov A.V. et al. Tomography 2022;8(3):1544-1551. doi:10.3390/tomography8030127
  [7] Chen J. et al. NeuroImage 2021;242:118477. doi:10.1016/j.neuroimage.2021.118477
"""

from __future__ import annotations

import glob
import json
import os
import tempfile
from dataclasses import asdict, dataclass, field, replace
from typing import Optional

import nibabel as nib
import numpy as np

from . import degrade, mesoscopic
from .qsm_forward import (
    CALCIFICATION_CHI_PPM, CALCIFICATION_LABEL, DR_KERNEL, ReconParams, TissueParams, chisep_tissue_params,
    generate_bids, generate_dr_maps_ridani, generate_r2prime, generate_theta_from_v1, resize,
)

SIGNAL_MODELS = ("mono", "hollow-cylinder", "mesoscopic", "spheres")
MESO_TABLES = ("diffusion", "static")
RELAXATION_MODELS = ("ridani", "linear")
R2_MODELS = ("tissue", "source")
R2PRIME_SOURCES = ("formula", "fitted")

GAMMA_BAR = 42.58  # MHz/T, as in the Ridani reference code


def dr_toolbox(b0):
    """Relaxivity (Hz/ppm) the χ-separation toolbox assumes by default: 137 Hz/ppm measured at
    2.9 T [5], scaled linearly with field (141.7 at 3 T)."""
    return 137.0 * b0 / 2.9


def dr_static_dephasing(b0):
    """Static-dephasing relaxivity (Hz/ppm) of randomly placed spheres [4], 2πγB0/(9√3) with γ in
    rad/s/T (323.5 at 3 T); the kernel of DECOMPOSE-QSM, APART-QSM and SUSEP-Net."""
    return (2 * np.pi) ** 2 * GAMMA_BAR * b0 / (9 * np.sqrt(3))


DR_CHISEPNET = 114.0           # Hz/ppm at 3 T, fixed in χ-sepnet's input normalisation [3]
R2STAR_RELAXIVITY_3T = 274.0   # Hz/ppm at 3 T, the R2*-only model's constant [6]


@dataclass
class ChisepConfig:
    """One chi-sep phantom configuration. Times are in milliseconds, fields in tesla,
    relaxivities in Hz/ppm."""
    b0: float = 7.0
    tes_ms: tuple = (4, 12, 20, 28)
    se_tes_ms: tuple = (10, 30, 50, 70)
    tr: float = 0.05
    flip_angle: float = 15.0
    se_tr: float = 1.5
    voxel: float = 1.0             # mm; 0 keeps the native 0.64 mm grid
    anisotropic: bool = True       # WM χ- = Δχ·cos²θ + χ0 (and θ-dependent Dr- for "ridani")
    relaxation: str = "ridani"     # see RELAXATION_MODELS
    dr_model: str = "scaled"       # "ridani" only: "scaled" | "fixed"
    dr_fixed: float = DR_KERNEL    # "ridani" + "fixed": the Dr+ anchor
    dr: Optional[float] = None     # "linear": the one relaxivity of both sources
    r2_model: str = "tissue"       # see R2_MODELS
    r2star_relaxivity: Optional[float] = None  # "source": r in R2* = r·(|χ+| + |χ-|)
    signal_model: str = "mono"     # see SIGNAL_MODELS
    hc_b0: Optional[float] = None  # hollow-cylinder pools evaluated at this field (default b0)
    meso_table: str = "diffusion"  # "mesoscopic": "diffusion" | "static" LUT
    meso_lut: Optional[str] = None   # "mesoscopic"/"spheres": LUT path (default: mesoscopic.lut_path)
    sphere_convention: str = "decompose"  # "spheres": "decompose" | "lorentz"
    chimap_echoes: bool = False    # "mesoscopic"/"spheres": write the per-echo χ(TE) (needs QSM.rs's STAR)
    calcification: bool = False    # restore the challenge head's calcification as a χ- source (see below)
    texture_split: bool = False    # split the R1/R2* texture between χ+ and χ- so χ+ + χ- has the 2019 texture (see below)
    sphere_source_range: str = "in-range"  # "spheres": "in-range" | "highchi" (mesoscopic.SourceMapping)
    sphere_chi_s_max: Optional[float] = None  # "in-range": χ_s cap, ppm (None: source-phase limit at max TE)
    sphere_zeta_total_max: float = mesoscopic.ZETA_TOTAL_MAX  # "in-range": cap on ζ+ + ζ-
    r2prime_source: str = "formula"  # see R2PRIME_SOURCES
    peak_snr: float = 100.0
    noiseless: bool = False
    seed: int = 42
    se: bool = True                # save the matched multi-echo spin echo
    r2: bool = False               # save the ground-truth R2 map
    degrade_levels: tuple = ()     # also write these degraded-input levels (qsm_forward.degrade.LEVELS)
    v1_flip: bool = True           # register V1 (stored L-A-S) to the R-A-S maps
    description: str = ""

    def __post_init__(self):
        def check(name, allowed):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {getattr(self, name)!r}")
        check("signal_model", SIGNAL_MODELS)
        check("relaxation", RELAXATION_MODELS)
        check("r2_model", R2_MODELS)
        check("r2prime_source", R2PRIME_SOURCES)
        check("dr_model", ("scaled", "fixed"))
        if self.relaxation == "linear" and not (self.dr and self.dr > 0):
            raise ValueError("relaxation='linear' needs a positive dr (Hz/ppm)")
        if self.r2_model == "source":
            if self.relaxation != "linear":
                raise ValueError("r2_model='source' is defined for relaxation='linear'")
            if self.r2star_relaxivity is None or self.r2star_relaxivity < self.dr:
                raise ValueError("r2_model='source' needs r2star_relaxivity >= dr (R2 = (r - dr)·Σ|χ| >= 0)")
        if self.signal_model == "hollow-cylinder" and self.relaxation != "ridani":
            raise ValueError("signal_model='hollow-cylinder' is defined for relaxation='ridani'")
        check("meso_table", MESO_TABLES)
        check("sphere_convention", mesoscopic.SPHERE_CONVENTIONS)
        check("sphere_source_range", mesoscopic.SOURCE_RANGES)
        if not 0 < self.sphere_zeta_total_max < 1:
            raise ValueError("sphere_zeta_total_max must be in (0, 1)")
        if self.signal_model in ("mesoscopic", "spheres") and self.relaxation != "linear":
            raise ValueError(f"signal_model={self.signal_model!r} needs relaxation='linear' (its dr is the "
                             "nominal relaxivity outside the brain labels and of the formula R2')")
        if self.signal_model == "spheres" and self.b0 != 3.0:
            raise ValueError("signal_model='spheres' is tabulated at 3 T only")
        if self.chimap_echoes and self.signal_model not in ("mesoscopic", "spheres"):
            raise ValueError("chimap_echoes is defined for signal_model='mesoscopic' or 'spheres' (the other "
                             "models have a linear phase, so their χ(TE) is χ repeated)")
        bad = [lv for lv in self.degrade_levels if lv not in degrade.LEVELS]
        if bad:
            raise ValueError(f"degrade_levels must be among {degrade.LEVELS}, got {bad}")


_RIDANI = dict(dr_model="scaled", noiseless=True, se=False, r2=True, voxel=0.0, tr=0.05, flip_angle=15.0)
_RIDANI_3T = dict(b0=3.0, tes_ms=(3, 7, 11, 15, 19, 23), **_RIDANI)
# Co-located linear phantoms: 3 T, 1 mm, six echoes 5-30 ms, matched spin echo, peak SNR 100, the
# shipped R2' fitted from the signals. Only the relaxivity (so R2' and the magnitude) differs.
_LINEAR_3T = dict(texture_split=True, b0=3.0, tes_ms=(5, 10, 15, 20, 25, 30), se_tes_ms=(10, 30, 50, 70), voxel=1.0,
                  anisotropic=True, relaxation="linear", r2prime_source="fitted", peak_snr=100.0,
                  se=True, r2=True)

# Mesoscopic and sphere phantoms: 1 mm, peak SNR 100, matched spin echo, R2' fitted from the
# signals, isotropic χ- input (the orientation dependence comes out of the signal model).
_MESO = dict(texture_split=True, voxel=1.0, anisotropic=False, relaxation="linear", r2prime_source="fitted",
             peak_snr=100.0, se=True, r2=True, se_tes_ms=(10, 30, 50, 70))
# Chen et al. 2021's in vivo 3 T protocol: 16 echoes 2.7:2.9:46.2 ms, TR 59.3 ms
_CHEN_3T = dict(b0=3.0, tes_ms=tuple(round(2.7 + 2.9 * i, 1) for i in range(16)), tr=0.0593)

PRESETS = {
    # As published by Ridani et al. (2026): noiseless, GRE-only, native resolution.
    "ridani-3t-iso": ChisepConfig(anisotropic=False, **_RIDANI_3T,
                                  description="Ridani et al. 2026, 3 T, isotropic WM"),
    "ridani-3t-aniso": ChisepConfig(anisotropic=True, **_RIDANI_3T,
                                    description="Ridani et al. 2026, 3 T, anisotropic WM"),
    "ridani-7t-aniso": ChisepConfig(b0=7.0, tes_ms=(4, 12, 20, 28), anisotropic=True, **_RIDANI,
                                    description="Ridani et al. 2026, 7 T, anisotropic WM"),
    # 7 T, 8 echoes, hollow-cylinder white matter, matched spin echo, SNR 100 (QSM-CI chisep-mc).
    "chisep-mc": ChisepConfig(b0=7.0, tes_ms=(3, 9, 15, 21, 27, 33, 39, 45), dr_model="fixed",
                              dr_fixed=320.0, signal_model="hollow-cylinder", texture_split=True,
                              description="7 T multicompartment (hollow-cylinder white matter)"),
    # Co-located linear model, one preset per relaxivity in use.
    "linear-3t-dr142": ChisepConfig(dr=dr_toolbox(3.0), **_LINEAR_3T,
                                    description="3 T co-located linear R2', Dr = 137·B0/2.9 (χ-separation toolbox)"),
    "linear-3t-dr114": ChisepConfig(dr=DR_CHISEPNET, **_LINEAR_3T,
                                    description="3 T co-located linear R2', Dr = 114 (χ-sepnet)"),
    "linear-3t-dr324": ChisepConfig(dr=dr_static_dephasing(3.0), **_LINEAR_3T,
                                    description="3 T co-located linear R2', Dr = 2πγB0/(9√3) (static dephasing)"),
    # The R2*-only model: R2 tracks the sources so that R2* = 274·(|χ+| + |χ-|) exactly.
    "r2star-3t": ChisepConfig(dr=dr_toolbox(3.0), r2_model="source", r2star_relaxivity=R2STAR_RELAXIVITY_3T,
                              **_LINEAR_3T,
                              description="3 T co-located linear R2' (Dr = 141.7) with R2* = 274·(|χ+| + |χ-|)"),
    # Mesoscopic myelin + iron (diffusion Monte Carlo LUT), Chen-like 3 T protocol.
    "meso-3t": ChisepConfig(signal_model="mesoscopic", meso_table="diffusion", dr=dr_toolbox(3.0),
                            calcification=True, chimap_echoes=True, **_CHEN_3T, **_MESO,
                            description="3 T mesoscopic sub-voxel sources (hollow-cylinder myelin, iron spheres; diffusion)"),
    # 7 T, 8 echoes 3-45 ms, white matter from mesoscopic hollow cylinders (not a closed form).
    "wm-micro-7t": ChisepConfig(signal_model="mesoscopic", meso_table="diffusion", dr=dr_toolbox(7.0),
                                calcification=True, chimap_echoes=True, b0=7.0, tes_ms=(3, 9, 15, 21, 27, 33, 39, 45), **_MESO,
                                description="7 T mesoscopic white-matter microstructure (hollow cylinders; diffusion)"),
    # Water-containing spheres after Chen et al. 2021, per-echo χ(TE); one per intra-source convention.
    # Source χ_s inside the authors' simulated range (<= the source-phase limit, 0.127 ppm), the bulk
    # reached by the volume fraction (ζ+ + ζ- <= 0.60; beyond it flagged in desc-sourcerange_mask).
    "spheres-3t-paper": ChisepConfig(signal_model="spheres", sphere_convention="decompose", chimap_echoes=True,
                                     dr=dr_static_dephasing(3.0), **_CHEN_3T, **_MESO,
                                     description="3 T water-containing sub-voxel spheres, intra-source water at (2/3)χγB0, "
                                                 "source χ in the authors' range"),
    "spheres-3t-lorentz": ChisepConfig(signal_model="spheres", sphere_convention="lorentz", chimap_echoes=True,
                                       dr=dr_static_dephasing(3.0), **_CHEN_3T, **_MESO,
                                       description="3 T water-containing sub-voxel spheres, Lorentz-corrected intra-source field, "
                                                   "source χ in the authors' range"),
    # Robustness only: the earlier mapping (ζ <= 0.35, source χ up to 0.40 ppm in deep grey matter),
    # OUTSIDE the authors' validated 0.01-0.15 ppm; intra-voxel beats DECOMPOSE's model can't fit.
    "spheres-3t-paper-highchi": ChisepConfig(signal_model="spheres", sphere_convention="decompose", chimap_echoes=True,
                                             sphere_source_range="highchi", dr=dr_static_dephasing(3.0),
                                             **_CHEN_3T, **_MESO,
                                             description="3 T water-containing spheres, (2/3)χγB0 convention, source χ up to "
                                                         "0.40 ppm (outside the authors' range; robustness)"),
    "spheres-3t-lorentz-highchi": ChisepConfig(signal_model="spheres", sphere_convention="lorentz", chimap_echoes=True,
                                               sphere_source_range="highchi", dr=dr_static_dephasing(3.0),
                                               **_CHEN_3T, **_MESO,
                                               description="3 T water-containing spheres, Lorentz-corrected, source χ up to "
                                                           "0.40 ppm (outside the authors' range; robustness)"),
}


def preset(name: str, **overrides) -> ChisepConfig:
    """A named configuration from :data:`PRESETS`, with any fields overridden."""
    if name not in PRESETS:
        raise KeyError(f"unknown chi-sep preset {name!r}; choose from {sorted(PRESETS)}")
    return replace(PRESETS[name], **overrides)


@dataclass
class ChisepMaps:
    """Native-grid χ+/χ- ground truth and the derived maps of one configuration."""
    tissue: TissueParams
    chi_pos: np.ndarray
    chi_neg: np.ndarray
    theta: Optional[np.ndarray]    # fibre-to-B0 angle in degrees, NaN where V1 has no fibre
    dr_pos: np.ndarray
    dr_neg: np.ndarray
    r2prime: np.ndarray
    extra: dict = field(default_factory=dict)

    @property
    def chi_total(self):
        return self.chi_pos + self.chi_neg


def relaxivity_maps(seg, theta, config: ChisepConfig):
    """Dr+ and Dr- maps (Hz/ppm) on the grid of ``seg`` for ``config.relaxation``."""
    if config.relaxation == "linear":
        dr = np.full(seg.shape, config.dr, np.float32)
        return dr, dr.copy()
    dr_fixed = config.dr_fixed if config.dr_model == "fixed" else None
    return generate_dr_maps_ridani(seg, theta, B0=config.b0, anisotropic=config.anisotropic, dr_fixed=dr_fixed)


def source_r2(chi_pos, chi_neg, config: ChisepConfig):
    """R2 = (r - dr)·(|χ+| + |χ-|) for ``r2_model="source"``, so R2* = r·(|χ+| + |χ-|)."""
    return ((config.r2star_relaxivity - config.dr) * (np.abs(chi_pos) + np.abs(chi_neg))).astype(np.float32)


def build_chisep_maps(data_dir: str, config: ChisepConfig, b0_dir=(0.0, 0.0, 1.0)) -> ChisepMaps:
    """Build χ+ / χ- over the whole head (so the simulated field keeps its background part),
    the fibre angle, the relaxivity maps and the source R2'."""
    v1_kw = {}
    v1_path = os.path.join(data_dir, "maps", "V1.nii.gz")
    if config.v1_flip and os.path.exists(v1_path):
        # The challenge V1.nii.gz is stored L-A-S, mirrored along x relative to every other map;
        # flipping axis 0 registers it (Ridani's published phantom does the same). θ only uses
        # squared components, so no vector-component negation is needed.
        v1_kw["v1"] = np.flip(nib.load(v1_path).get_fdata().astype(np.float32), axis=0).copy()
    tp = TissueParams(root_dir=data_dir, chisep_anisotropy=config.anisotropic,
                      chisep_apply_brain_mask=False,
                      chisep_tissue_params=chisep_tissue_params(config.calcification, config.texture_split),
                      **v1_kw)
    chi_pos = tp.chi_pos.get_fdata().astype(np.float32)
    chi_neg = tp.chi_neg.get_fdata().astype(np.float32)
    seg = tp.seg.get_fdata()
    theta = generate_theta_from_v1(tp.v1.get_fdata(), np.asarray(b0_dir)) if tp.v1 is not None else None
    dr_pos, dr_neg = relaxivity_maps(seg, theta, config)
    extra = {}
    if config.calcification:
        # the calcification's own χ-: everything diamagnetic inside the label-16 voxels (the tissue
        # probability tails there are a few ppb against -2 to -3.3 ppm)
        extra["chi_calc"] = np.where(np.rint(seg) == CALCIFICATION_LABEL, chi_neg, 0.0).astype(np.float32)
        extra["dr_neg_tissue"] = dr_neg
        dr_neg = calcification_relaxivity(dr_neg, chi_neg, extra["chi_calc"], config.b0)
    r2prime = generate_r2prime(chi_pos, chi_neg, dr=dr_pos, dr_neg=dr_neg)
    return ChisepMaps(tp, chi_pos, chi_neg, theta, dr_pos, dr_neg, r2prime, extra)


# Smallest calcification χ- (ppm, magnitude) a simulation-grid voxel must hold to be modelled as
# calcification (the downsampling's interpolation tails below it carry 0.05 % of the source).
CALC_MIN_PPM = 1e-3


def calcification_component(maps: "ChisepMaps"):
    """The calcification's χ- on the native grid: ``maps.extra["chi_calc"]`` (set by
    :func:`build_chisep_maps`), else everything diamagnetic in the label-16 voxels."""
    if "chi_calc" in maps.extra:
        return maps.extra["chi_calc"]
    seg = np.rint(maps.tissue.seg.get_fdata())
    return np.where(seg == CALCIFICATION_LABEL, np.minimum(maps.chi_neg, 0.0), 0.0).astype(np.float32)


def calcification_relaxivity(dr_neg, chi_neg, chi_calc, b0):
    """Dr- (Hz/ppm) with the calcification's share relaxing at the static-dephasing relaxivity of
    spheres, :func:`dr_static_dephasing` (the long-TE limit of its signal model): in each voxel the
    χ--weighted mean of the tissue's Dr- and that. Only the formula R2' (``*_desc-formula_R2prime``)
    and the mono decay read it; the calcification's signal itself comes from
    :class:`qsm_forward.mesoscopic.CalcificationSignal`."""
    cn, cc = np.abs(np.asarray(chi_neg, float)), np.abs(np.asarray(chi_calc, float))
    dr = np.broadcast_to(np.asarray(dr_neg, float), cn.shape)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(cc > 0, (dr * np.maximum(cn - cc, 0) + dr_static_dephasing(b0) * cc) / np.maximum(cn, 1e-30), dr)
    return out.astype(np.float32)


def _downsample_theta(theta, ds):
    """Downsample a fibre-angle map whose no-fibre voxels are NaN by normalised interpolation:
    interpolate the NaN-zeroed values and a validity indicator separately, divide, and mark
    voxels with less than half fibre support as NaN."""
    valid = np.isfinite(theta).astype(np.float32)
    num = ds(np.nan_to_num(theta).astype(np.float32))
    den = ds(valid)
    out = np.full(num.shape, np.nan, np.float32)
    ok = den > 0.5
    out[ok] = num[ok] / den[ok]
    return out


def _signal_kwargs(config: ChisepConfig, factor=None) -> dict:
    """generate_bids keyword arguments that select ``config.signal_model``. ``factor`` is the
    per-voxel model of the LUT-driven signal models (:func:`signal_factor`)."""
    kw = dict(signal_factor=factor) if factor is not None else {}
    if config.signal_model == "hollow-cylinder":
        kw.update(chisep_multicompartment=True, chisep_hc_b0=config.hc_b0)
    return kw


def load_lut(config: ChisepConfig):
    """The LUT of a LUT-driven signal model, or None."""
    if config.signal_model == "mesoscopic":
        return mesoscopic.MesoLUT(mesoscopic.lut_path(config.meso_table, config.meso_lut))
    if config.signal_model == "spheres":
        return mesoscopic.SphereLUT(mesoscopic.lut_path("spheres", config.meso_lut))
    return None


def signal_factor(config: ChisepConfig, lut, chi_pos, chi_neg, theta_deg, seg):
    """Per-voxel signal model on the simulation grid for ``config.signal_model`` (or None)."""
    if config.signal_model == "mesoscopic":
        return mesoscopic.MesoscopicSignal(lut, chi_pos, chi_neg, theta_deg, seg, config.b0,
                                           se_tes_ms=config.se_tes_ms)
    if config.signal_model == "spheres":
        return mesoscopic.SphereSignal(lut, chi_pos, chi_neg, seg, config.b0, config.sphere_convention,
                                       mapping=sphere_mapping(config))
    return None


def sphere_mapping(config: ChisepConfig) -> "mesoscopic.SourceMapping":
    """Bulk χ± -> sphere parameters for ``config.sphere_source_range`` (see the module docstring)."""
    if config.sphere_source_range == "highchi":
        return mesoscopic.HIGHCHI
    cap = config.sphere_chi_s_max or float(mesoscopic.wrap_limit_ppm(max(config.tes_ms), config.b0))
    return mesoscopic.SourceMapping("in-range", cap, config.sphere_zeta_total_max)


def fibre_theta(theta_deg, seg):
    """Fibre angle (degrees) where the mesoscopic model uses one: white matter with a fibre
    direction; NaN elsewhere (orientation average)."""
    th = np.asarray(theta_deg, float) if theta_deg is not None else np.full(np.shape(seg), np.nan)
    wm = np.rint(np.asarray(seg)).astype(int) == mesoscopic.WM_LABEL
    return np.where(wm & np.isfinite(th), th, np.nan)


def phantom_metadata(config: ChisepConfig, maps: ChisepMaps) -> dict:
    """What the phantom is, for its sidecar: the configuration and the relaxivity it imposes.
    The relaxivity is recorded for documentation and for scoring assumption-matched variants;
    methods keep their own defaults."""
    if config.relaxation == "linear":
        relax = {"Model": "linear", "Dr": float(config.dr)}
    else:
        brain = maps.dr_pos > 0
        relax = {"Model": "ridani", "DrModel": config.dr_model,
                 "DrPos": float(maps.dr_pos[brain].max()) if brain.any() else 0.0,
                 "DrNegMax": float(np.nanmax(maps.dr_neg))}
    if config.r2_model == "source":
        relax["R2starRelaxivity"] = float(config.r2star_relaxivity)
    if config.signal_model in ("mesoscopic", "spheres"):
        relax["Note"] = ("nominal: the signal takes no relaxivity inside the brain labels; Dr is used outside "
                         "them and for the desc-formula R2' reference")
    return {
        "ChiSeparationPhantom": asdict(config),
        "Relaxivity": relax,
        "RelaxivityUnits": "Hz/ppm",
        "R2primeSource": config.r2prime_source,
    }


def generate_chisep_bids(data_dir: str, bids_dir: str, config: ChisepConfig, maps: ChisepMaps = None,
                         subject: str = "1", wm_rois: Optional[str] = None) -> dict:
    """Simulate one chi-sep phantom into a BIDS directory.

    Writes the GRE (magnitude + phase), the optional spin echo, the field and local field, χ,
    χ+ / |χ-|, R2' (fitted or formula, per ``config.r2prime_source``; with "fitted" the formula map
    as ``*_desc-formula_R2prime.nii``), the mask and segmentation, and — in
    ``derivatives/qsm-forward/sub-<subject>/anat`` — the fibre angle (``*_fibreangle.nii``,
    degrees, 0 where there is no fibre), the ground-truth R2 when ``config.r2``, and
    ``*_chisep.json`` (the configuration and its relaxivity). ``wm_rois`` is a label atlas on the
    native grid (e.g. Ridani's WM_fibers_seg.nii.gz) to resample next to them as
    ``*_desc-wmrois_dseg.nii``. Returns a dict of the written derivative paths."""
    maps = maps or build_chisep_maps(data_dir, config)
    tp = maps.tissue
    tes = np.asarray(config.tes_ms, float) * 1e-3
    se_tes = np.asarray(config.se_tes_ms, float) * 1e-3
    native = config.voxel <= 0
    voxel = np.asarray(tp.voxel_size, float) if native else np.array([config.voxel] * 3, float)

    def ds(arr, interp="continuous"):
        if native:
            return np.asarray(arr, np.float32)
        nii = nib.Nifti1Image(np.asarray(arr, np.float32), tp.nii_affine, tp.nii_header)
        return resize(nii, voxel, interp).get_fdata().astype(np.float32)

    chi_pos = ds(maps.chi_pos)
    if config.calcification:
        # the tissue's and the calcification's χ- are resampled separately (the resampling is not
        # linear: it removes Gibbs ringing) and χ- is their sum, so tissue + calcification = χ- exactly
        calc_native = calcification_component(maps)
        chi_neg_tissue = ds(maps.chi_neg - calc_native)
        chi_calc = ds(calc_native)
        # interpolation spreads ppb-level tails over the grid: below CALC_MIN_PPM they count as tissue
        keep = chi_calc < -CALC_MIN_PPM
        chi_neg_tissue = np.where(keep, chi_neg_tissue, chi_neg_tissue + chi_calc).astype(np.float32)
        chi_calc = np.where(keep, chi_calc, 0.0).astype(np.float32)
        chi_neg = (chi_neg_tissue + chi_calc).astype(np.float32)
    else:
        chi_neg = ds(maps.chi_neg)
        chi_calc = np.zeros_like(chi_neg)
        chi_neg_tissue = chi_neg
    chi_total = chi_pos + chi_neg
    if config.relaxation == "linear":
        # a constant map: build it on the simulation grid rather than interpolate it there
        dr_pos = dr_neg = np.full(chi_pos.shape, config.dr, np.float32)
    else:
        dr_pos = ds(maps.dr_pos)
        dr_neg = ds(maps.dr_neg)   # (calcification share already folded in on the native grid)
    dr_neg_tissue = ds(maps.extra["dr_neg_tissue"]) if "dr_neg_tissue" in maps.extra and config.relaxation != "linear" else dr_neg
    # the tissue's own reversible rate, for calcification voxels outside a LUT model's voxels
    r2p_tissue = (dr_pos * np.abs(chi_pos) + dr_neg_tissue * np.abs(chi_neg_tissue)).astype(np.float32)
    if config.calcification and config.relaxation == "linear":
        dr_neg = calcification_relaxivity(dr_neg, chi_neg, chi_calc, config.b0)
    theta = None
    if maps.theta is not None:
        theta = maps.theta.astype(np.float32) if native else _downsample_theta(maps.theta, ds)
    affine = tp.nii_affine if native else resize(
        nib.Nifti1Image(chi_total, tp.nii_affine, tp.nii_header), voxel).affine

    # LUT-driven signal models, on the simulation grid
    lut = load_lut(config)
    factor = None
    chi_neg_app = None
    seg_sim = ds(tp.seg.get_fdata(), "nearest") if (lut is not None or config.calcification) else None
    if lut is not None:
        theta_fibre = fibre_theta(theta, seg_sim)
        if config.signal_model == "mesoscopic":
            # the field follows the voxel-mean sheath tensor: apparent χ- in white matter (the
            # calcification is isotropic)
            chi_neg_app = (mesoscopic.chi_neg_apparent(chi_neg_tissue, np.deg2rad(theta_fibre)) + chi_calc).astype(np.float32)
            chi_total = chi_pos + chi_neg_app
        factor = signal_factor(config, lut, chi_pos, chi_neg_tissue, theta_fibre, seg_sim)
    if config.calcification:
        factor = mesoscopic.CalcificationSignal(factor, chi_calc, r2p_tissue, config.b0)

    with tempfile.TemporaryDirectory() as tmpd:
        def w(name, arr):
            p = os.path.join(tmpd, name)
            nib.save(nib.Nifti1Image(np.asarray(arr, np.float32), affine), p)
            return p
        # R2 that tracks the sources is built from the simulated grid's χ, so R2* = r·Σ|χ| holds
        # exactly on the grid the signal is simulated on
        r2_kw = {"R2": w("R2.nii.gz", source_r2(chi_pos, chi_neg, config))} if config.r2_model == "source" else {}
        tp_sim = TissueParams(
            root_dir=data_dir,
            chi=w("chi.nii.gz", chi_total),
            chi_pos=w("chi_pos.nii.gz", chi_pos),
            chi_neg=w("chi_neg.nii.gz", chi_neg),
            mask=w("mask.nii.gz", ds(tp.mask.get_fdata(), "nearest")),
            seg=w("seg.nii.gz", ds(tp.seg.get_fdata(), "nearest")),
            M0=w("M0.nii.gz", ds(tp.M0.get_fdata())),
            R1=w("R1.nii.gz", ds(tp.R1.get_fdata())),
            R2star=w("R2star.nii.gz", ds(tp.R2star.get_fdata())),
            # the hollow-cylinder model reads the fibre angle (degrees) as angle_map; NaN voxels
            # (no fibre direction) get no hollow-cylinder enrichment
            angle_map=w("theta.nii.gz", theta) if theta is not None else None,
            **r2_kw,
        )
        rp = ReconParams(subject=subject, B0=config.b0, TEs=tes, TR=config.tr, flip_angle=config.flip_angle,
                         voxel_size=voxel, peak_snr=config.peak_snr,
                         random_seed=None if config.noiseless else config.seed,
                         se_TR=config.se_tr, se_TEs=se_tes)
        generate_bids(
            tp_sim, rp, bids_dir,
            save_field=True, save_chi_pos=True, save_chi_neg=True, save_r2prime=True,
            dr_pos_map=dr_pos, dr_neg_map=dr_neg, dr=DR_KERNEL,
            chisep_signal=True, save_se=config.se, save_r2=config.r2,
            r2prime_source=config.r2prime_source,
            **_signal_kwargs(config, factor),
        )

    anat = os.path.join(bids_dir, "derivatives", "qsm-forward", f"sub-{subject}", "anat")
    os.makedirs(anat, exist_ok=True)
    written = {}
    ref = sorted(glob.glob(os.path.join(anat, "*_Chimap-neg.nii*")))[0]
    ref_nii = nib.load(ref)
    stem = os.path.basename(ref).split("_Chimap-neg")[0]
    if theta is not None and (config.anisotropic or config.signal_model == "mesoscopic"):
        # [0, 90]: interpolation can overshoot past 90° (harmless for cos²θ, but keep it physical)
        out = os.path.join(anat, f"{stem}_fibreangle.nii")
        nib.save(nib.Nifti1Image(np.clip(np.nan_to_num(theta), 0.0, 90.0).astype(np.float32),
                                 ref_nii.affine, ref_nii.header), out)
        written["fibreangle"] = out
    if wm_rois:
        src = nib.load(wm_rois)
        lab = src.get_fdata()
        if src.shape != ref_nii.shape:
            lab = resize(nib.Nifti1Image(np.rint(lab).astype(np.float32), src.affine, src.header),
                         np.asarray(ref_nii.header.get_zooms()[:3], float), "nearest").get_fdata()
        out = os.path.join(anat, f"{stem}_desc-wmrois_dseg.nii")
        nib.save(nib.Nifti1Image(np.rint(lab).astype(np.int16), ref_nii.affine, ref_nii.header), out)
        written["wmrois"] = out
    def save_like_ref(name, arr):
        p = os.path.join(anat, f"{stem}_{name}.nii")
        nib.save(nib.Nifti1Image(np.asarray(arr, np.float32), ref_nii.affine, ref_nii.header), p)
        return p

    meta = phantom_metadata(config, maps)
    base = factor.base if isinstance(factor, mesoscopic.CalcificationSignal) else factor
    if config.signal_model == "mesoscopic":
        written["chi_neg_apparent"] = save_like_ref("desc-apparent_Chimap-neg", np.abs(chi_neg_app))
        meta["SignalModel"] = {
            "Model": "mesoscopic", "Table": lut.mode, "LUT": os.path.basename(lut.path),
            "LUTParameters": lut.params, "IronRelaxivity": lut.iron_relaxivity(config.b0),
            "IntrinsicR2": factor.floor_report(seg_sim),
            "ChiNeg": "scored: orientation-independent sheath χ·MVF (= input map); "
                      "desc-apparent: voxel-mean sheath tensor projected on B0 (drives the field)",
            "Chimap": "χ+ + apparent χ-: the total the simulated field is computed from",
        }
        floor = np.zeros(base.mask.shape, np.uint8)
        floor[base.mask] = base.floored
        out = os.path.join(anat, f"{stem}_desc-r2floor_mask.nii")
        nib.save(nib.Nifti1Image(floor, ref_nii.affine, ref_nii.header), out)
        written["r2floor_mask"] = out
    elif config.signal_model == "spheres":
        meta["SignalModel"] = {"Model": "spheres", "Convention": config.sphere_convention,
                               "LUT": os.path.basename(lut.path),
                               "WrapLimitPpm": float(mesoscopic.wrap_limit_ppm(max(config.tes_ms), config.b0)),
                               "Sources": factor.source_report(max(config.tes_ms))}
        flag = np.zeros(base.mask.shape, np.uint8)
        flag[base.mask] = base.source_flag
        out = os.path.join(anat, f"{stem}_desc-sourcerange_mask.nii")
        nib.save(nib.Nifti1Image(flag, ref_nii.affine, ref_nii.header), out)
        written["sourcerange_mask"] = out
    if config.calcification:
        written["chi_calc"] = save_like_ref("desc-calcification_Chimap-neg", np.abs(chi_calc))
        meta["Calcification"] = {
            "ChiNegPpm": CALCIFICATION_CHI_PPM, "ChiPosPpm": 0.0, "Label": CALCIFICATION_LABEL,
            "Source": "QSM Challenge 2.0 head, Marques et al. 2021 (doi:10.1002/mrm.28716) Table 1, Model 1 "
                      "'Calcification' -3.300 ppm; a deviation from Ridani et al.'s table (chipos = chineg = 0)",
            "Map": "desc-calcification_Chimap-neg: |χ-| of the calcification on the output grid (part of Chimap-neg)",
            "Signal": factor.report(seg_sim)}
    if config.chimap_echoes:
        written["chimap_echoes"] = write_chimap_echoes(anat, stem, config, factor)
        meta.setdefault("SignalModel", {})["ChimapEchoes"] = (
            "χ_GT + [STAR(echo i) - STAR_ref(echo i)]: per-echo STAR-QSM (QSM.rs, exact port of "
            "STI Suite 3.0 QSM_star) of the noiseless local phase (macroscopic local field × TE plus the "
            "signal model's intra-voxel phase), Laplacian-unwrapped (STI MRPhaseUnwrap settings), mask "
            "mean removed; STAR_ref = the same processing of a perfectly linear phase (ground-truth "
            "local field × TE; STAR reads only the phase, so it shares the magnitude), so STAR's own "
            "echo dependence cancels and only the tissue's remains")
    out = os.path.join(anat, f"{stem}_chisep.json")
    with open(out, "w") as f:
        json.dump(meta, f, indent=2)
    written["metadata"] = out
    for key, pattern in (("r2prime", "_R2prime.nii*"), ("r2prime_formula", "_desc-formula_R2prime.nii*"),
                         ("r2", "_R2map.nii*")):
        hits = sorted(glob.glob(os.path.join(anat, f"{stem}{pattern}")))
        if hits:
            written[key] = hits[0]
    if factor is not None:
        written["subvoxel_field"] = write_subvoxel_field(bids_dir, config, subject, factor=factor)
    if config.degrade_levels:
        for level, paths in degrade.degrade_bids(bids_dir, config.degrade_levels, subject=subject,
                                                 seed=config.seed).items():
            for key, path in paths.items():
                written[f"degraded{level}_{key}"] = path
    return written


def subvoxel_field(factor, tes_s, b0, R2):
    """Frequency (ppm) that an ideal multi-echo field fit measures in each voxel BEYOND the dipole
    field: the slope through the origin of the intra-voxel phase of a LUT signal model (myelin water,
    iron-sphere and sheath frequency shifts), weighted by |S|^2 (inverse phase variance). Zero
    outside the model's voxels. The ground-truth local field is the dipole field of ``*_Chimap``
    only, so any field step run on the simulated phase sees this on top (degrade.py adds it)."""
    t = np.asarray(tes_s, float)
    mask = factor.mask
    vals = np.stack([factor.gre(te, R2)[1] for te in t], -1)
    ph = np.unwrap(np.concatenate([np.zeros(vals.shape[:-1] + (1,)), np.angle(vals)], -1), axis=-1)[..., 1:]
    w = np.abs(vals) ** 2
    slope = (w * t * ph).sum(-1) / np.maximum((w * t * t).sum(-1), 1e-30)
    out = np.zeros(mask.shape, np.float32)
    out[mask] = slope / (2 * np.pi * degrade.GAMMA_BAR * b0)
    return out


def write_subvoxel_field(bids_dir, config: ChisepConfig, subject="1", factor=None):
    """Write ``*_desc-subvoxel_fieldmap.nii`` (ppm, :func:`subvoxel_field`) for a LUT signal model,
    rebuilding the per-voxel model from the written derivatives (χ+, |χ-|, fibre angle, dseg, R2)
    unless ``factor`` is given. Returns the path, or None for a model without sub-voxel phase."""
    if config.signal_model not in ("mesoscopic", "spheres"):
        return None
    anat = os.path.join(bids_dir, "derivatives", "qsm-forward", f"sub-{subject}", "anat")
    ref = sorted(f for f in glob.glob(os.path.join(anat, "*_Chimap-neg.nii*")) if "_desc-" not in f)[0]
    stem = os.path.basename(ref).split("_Chimap-neg")[0]
    load = lambda name: np.asarray(nib.load(os.path.join(anat, f"{stem}_{name}.nii")).dataobj, float)
    r2_path = os.path.join(anat, f"{stem}_R2map.nii")
    seg = load("dseg")
    R2 = load("R2map") if os.path.exists(r2_path) else np.zeros(seg.shape)
    if factor is None:
        theta = None
        if os.path.exists(os.path.join(anat, f"{stem}_fibreangle.nii")):
            theta = load("fibreangle")
            theta[theta == 0] = np.nan   # written as 0 where there is no fibre direction
        chi_pos, chi_neg = load("Chimap-pos"), -np.abs(load("Chimap-neg"))
        calc_path = os.path.join(anat, f"{stem}_desc-calcification_Chimap-neg.nii")
        chi_calc = -np.abs(load("desc-calcification_Chimap-neg")) if os.path.exists(calc_path) else None
        if chi_calc is not None:
            chi_neg = chi_neg - chi_calc
        factor = signal_factor(config, load_lut(config), chi_pos, chi_neg, fibre_theta(theta, seg), seg)
        if chi_calc is not None:
            factor = mesoscopic.CalcificationSignal(factor, chi_calc, config.dr * (np.abs(chi_pos) + np.abs(chi_neg)),
                                                    config.b0)
    ref_nii = nib.load(ref)
    out = os.path.join(anat, f"{stem}_desc-subvoxel_fieldmap.nii")
    tes = np.asarray(config.tes_ms, float) * 1e-3
    nib.save(nib.Nifti1Image(subvoxel_field(factor, tes, config.b0, R2), ref_nii.affine, ref_nii.header), out)
    return out


def write_chimap_echoes(anat, stem, config: ChisepConfig, factor, tools=None, unwrap="laplacian"):
    """Write ``*_Chimap-echoes.nii`` (4D, ppm) for a LUT-driven phantom (``mesoscopic`` or ``spheres``)
    from the written ground truth (``*_Chimap``, ``*_fieldmap-local``, ``*_mask``, ``*_R2map``) and the
    signal model's per-voxel intra-voxel phase at each echo (``factor.intra_phase``), through
    :func:`qsm_forward.mesoscopic.star_chimap_echoes`. ``tools`` defaults to
    :class:`qsm_forward.mesoscopic.QsmrsTools`."""
    tools = tools or mesoscopic.QsmrsTools()
    load = lambda name: nib.load(os.path.join(anat, f"{stem}_{name}.nii"))
    ref = load("Chimap")
    chi_gt = ref.get_fdata()
    local = load("fieldmap-local").get_fdata()
    mask = load("mask").get_fdata() > 0.5
    if local.shape != factor.mask.shape:
        raise ValueError("chimap_echoes needs the signal simulated on the output grid")
    r2_path = os.path.join(anat, f"{stem}_R2map.nii")
    R2 = load("R2map").get_fdata() if os.path.exists(r2_path) else np.zeros(local.shape)
    tes = np.asarray(config.tes_ms, float)
    intra = factor.intra_phase(tes, R2)
    phases = mesoscopic.echo_local_phases(local, tes, config.b0, intra)
    ref_phases = mesoscopic.echo_local_phases(local, tes, config.b0)
    voxel = np.asarray(ref.header.get_zooms()[:3], float)
    chi_e = mesoscopic.star_chimap_echoes(chi_gt, phases, ref_phases, mask, tes, config.b0, voxel, tools,
                                          unwrap=unwrap)
    out = os.path.join(anat, f"{stem}_Chimap-echoes.nii")
    nib.save(nib.Nifti1Image(np.moveaxis(chi_e, 0, -1).astype(np.float32), ref.affine), out)
    return out
