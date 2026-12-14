"""
Author: Ashley Stewart

Please cite the following work, which provided the original MATLAB implementation
of the base head phantom (total susceptibility, field/signal/relaxation models):

Marques, J. P., et al. (2021). QSM reconstruction challenge 2.0: A realistic in silico head
phantom for MRI data simulation and evaluation of susceptibility mapping procedures.
Magnetic Resonance in Medicine, 86(1), 526-542. https://doi.org/10.1002/mrm.28716.

The chi-separation model implemented here (per-tissue paramagnetic/diamagnetic
susceptibility construction with R1/R2* modulation, white-matter susceptibility
anisotropy, the Dr/R2' relaxivity maps, T2/R2 and 3T-scaling maps, and the
chi-sep-aware GRE signal model) is a Python port of the
Susceptibility-Separation-Phantom
(https://github.com/neuropoly/Susceptibility-Separation-Phantom), MIT licensed,
(c) NeuroPoly 2024. ``generate_chisep_maps`` implements PhantomCreationFunction.m:
wavelet-denoised R1/R2*, per-tissue
``chitemp = R2star2chi*(R2*-mean) + R12chi*(R1-mean)``, the NSTD=3 outlier clamp,
the smooth-probability blend via ``smooth3D``, and the two-model
``Chimap5 = W^4*Chimap3 + (1-W^4)*Chimap4`` field-gradient weighting, building
chi+ and chi- per tissue from the base values. Per-tissue chi+/chi- values
(CHISEP_TISSUE_PARAMS), white-matter tract anisotropy values
(WM_TRACT_ANISOTROPY_PARAMS), and the Dr relaxivities are taken from that
phantom's data/chimodel/SusceptibilityValues.mat, PhantomCreation.m and
calculate_Dr.m. Please additionally cite:

Ridani, D., De Leener, B., & Alonso-Ortiz, E. (2026). A realistic in-silico brain
phantom for quantifying susceptibility anisotropy-induced error in susceptibility
separation. Magnetic Resonance in Medicine. https://doi.org/10.1002/mrm.70468

You may also cite the repository https://github.com/astewartau/qsm-forward.

"""

from dipy.denoise.gibbs import gibbs_removal
from nilearn.image import resample_img
from scipy.ndimage import gaussian_filter

import json
import os

from .checks import InputError, check_acquisition, recording_files
import nibabel as nib
import numpy as np
from importlib.metadata import version as _get_version
import site
import datetime


# Per-tissue chi-separation parameters (FAITHFUL to Ridani et al. 2026).
# For each tissue label:
#   (chipos, chineg, R12chipos, R2star2chipos, R12chineg, R2star2chineg)
#     chipos/chineg      : base paramagnetic/diamagnetic susceptibility (ppm)
#     R12chi*, R2star2chi*: per-tissue R1 / R2* modulation coefficients that add
#                           anatomically-valid intra-tissue texture (Marques-style):
#                             chi_component = base + R2star2chi*(R2*-mean) + R12chi*(R1-mean)
#
# ALL values are the AUTHORITATIVE per-tissue values from the
# Susceptibility-Separation-Phantom (Ridani, De Leener & Alonso-Ortiz, 2026; MIT,
# (c) NeuroPoly 2024), extracted at full precision from the `label` struct array in
#   data/chimodel/SusceptibilityValues.mat
# (fields: chipos, chineg, R12chipos, R2star2chipos, R12chineg, R2star2chineg).
# The label indices align 1:1 with SegmentedModel / label.json (1=Caudate ...
# 16=Calcification).
#
# chi_total(tissue) = chipos + chineg (PhantomCreationFunction.m "Create Chi total").
# chi+ and chi- are built per tissue from these base values plus the R1/R2*
# modulation coefficients above (see generate_chisep_maps).
CHISEP_TISSUE_PARAMS = {
    1:  (0.05265,      -0.00865,      -0.0119,    0.0011,                 -0.0119,    0.0),                     # Caudate nucleus
    2:  (0.143722992,  -0.013222992,  -0.0257,    0.0008428,              -0.0257,    0.0),                     # Globus pallidus
    3:  (0.047061074,  -0.009061074,  -0.0249,    0.0019,                  0.0249,    0.0),                     # Putamen
    4:  (0.110905893,  -0.010905893,  -0.0444,    0.00178,                -0.0444,    0.00178),                 # Red nucleus
    5:  (0.168411781,  -0.016411781,  -0.0639,    0.0017077,              -0.0639,    0.0017077),               # Dentate nucleus
    6:  (0.122433878,  -0.011433878,  -0.075,     0.0014913,              -0.075,     0.0014913),               # Substantia nigra & subthalamic nucleus
    7:  (0.050903658,  -0.030903658,  -0.0861799, 0.0012748418375849724,  -0.0861799, 0.0012748418375849724),  # Thalamus
    8:  (0.0059,       -0.0359,       -0.078,     0.0,                    -0.078,     0.0011),                   # White matter
    9:  (0.039182053,  -0.019182053,  -0.0947979, 0.001402326044626534,   -0.0947979, 0.001402326044626534),   # Gray matter
    10: (0.027511641,  -0.008511641,  -0.0063624, 6.671431037830189e-05,  -0.0063624, 6.671431037830189e-05),  # CSF
    11: (0.19,          0.0,          -0.0582219, 4.701104626292363e-05,  -0.0582219, 4.701104626292363e-05),   # Blood — deoxyhemoglobin
    12: (0.038,        -0.019,         0.0,       0.0,                     0.0,       0.0),                      # Fat
    13: (-2.1,         -4.2,           1.2690799849224277e-05, 2.8707299293273536e-07, 1.2690799849224277e-05, 2.8707299293273536e-07),  # Bone
    14: (18.4,         -9.2,          -3.100334140526684e-07, 3.241496404626787e-09, -3.100334140526684e-07, 3.241496404626787e-09),     # Air
    15: (0.0,           0.0,          -1.5497382264584303e-05, 4.508940776304371e-07, -1.5497382264584303e-05, 4.508940776304371e-07),   # Muscle
    16: (0.0,           0.0,           0.0,       0.0,                     0.0,       0.0),                      # Calcification
}

# Calcification (label 16). Ridani et al.'s SusceptibilityValues.mat sets chipos = chineg = 0 for it
# (their PhantomCreationFunction.m loops over all 16 labels, so their published phantom has no
# calcification either), and CHISEP_TISSUE_PARAMS above keeps that table as published. The QSM
# Challenge 2.0 head the chi-sep phantoms are built on does have one: Marques et al. 2021
# (doi:10.1002/mrm.28716), Table 1, "Calcification": mean susceptibility -3.300 ppm in Model 1 (the
# model with the calcification, SIM2; Model 2 sets it to 0.019 ppm, i.e. no calcification), made
# piece-wise constant (Sec. 2.4: no susceptibility map outside the brain to derive a texture from).
# Restoring it is a documented DEVIATION from Ridani's table: a purely diamagnetic source,
# chi- = -3.3 ppm, chi+ = 0, no R1/R2* modulation (piece-wise constant, as in the challenge).
# Label 16 takes the non-brain branch of the build (prob-weighted, no smoothing of its own), so a
# calcification voxel gets (1 - smoothed brain-tissue probability) x -3.3 ppm, as in the
# challenge's own ChiModelMIX.nii (median -2.66 ppm over the 72 native voxels there).
# :func:`chisep_tissue_params` applies it; qsm_forward.chisep switches it on per preset
# (``ChisepConfig.calcification``) and keeps the Ridani presets as published.
CALCIFICATION_LABEL = 16
CALCIFICATION_CHI_PPM = -3.3


def chisep_tissue_params(calcification=False):
    """Per-tissue chi-sep parameters: CHISEP_TISSUE_PARAMS (Ridani et al. 2026, as published), with the
    calcification restored as a chi- source of CALCIFICATION_CHI_PPM (Marques et al. 2021, Table 1)
    when ``calcification`` is True."""
    params = dict(CHISEP_TISSUE_PARAMS)
    if calcification:
        params[CALCIFICATION_LABEL] = (0.0, CALCIFICATION_CHI_PPM, 0.0, 0.0, 0.0, 0.0)
    return params

# -----------------------------------------------------------------------------
# Susceptibility -> R2' relaxivity ("magnitude decay kernel", D_r).
#
# In the static-dephasing regime (Yablonskiy & Haacke, 1994), reversible
# transverse relaxation depends on the magnitude of the susceptibility-induced
# field perturbation, not its sign. A single spatially-invariant kernel then
# relates R2' to the absolute susceptibility of both source types:
#
#     R2' = D_r * (|chi_pos| + |chi_neg|)
#
# so paramagnetic (iron) and diamagnetic (myelin) sources share one relaxivity.
# DR_KERNEL = 137 Hz/ppm is the empirically calibrated value of Shin et al.
# (NeuroImage 2021); the COSMOS-referenced value of 114 Hz/ppm (chi-sepnet) is an
# equivalent single-kernel estimate that differs by the QSM algorithm used to
# calibrate it.
#
# generate_dr_maps_ridani() provides the alternative source-dependent,
# orientation-dependent relaxivities (D_r+ spherical, D_r- cylindrical sin^2(θ);
# Yablonskiy & Haacke 1994, as used by Ridani et al. 2026), which generate_r2prime
# and generate_bids accept as spatially-varying maps. A scalar split (distinct
# D_r+/D_r-) is also available via the ``dr_neg`` argument.
# -----------------------------------------------------------------------------
DR_KERNEL = 137.0  # Hz/ppm; single-kernel susceptibility->R2' relaxivity (Shin et al. 2021, NeuroImage 240:118371)

# Per-tissue T2 values at 7T in milliseconds.
# Values from Kumar et al. (2011, 2012) J Magn Reson Imaging, scaled to 7T.
# Used by generate_t2_map() for simulating R2 maps.
T2_TISSUE_PARAMS_7T = {
    1:  57.46,   # Caudate nucleus
    2:  41.47,   # Globus pallidus
    3:  50.44,   # Putamen
    4:  44.07,   # Red nucleus
    5:  71.71,   # Dentate nucleus
    6:  47.255,  # Substantia nigra
    7:  56.62,   # Thalamus
    8:  45.54,   # White matter
    9:  84.71,   # Gray matter
    10: 1029.6,  # CSF
    11: 97.5,    # Blood
}

# Per-tissue R1 scaling factors for 7T-to-3T conversion.
# R1_3T = R1_7T / factor for each tissue label.
# From NeuroPoly Susceptibility-Separation-Phantom Map_creation_3T.m.
R1_3T_DIVISION_FACTORS = {
    1:  0.75929,  # Caudate
    2:  0.73274,  # Globus pallidus
    3:  0.74212,  # Putamen
    4:  0.65,     # Red nucleus
    5:  0.65,     # Dentate nucleus
    6:  0.65,     # Substantia nigra
    7:  0.73898,  # Thalamus
    8:  0.72472,  # White matter
    9:  0.73648,  # Gray matter
    10: 1.0051,   # CSF
    11: 0.75672,  # Blood
}

# White matter susceptibility anisotropy parameters (per WM tract).
# For each WM-tract label in white_matter_mask.nii.gz: (delta_chi, chi_0) in ppm,
# where the apparent (orientation-dependent) diamagnetic susceptibility is
#   chi_neg_aniso = delta_chi * cos^2(theta) + chi_0
# and theta is the angle between the fibre orientation (V1) and B0.
#
# delta_chi (= chi_parallel - chi_perp) and chi_0 are the per-WM-tract values from
# the Susceptibility-Separation-Phantom (Ridani, De Leener & Alonso-Ortiz, 2026;
# MIT, (c) NeuroPoly 2024), Table 1 of that phantom's README, encoded numerically
# in PhantomCreation.m as:
#   deltaX_values = [0.032, 0.024, 0.014, 0.016, 0.016, 0.005, 0.008, 0.006, -0.015, -0.015, 0.0091]
#   Xzero_values  = [-0.0512,-0.0522,-0.0382,-0.0512,-0.0592,-0.0442,-0.0542,-0.0462,-0.0382,-0.0372,-0.0385]
# applied over white_matter_mask labels 1..11. WM_TRACT_ANISOTROPY_PARAMS below is
# a labelled view of these values; WM_TRACT_ANISOTROPY_ARRAYS is the index-keyed
# (label 1..11) form used by apply_wm_anisotropy, which applies them per-tract over
# the supplied white_matter_mask as in PhantomCreation.m.
WM_TRACT_ANISOTROPY_PARAMS = {
    'body_corpus_callosum':            (0.032, -0.0512),
    'splenium_corpus_callosum':        (0.024, -0.0522),
    'genu_corpus_callosum':            (0.014, -0.0382),
    'anterior_limb_internal_capsule':  (0.016, -0.0512),
    'posterior_thalamic_radiations':   (0.016, -0.0592),
    'superior_corona_radiata':         (0.005, -0.0442),
    'posterior_corona_radiata':        (0.008, -0.0542),
    'anterior_corona_radiata':         (0.006, -0.0462),
    'posterior_limb_internal_capsule': (-0.015, -0.0382),
    'superior_longitudinal_fascicle':  (-0.015, -0.0372),
    'tract_11':                        (0.0091, -0.0385),
}

# Index-keyed (white_matter_mask label 1..11 -> (delta_chi, chi_0)) view of the
# authoritative deltaX_values/Xzero_values arrays from PhantomCreation.m.
WM_TRACT_ANISOTROPY_ARRAYS = {
    1:  (0.032, -0.0512),
    2:  (0.024, -0.0522),
    3:  (0.014, -0.0382),
    4:  (0.016, -0.0512),
    5:  (0.016, -0.0592),
    6:  (0.005, -0.0442),
    7:  (0.008, -0.0542),
    8:  (0.006, -0.0462),
    9:  (-0.015, -0.0382),
    10: (-0.015, -0.0372),
    11: (0.0091, -0.0385),
}


def is_editable_package(package_name):
    """
    Determine if a package was installed in "editable" mode.
    
    :param package_name: The name of the package.
    :return: True if the package was installed in editable mode, False otherwise.
    """
    
    # Get the site-packages directory
    site_packages = site.getsitepackages()[0]
    
    # Look for the package's metadata directory
    for item in os.listdir(site_packages):
        if item.startswith(package_name) and item.endswith(".egg-link"):
            return True
        if item.startswith(package_name) and item.endswith(".dist-info"):
            dist_info_dir = os.path.join(site_packages, item)
            direct_url_path = os.path.join(dist_info_dir, "direct_url.json")
            
            # If direct_url.json exists, parse it and check for "editable"
            if os.path.exists(direct_url_path):
                with open(direct_url_path, 'r') as f:
                    data = json.load(f)
                    return data.get("editable", False)
    
    return False

def get_version():
    return f"{_get_version('qsm-forward')}" + (" (linked installation)" if is_editable_package('qsm-forward') else "")

class TissueParams:
    """
    A class used to represent tissue parameters.

    Attributes
    ----------
    root_dir : str or None
        The path to the root directory containing the tissue parameter files.
    chi_path : str or ndarray
        The path to the Chi file or a 3D numpy array containing Chi values.
    M0_path : str or ndarray
        The path to the M0 file or a 3D numpy array containing M0 values.
    R1_path : str or ndarray
        The path to the R1 file or a 3D numpy array containing R1 values.
    R2star_path : str or ndarray
        The path to the R2* file or a 3D numpy array containing R2* values.
    mask_path : str or ndarray
        The path to the brain mask file or a 3D numpy array containing brain mask values.
    seg_path : str or ndarray
        The path to the segmentation file or a 3D numpy array containing segmentation values.
    chi_pos : str or ndarray or None
        Optional path or array for paramagnetic susceptibility (chi+, >= 0).
        If None, derived from chi as max(0, chi).
    chi_neg : str or ndarray or None
        Optional path or array for diamagnetic susceptibility (chi-, <= 0).
        If None, derived from chi as min(0, chi).
    maps_B0 : float or None
        Field strength (T) at which the R1 and R2* maps were measured. The bundled head phantom's maps
        are 7 T: with maps_B0=7 and a 3 T simulation, generate_bids scales them to 3 T as the
        reference does (scale_maps_to_3t: R2* x 0.5, R1 per tissue). None (default): used as given.
    chisep_tissue_params : dict or None
        Per-tissue parameters of the chi-sep build (generate_chisep_maps); None is
        CHISEP_TISSUE_PARAMS (Ridani et al. 2026 as published, no calcification).
        ``chisep_tissue_params(calcification=True)`` restores the calcification.
    """

    def __init__(
            self,
            root_dir = "",
            chi = "chimodel/ChiModelMIX.nii",
            M0 = "maps/M0.nii.gz",
            R1 = "maps/R1.nii.gz",
            R2star = "maps/R2star.nii.gz",
            mask = "masks/BrainMask.nii.gz",
            seg = "masks/SegmentedModel.nii.gz",
            chi_pos = None,
            chi_neg = None,
            voxel_size = None,
            apply_mask = False,
            v1 = "maps/V1.nii.gz",
            R2 = None,
            angle_map = None,
            raw_field = "raw/rawField.nii.gz",
            high_grad = "masks/highgrad.nii.gz",
            white_matter_mask = "masks/white_matter_mask.nii.gz",
            chisep_anisotropy = False,
            chisep_apply_brain_mask = True,
            chisep_tissue_params = None,
            maps_B0 = None,
    ):
        root_dir = os.path.expanduser(root_dir or "")      # "~/data" as in the README
        if isinstance(chi, str) and not os.path.exists(os.path.join(root_dir, chi)):
            raise InputError(f"no susceptibility map at {os.path.join(root_dir, chi)}. "
                             + (f"Is {root_dir} the head phantom folder (it holds chimodel/, maps/ and masks/; "
                                "request the data from https://doi.org/10.34973/m20r-jt17)?" if root_dir else
                                "Give chi as an array or an existing file."))
        self._chi = os.path.join(root_dir, chi) if isinstance(chi, str) and os.path.exists(os.path.join(root_dir, chi)) else chi if not isinstance(chi, str) else None
        self._M0 = os.path.join(root_dir, M0) if isinstance(M0, str) and os.path.exists(os.path.join(root_dir, M0)) else M0 if not isinstance(M0, str) else None
        self._R1 = os.path.join(root_dir, R1) if isinstance(R1, str) and os.path.exists(os.path.join(root_dir, R1)) else R1 if not isinstance(R1, str) else None
        self._R2star = os.path.join(root_dir, R2star) if isinstance(R2star, str) and os.path.exists(os.path.join(root_dir, R2star)) else R2star if not isinstance(R2star, str) else None
        self._mask = os.path.join(root_dir, mask) if isinstance(mask, str) and os.path.exists(os.path.join(root_dir, mask)) else mask if not isinstance(mask, str) else None
        self._seg = os.path.join(root_dir, seg) if isinstance(seg, str) and os.path.exists(os.path.join(root_dir, seg)) else seg if not isinstance(seg, str) else None
        self._chi_pos = os.path.join(root_dir, chi_pos) if isinstance(chi_pos, str) and os.path.exists(os.path.join(root_dir, chi_pos)) else chi_pos if not isinstance(chi_pos, str) else None
        self._chi_neg = os.path.join(root_dir, chi_neg) if isinstance(chi_neg, str) and os.path.exists(os.path.join(root_dir, chi_neg)) else chi_neg if not isinstance(chi_neg, str) else None
        self._v1 = os.path.join(root_dir, v1) if isinstance(v1, str) and os.path.exists(os.path.join(root_dir, v1)) else v1 if not isinstance(v1, str) else None
        self._R2 = os.path.join(root_dir, R2) if isinstance(R2, str) and os.path.exists(os.path.join(root_dir, R2)) else R2 if not isinstance(R2, str) else None
        self._angle_map = os.path.join(root_dir, angle_map) if isinstance(angle_map, str) and os.path.exists(os.path.join(root_dir, angle_map)) else angle_map if not isinstance(angle_map, str) else None
        # Extra maps for the chi-sep build. String paths are
        # resolved relative to root_dir if they exist; otherwise kept as the raw
        # value (arrays) or set to None (missing optional path). Missing required
        # maps are reported by _compute_chisep_maps, not silently defaulted.
        self._raw_field = os.path.join(root_dir, raw_field) if isinstance(raw_field, str) and os.path.exists(os.path.join(root_dir, raw_field)) else raw_field if not isinstance(raw_field, str) else None
        self._high_grad = os.path.join(root_dir, high_grad) if isinstance(high_grad, str) and os.path.exists(os.path.join(root_dir, high_grad)) else high_grad if not isinstance(high_grad, str) else None
        self._white_matter_mask = os.path.join(root_dir, white_matter_mask) if isinstance(white_matter_mask, str) and os.path.exists(os.path.join(root_dir, white_matter_mask)) else white_matter_mask if not isinstance(white_matter_mask, str) else None
        self._chisep_anisotropy = chisep_anisotropy
        self._chisep_apply_brain_mask = chisep_apply_brain_mask
        self._chisep_tissue_params = chisep_tissue_params
        self._apply_mask = apply_mask
        self._maps_B0 = maps_B0
        # R1 and R2* read from the 2019 head phantom's own files (measured at 7 T)
        self._head_phantom_maps = bool(root_dir) and (
            (isinstance(R1, str) and R1 == "maps/R1.nii.gz" and self._R1 is not None)
            or (isinstance(R2star, str) and R2star == "maps/R2star.nii.gz" and self._R2star is not None))
        self._voxel_size = voxel_size
        self._affine = None

    def set_affine(self, affine):
        self._affine = affine

    @property
    def source_affine(self):
        """The affine of the χ input itself (identity for an array), ignoring :meth:`set_affine`."""
        if isinstance(self._chi, str):
            return nib.load(self._chi).affine
        return np.eye(4)

    def _raw_chi_nonzero(self):
        chi = self._load(self._chi).get_fdata() if isinstance(self._chi, str) else np.asarray(self._chi)
        return np.array(chi != 0)

    def _load(self, nii_path):
        nii = nib.load(nii_path)
        if self._affine is not None:
            nii = nib.Nifti1Image(dataobj=nii.get_fdata(), affine=self._affine, header=nii.header)
        return nii

    @property
    def voxel_size(self):
        if self._voxel_size is not None:
            return self._voxel_size
        zooms = self.nii_header.get_zooms()
        return zooms if len(zooms) == 3 else np.array([zooms[0] for i in range(3)])

    @property
    def nii_header(self):
        if isinstance(self._chi, str):
            return self._load(self._chi).header
        header = nib.Nifti1Header()
        header.set_data_shape(self._chi.shape)
        return header
    
    @property
    def nii_affine(self):
        if self._affine is not None:
            return self._affine
        if isinstance(self._chi, str):
            return self._load(self._chi).affine
        return np.eye(4)

    def _do_apply_mask(self, nii): return nib.Nifti1Image(dataobj=nii.get_fdata() * self.mask.get_fdata(), affine=self.nii_affine, header=nii.header) if self._apply_mask else nii

    @property
    def chi(self): return self._do_apply_mask(self._load(self._chi) if isinstance(self._chi, str) else nib.Nifti1Image(self._chi, affine=self.nii_affine, header=self.nii_header))

    @property
    def mask(self): return self._load(self._mask) if isinstance(self._mask, str) else nib.Nifti1Image(self._mask if self._mask is not None else self._raw_chi_nonzero(), affine=self.nii_affine, header=self.nii_header)

    @property
    def M0(self): return self._do_apply_mask(self._load(self._M0) if isinstance(self._M0, str) else nib.Nifti1Image(self._M0 if self._M0 is not None else np.array(self.mask.get_fdata() * 1), affine=self.nii_affine, header=self.nii_header))

    @property
    def R1(self): return self._do_apply_mask(self._load(self._R1) if isinstance(self._R1, str) else nib.Nifti1Image(self._R1 if self._R1 is not None else np.array(self.mask.get_fdata() * 1), affine=self.nii_affine, header=self.nii_header))
    
    @property
    def R2star(self): return self._do_apply_mask(self._load(self._R2star) if isinstance(self._R2star, str) else nib.Nifti1Image(self._R2star if self._R2star is not None else np.array(self.mask.get_fdata() * 50), affine=self.nii_affine, header=self.nii_header))
    
    @property
    def seg(self): return self._load(self._seg) if isinstance(self._seg, str) else nib.Nifti1Image(self._seg if self._seg is not None else self.mask.get_fdata(), affine=self.nii_affine, header=self.nii_header)

    @property
    def v1(self):
        if self._v1 is None:
            return None
        return self._load(self._v1) if isinstance(self._v1, str) else nib.Nifti1Image(self._v1, affine=self.nii_affine, header=self.nii_header)

    @property
    def R2(self):
        if self._R2 is None:
            return None
        return self._do_apply_mask(self._load(self._R2) if isinstance(self._R2, str) else nib.Nifti1Image(self._R2, affine=self.nii_affine, header=self.nii_header))

    @property
    def angle_map(self):
        if self._angle_map is None:
            return None
        return self._load(self._angle_map) if isinstance(self._angle_map, str) else nib.Nifti1Image(self._angle_map, affine=self.nii_affine, header=self.nii_header)

    @property
    def raw_field(self):
        if self._raw_field is None:
            return None
        return self._load(self._raw_field) if isinstance(self._raw_field, str) else nib.Nifti1Image(self._raw_field, affine=self.nii_affine, header=self.nii_header)

    @property
    def high_grad(self):
        if self._high_grad is None:
            return None
        return self._load(self._high_grad) if isinstance(self._high_grad, str) else nib.Nifti1Image(self._high_grad, affine=self.nii_affine, header=self.nii_header)

    @property
    def white_matter_mask(self):
        if self._white_matter_mask is None:
            return None
        return self._load(self._white_matter_mask) if isinstance(self._white_matter_mask, str) else nib.Nifti1Image(self._white_matter_mask, affine=self.nii_affine, header=self.nii_header)

    def _compute_chisep_maps(self):
        """Build and cache chi+ / chi- maps via generate_chisep_maps.

        Requires the R1, R2*, raw field and high-gradient maps (and, for
        anisotropy, V1 + white_matter_mask). Missing required maps raise a clear
        error naming the file — there is no silent fallback.
        """
        missing = []
        if self.raw_field is None:
            missing.append("raw_field (masks/raw/rawField.nii.gz)")
        if self.high_grad is None:
            missing.append("high_grad (masks/highgrad.nii.gz)")
        anisotropy = bool(self._chisep_anisotropy)
        if anisotropy:
            if self.v1 is None:
                missing.append("v1 (maps/V1.nii.gz)")
            if self.white_matter_mask is None:
                missing.append("white_matter_mask (masks/white_matter_mask.nii.gz)")
        if missing:
            raise FileNotFoundError(
                "generate_chisep_maps needs these maps, "
                "which are missing: " + ", ".join(missing)
            )

        seg_data = self.seg.get_fdata()
        mask_data = self.mask.get_fdata()
        R1_data = self.R1.get_fdata()
        R2star_data = self.R2star.get_fdata()
        raw_field_data = self.raw_field.get_fdata()
        high_grad_data = self.high_grad.get_fdata()
        v1_data = self.v1.get_fdata() if (anisotropy and self.v1 is not None) else None
        wm_tract_data = self.white_matter_mask.get_fdata() if (anisotropy and self.white_matter_mask is not None) else None

        cp, cn = generate_chisep_maps(
            seg=seg_data, mask=mask_data, R1=R1_data, R2star=R2star_data,
            raw_field=raw_field_data, high_grad=high_grad_data,
            voxel_size=self.voxel_size,
            v1_map=v1_data, wm_tract_mask=wm_tract_data, anisotropy=anisotropy,
            apply_brain_mask=bool(self._chisep_apply_brain_mask),
            tissue_params=self._chisep_tissue_params,
        )
        self._cached_chi_pos = nib.Nifti1Image(cp, affine=self.nii_affine, header=self.nii_header)
        self._cached_chi_neg = nib.Nifti1Image(cn, affine=self.nii_affine, header=self.nii_header)

    @property
    def chi_pos(self):
        if self._chi_pos is not None:
            nii = self._do_apply_mask(self._load(self._chi_pos) if isinstance(self._chi_pos, str) else nib.Nifti1Image(self._chi_pos, affine=self.nii_affine, header=self.nii_header))
            return nii
        # Use tissue-informed splitting (cached)
        if not hasattr(self, '_cached_chi_pos'):
            self._compute_chisep_maps()
        return self._cached_chi_pos

    @property
    def chi_neg(self):
        if self._chi_neg is not None:
            nii = self._do_apply_mask(self._load(self._chi_neg) if isinstance(self._chi_neg, str) else nib.Nifti1Image(self._chi_neg, affine=self.nii_affine, header=self.nii_header))
            return nii
        # Use tissue-informed splitting (cached)
        if not hasattr(self, '_cached_chi_neg'):
            self._compute_chisep_maps()
        return self._cached_chi_neg


class ReconParams:
    """
    A class used to represent reconstruction parameters.

    Attributes
    ----------
    subject : str
        The ID of the subject.
    session : str
        The ID of the session.
    acq : str
        The acquisition name.
    run : int
        The run number.
    TR : float
        Repetition time (in seconds).
    TEs : np.array
        Echo times (in seconds).
    flip_angle : int
        Flip angle (in degrees).
    B0 : int
        Magnetic field strength (in Tesla).
    B0_dir : np.array
        B0 field direction.
    phase_offset : int
        Phase offset (in radians).
    generate_phase_offset : bool
        Boolean to control phase offset generation.
    generate_shim_field : bool
        Boolean to control shim field generation.
    voxel_size : np.array
        Voxel size (in mm). Along the slice axis this is the slice thickness; the
        slice-to-slice pitch is larger when slice_gap is set.
    slice_gap : float
        Gap (in mm) between the excited slabs of consecutive slices, for simulating a 2D
        multi-slice acquisition. Default 0 (contiguous slices). A non-zero gap makes the
        sampled volume non-contiguous, which invalidates the FFT-based dipole kernel - the
        point of generating it is to check that downstream tools refuse such data.
    slice_phase_offsets : None or str or array-like
        Per-slice receive phase offsets, the defining artifact of 2D multi-slice: None for
        none, 'random' for independent offsets, 'interleaved' for a two-value alternating
        pattern, or an explicit sequence of offsets in radians. The offsets are
        echo-independent, so they land in the intercept of a phase-vs-TE fit.
    slice_phase_offset_amplitude : float
        Amplitude (in radians) of the generated slice phase offsets. Default pi.
    slice_axis : int
        Axis slices are stacked along. Default 2.
    peak_snr : float
        Peak signal-to-noise ratio.
    random_seed : int
        Random seed to use for noise.
    suffix : string
        The BIDS-compliant suffix that defines the weighting of the images (e.g. T1w, T2starw, PD).
    save_phase : bool
        Boolean to control whether phase images are saved.
    se_TR : float
        Repetition time (in seconds) for the spin-echo acquisition. Default is 1.0.
    se_TEs : np.array
        Echo times (in seconds) for the spin-echo acquisition. Default is a
        4-echo train spanning brain T2 (10-70 ms).
    """

    def __init__(
            self,
            subject="1",
            session=None,
            acq=None,
            run=None,
            TR=50e-3,
            TEs=np.array([ 4e-3, 12e-3, 20e-3, 28e-3 ]),
            flip_angle=15,
            B0=7,
            B0_dir=np.array([0, 0, 1]),
            phase_offset=0,
            generate_phase_offset=True,
            generate_shim_field=True,
            voxel_size=np.array([1.0, 1.0, 1.0]),
            slice_gap=0.0,
            slice_phase_offsets=None,
            slice_phase_offset_amplitude=np.pi,
            slice_axis=2,
            peak_snr=np.inf,
            random_seed=None,
            suffix=None,
            save_phase=True,
            se_TR=1.0,
            se_TEs=np.array([ 10e-3, 30e-3, 50e-3, 70e-3 ])
        ):
        self.subject = subject
        self.session = session
        self.acq = acq
        self.run = run
        self.TR = TR
        self.TEs = TEs
        self.flip_angle = flip_angle
        self.B0 = B0
        self.B0_dir = _unit(B0_dir)        # a direction: [0, 0, 2] and [0, 0, 1] are the same
        self.phase_offset = phase_offset
        self.generate_phase_offset = generate_phase_offset
        self.generate_shim_field = generate_shim_field
        self.voxel_size = voxel_size
        self.slice_gap = slice_gap
        self.slice_phase_offsets = slice_phase_offsets
        self.slice_phase_offset_amplitude = slice_phase_offset_amplitude
        self.slice_axis = slice_axis
        self.peak_snr = peak_snr
        self.random_seed = random_seed
        self.save_phase = save_phase
        self.se_TR = se_TR
        self.se_TEs = np.asarray(se_TEs)
        self.suffix = suffix
        if suffix is None:
            self.suffix = "MEGRE" if len(TEs) > 1 else "T2starw"

def rotation_matrix_from_vectors(vec1, vec2):
    """ Compute the rotation matrix that aligns vec1 to vec2 """
    a, b = (vec1 / np.linalg.norm(vec1)).reshape(3), (vec2 / np.linalg.norm(vec2)).reshape(3)
    v = np.cross(a, b)
    c = np.dot(a, b)
    s = np.linalg.norm(v)
    
    # Check if vectors are nearly parallel
    if np.isclose(s, 0):
        return np.eye(3)
    
    kmat = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    rotation_matrix = np.eye(3) + kmat + kmat.dot(kmat) * ((1 - c) / (s ** 2))
    
    return rotation_matrix

def adjust_affine_for_B0_direction(affine, B0_dir, shape=None):
    """Affine to write for a simulation whose B0 lies along ``B0_dir`` in the array's own (physical)
    axes, so that a reader taking B0 as the world z axis finds that direction.

    The input's rotation R0 (the affine's columns divided by the voxel sizes) maps ``B0_dir`` to the
    world direction w = R0 b; the output is rotated in world space by the smallest rotation Q taking
    w to z: A' = Q A, so the voxel sizes and any obliquity of the input are kept and only the
    orientation relative to B0 changes. With ``shape`` the rotation is about the centre of the field
    of view (so the volume stays where it was); otherwise about the world origin. Raises for a
    sheared affine (columns not orthogonal), which has no single B0 direction per voxel axis."""
    affine = np.asarray(affine, dtype=float)
    M = affine[:3, :3]
    vox = np.linalg.norm(M, axis=0)
    R0 = M / vox
    if not np.allclose(R0.T @ R0, np.eye(3), atol=1e-4):
        raise ValueError("the input affine is sheared; B0 direction is undefined per voxel axis")
    w = R0 @ _unit(B0_dir)
    Q = rotation_matrix_from_vectors(w, np.array([0.0, 0.0, 1.0]))
    out = np.eye(4)
    out[:3, :3] = Q @ M
    if shape is None:
        out[:3, 3] = Q @ affine[:3, 3]
    else:
        c = (np.asarray(shape[:3], float) - 1) / 2.0
        p = M @ c + affine[:3, 3]            # world position of the centre voxel, kept fixed
        out[:3, 3] = p - out[:3, :3] @ c
    return out

def generate_bids(tissue_params: TissueParams, recon_params: ReconParams, bids_dir, save_chi=True, save_mask=True, save_segmentation=True, save_field=False, save_shimmed_field=False, save_shimmed_offset_field=False, save_chi_pos=False, save_chi_neg=False, save_r2prime=False, dr=DR_KERNEL, dr_neg=None, dr_pos_map=None, dr_neg_map=None, chisep_signal=False, chisep_multicompartment=False, chisep_hc_b0=None, anisotropy=False, save_r2=False, save_dr_pos=False, save_dr_neg=False, save_t2=False, save_se=False, r2prime_source="formula", signal_factor=None, overwrite=False):
    """
    Simulate T2*-weighted magnitude and phase images and save the outputs in the BIDS-compliant format.

    This function simulates a T2*-weighted MRI signal based on a ground truth susceptibility map,
    and saves the outputs (images, JSON headers) in the BIDS-compliant format in the specified
    directory.

    Parameters
    ----------
    tissue_params : TissueParams
        Provides paths to different tissue parameter files or the 3D numpy arrays themselves.
    recon_params : ReconParams
        Provides parameters for the simulated reconstruction.
    bids_dir : str
        The directory where the BIDS-formatted outputs will be saved.
    save_chi : bool
        Whether to save the cropped chi map to the BIDS directory. Default is True.
    save_mask : bool
        Whether to save the cropped mask to the BIDS directory. Default is True.
    save_segmentation : bool
        Whether to save the cropped segmentation to the BIDS directory. Default is True.
    save_field : bool
        Whether to save the cropped field map to the BIDS directory. Default is False.
    save_shimmed_field : bool
        Whether to save the cropped and shimmed field map to the BIDS directory. Default is False.
    save_shimmed_offset_field : bool
        Whether to save the cropped, shimmed and offset field map to the BIDS directory. Default is False.
    save_chi_pos : bool
        Whether to save the paramagnetic susceptibility map (chi+). Default is False.
    save_chi_neg : bool
        Whether to save the diamagnetic susceptibility map (chi-). Default is False.
    save_r2prime : bool
        Whether to save the R2' map computed from chi+ and chi-. Default is False.
    dr : float
        Magnitude decay kernel in Hz/ppm relating |chi| to R2' (single kernel for
        both source types; see the DR_KERNEL note). Default is DR_KERNEL (137.0).
    dr_neg : float or None
        Optional separate diamagnetic relaxivity in Hz/ppm. None (default) uses the
        single kernel ``dr`` for both source types; pass a value to opt into a
        non-standard split model for the R2' map AND the chi-sep signal.
    dr_pos_map, dr_neg_map : numpy.ndarray or None
        Optional caller-supplied spatially-varying paramagnetic/diamagnetic relaxivity
        maps (Hz/ppm), e.g. an anisotropic (orientation-dependent) split Dr. When given
        they take precedence over the scalar ``dr``/``dr_neg`` and over the built-in
        ``anisotropy`` path, and drive both the shipped R2' map and the GRE signal decay
        so the two are consistent. Either may be None to keep the scalar kernel for that
        source type.
    save_se : bool
        Whether to save a simulated multi-echo spin-echo (SE) acquisition, whose
        magnitude decays with R2 (not R2*). Enables deriving R2' = R2* - R2 from
        an SE/GRE pair. Uses recon_params.se_TR and recon_params.se_TEs. Default
        is False.
    signal_factor : object or None
        A per-voxel signal model that replaces the chi-sep decay envelope where it applies
        (e.g. :class:`qsm_forward.mesoscopic.MesoscopicSignal`). ``signal_factor.gre(TE, R2)``
        returns ``(mask, complex values)`` for the GRE and ``signal_factor.se(TE, R2)``
        ``(mask, magnitude factor)`` or None for the spin echo; the macroscopic field phase and
        steady-state weighting are applied on top, and the chi-sep model stays elsewhere.
        Implies ``chisep_signal``.
    r2prime_source : {"formula", "fitted"}
        What the saved ``*_R2prime.nii`` holds when ``save_r2prime``. "formula"
        (default) is the R2' the generator imposes (Dr+|chi+| + Dr-|chi-|, or the
        multicompartment white-matter equivalent). "fitted" is what an R2* - R2
        pipeline measures from the simulated data: mono-exponential (log-linear)
        fits of the noiseless GRE magnitude over ``recon_params.TEs`` (R2*) and of
        the noiseless spin echo over ``recon_params.se_TEs`` (R2), clamped at 0
        (see :func:`fit_r2prime`). The spin echo is simulated for the fit even when
        ``save_se`` is False (it is then not written). With "fitted", the formula
        map is written as well, as ``*_desc-formula_R2prime.nii``.
    overwrite : bool
        If files of the same recording (subject, session, acquisition, run and suffix) are already
        in ``bids_dir``, delete them and the recording's ground truth first (True), or leave them and
        print a warning (False, default).
        A rerun with fewer echoes would otherwise leave the old later echoes next to the new files.
        Other subjects, sessions and runs are never touched.

    Returns
    -------
    None
        Outputs are saved as files in the bids_dir directory.

    """

    check_acquisition(TEs=recon_params.TEs, TR=recon_params.TR, B0=recon_params.B0,
                      voxel_size=recon_params.voxel_size, flip_angle=recon_params.flip_angle,
                      B0_dir=recon_params.B0_dir, peak_snr=recon_params.peak_snr)
    if save_se:
        check_acquisition(TEs=recon_params.se_TEs, TR=recon_params.se_TR, what="spin echo")

    rec = (bids_dir, recon_params.subject, recon_params.session, recon_params.acq, recon_params.run,
           recon_params.suffix)
    old_files = recording_files(*rec, derivatives=False)
    if overwrite:
        old_files = recording_files(*rec)
        if old_files:
            print(f"Removing {len(old_files)} files of this recording from an earlier run...")
        for f in old_files:
            os.remove(f)
    elif old_files:
        print(f"WARNING: {bids_dir} already has {len(old_files)} files of this recording. Files this run "
              f"writes are replaced; others (e.g. echoes a shorter run does not write) stay. Use "
              f"overwrite=True (--overwrite) to remove them first.")

    if (getattr(tissue_params, "_maps_B0", None) is None and getattr(tissue_params, "_head_phantom_maps", False)
            and not chisep_signal and recon_params.B0 != 7):
        print(f"WARNING: the head phantom's R1 and R2* maps are 7 T and are used unchanged at "
              f"{recon_params.B0} T. Pass TissueParams(..., maps_B0=7) to scale them to 3 T as "
              f"'qsm-forward head' does.")

    # create output directories
    print("Creating output directory...")
    os.makedirs(bids_dir, exist_ok=True)
    
    # recon name
    recon_name = f"sub-{recon_params.subject}"
    if recon_params.session: recon_name += f"_ses-{recon_params.session}"
    if recon_params.acq: recon_name += f"_acq-{recon_params.acq}"
    if recon_params.run: recon_name += f"_run-{recon_params.run}"

    # subject directory
    subject_dir = os.path.join(bids_dir, f"sub-{recon_params.subject}")
    if recon_params.session: subject_dir = os.path.join(subject_dir, f"ses-{recon_params.session}")

    # derivatives directory
    subject_dir_deriv = os.path.join(bids_dir, "derivatives", "qsm-forward", f"sub-{recon_params.subject}")
    if recon_params.session: subject_dir_deriv = os.path.join(subject_dir_deriv, f"ses-{recon_params.session}")

    os.makedirs(os.path.join(subject_dir, 'anat'), exist_ok=True)
    os.makedirs(os.path.join(subject_dir_deriv, 'anat'), exist_ok=True)

    # random number generator for noise etc.
    rng = np.random.default_rng(recon_params.random_seed)

    # adjust affine for B0 direction
    # from the tissue's own affine every time, so a second call with the same TissueParams does
    # not rotate it again
    affine = adjust_affine_for_B0_direction(tissue_params.source_affine, recon_params.B0_dir,
                                            shape=tissue_params.nii_header.get_data_shape())
    tissue_params.set_affine(affine)

    # the grid the acquisition actually samples, which the signal and every ground-truth
    # map are then put on; see ReconGrid for why this is not just voxel_size
    grid = ReconGrid(
        tissue_shape=tissue_params.nii_header.get_data_shape(),
        tissue_voxel_size=tissue_params.voxel_size,
        voxel_size=recon_params.voxel_size,
        slice_gap=getattr(recon_params, 'slice_gap', 0.0),
        slice_axis=getattr(recon_params, 'slice_axis', 2),
    )
    if not np.allclose(grid.voxel_size, grid.requested_voxel_size, atol=1e-6):
        print(f"Requested voxel size {np.array2string(grid.requested_voxel_size, precision=4)} mm is not "
              f"achievable on a {tuple(int(n) for n in grid.tissue_shape)} field of view; "
              f"acquiring {grid.shape} at {np.array2string(grid.voxel_size, precision=4)} mm instead")
    if grid.slice_gap > 0:
        print(f"2D multi-slice: {grid.n_slices} slices of {grid.slice_thickness:.4f} mm at a "
              f"{grid.slice_pitch:.4f} mm pitch ({grid.slice_gap:.4f} mm gap)")

    # per-slice receive phase offsets, shared by every echo (see generate_slice_phase_offsets)
    slice_phase_offsets = generate_slice_phase_offsets(
        grid.n_slices,
        getattr(recon_params, 'slice_phase_offsets', None),
        amplitude=getattr(recon_params, 'slice_phase_offset_amplitude', np.pi),
        # a stream of its own, so adding noise does not change the offsets or vice versa
        rng=np.random.default_rng(None if recon_params.random_seed is None else [recon_params.random_seed, 1]),
    )
    if slice_phase_offsets is not None:
        slice_phase_ramp = np.exp(1j * grid.broadcast_along_slices(slice_phase_offsets))
        print(f"Applying per-slice phase offsets to {grid.n_slices} slices "
              f"(range {slice_phase_offsets.min():.3f} to {slice_phase_offsets.max():.3f} rad)")

    # image-space resizing
    print("Image-space resizing of chi...")
    chi_downsampled_nii = grid.resample_map(tissue_params.chi)
    if save_chi: nib.save(chi_downsampled_nii, filename=os.path.join(subject_dir_deriv, "anat", f"{recon_name}_Chimap.nii"))
    print("Image-space cropping of mask...")
    if save_mask:
        nib.save(grid.resample_map(tissue_params.mask, 'nearest'), filename=os.path.join(subject_dir_deriv, "anat", f"{recon_name}_mask.nii"))
    print("Image-space cropping of segmentation...")
    if save_segmentation: nib.save(grid.resample_map(tissue_params.seg, 'nearest'), filename=os.path.join(subject_dir_deriv, "anat", f"{recon_name}_dseg.nii"))

    if r2prime_source not in ("formula", "fitted"):
        raise ValueError(f"r2prime_source must be 'formula' or 'fitted', got {r2prime_source!r}")
    fit_r2p = save_r2prime and r2prime_source == "fitted"

    # chi-separation derivatives
    if save_chi_pos or save_chi_neg or save_r2prime:
        print("Computing chi-separation maps...")
        chi_pos_nii = tissue_params.chi_pos
        chi_neg_nii = tissue_params.chi_neg
        if save_chi_pos:
            print("Image-space resizing of chi+...")
            nib.save(grid.resample_map(chi_pos_nii), filename=os.path.join(subject_dir_deriv, "anat", f"{recon_name}_Chimap-pos.nii"))
        if save_chi_neg:
            print("Image-space resizing of chi-...")
            chi_neg_abs_nii = nib.Nifti1Image(dataobj=np.abs(chi_neg_nii.get_fdata()), affine=chi_neg_nii.affine, header=chi_neg_nii.header)
            nib.save(grid.resample_map(chi_neg_abs_nii), filename=os.path.join(subject_dir_deriv, "anat", f"{recon_name}_Chimap-neg.nii"))
        if save_r2prime:
            print("Computing R2' from chi+ and chi-...")
            # Provided spatially-varying Dr maps (e.g. anisotropic split relaxivity) take precedence
            # over the scalar dr/dr_neg, and are used here AND in the signal below so the shipped R2'
            # and the GRE decay stay consistent.
            rp_pos = dr if dr_pos_map is None else dr_pos_map
            rp_neg = (dr if dr_neg is None else dr_neg) if dr_neg_map is None else dr_neg_map
            r2prime_data = generate_r2prime(chi_pos_nii.get_fdata(), chi_neg_nii.get_fdata(), dr=rp_pos, dr_neg=rp_neg)
            if chisep_multicompartment and tissue_params.angle_map is not None:
                # Multicompartment WM: the hollow-cylinder pool interference mechanistically
                # supplies the diamagnetic/orientation-dependent reversible dephasing (the
                # signal keeps only the paramagnetic Dr+*|chi+| as R2p_meso), so the shipped
                # WM R2' is Dr+*|chi+| plus the analytic mono-exponential-equivalent of the
                # pool interference over the acquisition's TE grid — NOT the Dr-(theta)*|chi-|
                # approximation, which would double-count the same physics.
                # Same WM set as the signal: seg==8 AND a finite fibre angle (NaN = no fibre
                # direction => no enrichment, voxel keeps the Dr-based generate_r2prime value).
                wm_r2p = (tissue_params.seg.get_fdata() == 8) \
                    & np.isfinite(tissue_params.angle_map.get_fdata())
                if np.any(wm_r2p):
                    theta_r2p = np.deg2rad(tissue_params.angle_map.get_fdata().astype(np.float64))[wm_r2p]
                    mwf_r2p = hc_mwf_from_myelin_content(chi_neg_nii.get_fdata()[wm_r2p])
                    dr_pos_wm = (rp_pos[wm_r2p] if np.ndim(rp_pos) else rp_pos)
                    r2prime_data[wm_r2p] = (
                        dr_pos_wm * np.abs(chi_pos_nii.get_fdata()[wm_r2p])
                        + hc_wm_r2prime(theta_r2p, mwf_r2p, np.asarray(recon_params.TEs),
                                        B0=(chisep_hc_b0 if chisep_hc_b0 is not None else recon_params.B0)))
                    print("  Multi-compartment WM model: WM R2' = Dr+*|chi+| + hollow-cylinder pool interference")
            r2prime_nii = nib.Nifti1Image(dataobj=r2prime_data.astype(np.float32), affine=tissue_params.nii_affine, header=tissue_params.nii_header)
            print("Image-space resizing of R2'...")
            # with r2prime_source="fitted" the signal-derived map takes the R2prime name (it
            # is written after the signals are simulated) and the imposed one is kept beside it
            r2p_name = f"{recon_name}_desc-formula_R2prime.nii" if fit_r2p else f"{recon_name}_R2prime.nii"
            nib.save(grid.resample_map(r2prime_nii), filename=os.path.join(subject_dir_deriv, "anat", r2p_name))

    # calculate field
    print("Computing field model...")
    field = generate_field(tissue_params.chi.get_fdata(), tissue_params.mask.get_fdata(),voxel_size=tissue_params.voxel_size, B0_dir=recon_params.B0_dir)
    if save_field:
        nib.save(grid.resample_map(nib.Nifti1Image(dataobj=np.array(field, dtype=np.float32), affine=tissue_params.nii_affine, header=tissue_params.nii_header)), filename=os.path.join(subject_dir_deriv, "anat", f"{recon_name}_fieldmap.nii"))
        local_field = generate_field(tissue_params.chi.get_fdata() * tissue_params.mask.get_fdata(), tissue_params.mask.get_fdata(), voxel_size=tissue_params.voxel_size, B0_dir=recon_params.B0_dir)
        nib.save(grid.resample_map(nib.Nifti1Image(dataobj=np.array(local_field, dtype=np.float32), affine=tissue_params.nii_affine, header=tissue_params.nii_header)), filename=os.path.join(subject_dir_deriv, "anat", f"{recon_name}_fieldmap-local.nii"))

    # simulate shim field
    if recon_params.generate_shim_field:
        print("Computing shim fields...")
        _, field, _ = generate_shimmed_field(field, tissue_params.mask.get_fdata(), order=2)
        if save_shimmed_field: nib.save(grid.resample_map(nib.Nifti1Image(dataobj=np.array(field, dtype=np.float32), affine=tissue_params.nii_affine, header=tissue_params.nii_header)), filename=os.path.join(subject_dir_deriv, "anat", f"{recon_name}_desc-shimmed_fieldmap.nii"))

    # phase offset
    phase_offset = recon_params.phase_offset
    if recon_params.generate_phase_offset:
        print("Computing phase offset...")
        phase_offset = recon_params.phase_offset + generate_phase_offset(tissue_params.M0.get_fdata(), tissue_params.mask.get_fdata(), tissue_params.M0.get_fdata().shape)
        if save_shimmed_offset_field: nib.save(grid.resample_map(nib.Nifti1Image(dataobj=np.array(field, dtype=np.float32), affine=tissue_params.nii_affine, header=tissue_params.nii_header)), filename=os.path.join(subject_dir_deriv, "anat", f"{recon_name}_desc-shimmed-offset_fieldmap.nii"))

    # The multi-compartment GRE model needs the chi-sep maps (chi+/chi-, R2, Dr), so it implies chisep_signal.
    if chisep_multicompartment or signal_factor is not None:
        chisep_signal = True

    # transverse relaxation (R2) — shared by the chi-sep GRE model and the SE signal
    R2_data = None
    dr_pos_data = None
    dr_neg_data = None
    chi_pos_data = None
    chi_neg_data = None
    theta_data = None
    wm_mask_data = None

    if chisep_signal or save_se or fit_r2p:
        print("Computing transverse relaxation (R2)...")
        # Compute or load R2
        if tissue_params.R2 is not None:
            R2_data = tissue_params.R2.get_fdata()
            print("  Using pre-loaded R2 map")
        else:
            print("  Computing T2/R2 maps from tissue segmentation...")
            T2_data, R2_data = generate_t2_map(
                seg=tissue_params.seg.get_fdata(),
                R2star=tissue_params.R2star.get_fdata(),
                M0=tissue_params.M0.get_fdata(),
                B0=recon_params.B0
            )
            if save_t2:
                nib.save(grid.resample_map(nib.Nifti1Image(dataobj=T2_data.astype(np.float32), affine=tissue_params.nii_affine, header=tissue_params.nii_header)), filename=os.path.join(subject_dir_deriv, "anat", f"{recon_name}_T2map.nii"))
        if save_r2:
            nib.save(grid.resample_map(nib.Nifti1Image(dataobj=R2_data.astype(np.float32), affine=tissue_params.nii_affine, header=tissue_params.nii_header)), filename=os.path.join(subject_dir_deriv, "anat", f"{recon_name}_R2map.nii"))

    if chisep_signal:
        print("Setting up chi-sep-aware GRE signal model...")
        # Get chi+/chi-
        chi_pos_data = tissue_params.chi_pos.get_fdata()
        chi_neg_data = tissue_params.chi_neg.get_fdata()

        # Relaxivity (magnitude decay kernel). Default: single scalar kernel
        # applied voxel-wise, which makes the GRE R2' contribution
        # (dr_pos*|chi+| + dr_neg*|chi-|) IDENTICAL to generate_r2prime and, with
        # the SE R2 decay, to the derivable R2' = R2* - R2. anisotropy is an
        # opt-in that swaps in a spatially-varying orientation-dependent map.
        if dr_pos_map is not None or dr_neg_map is not None:
            # Caller-supplied spatially-varying split relaxivity (same maps used for the shipped R2').
            print("  Using provided spatially-varying Dr maps...")
            dr_pos_data = dr if dr_pos_map is None else dr_pos_map
            dr_neg_data = (dr if dr_neg is None else dr_neg) if dr_neg_map is None else dr_neg_map
        elif anisotropy and tissue_params.angle_map is not None:
            print("  Computing orientation-dependent Dr maps (anisotropy=True)...")
            dr_pos_data, dr_neg_data = generate_dr_maps(
                seg=tissue_params.seg.get_fdata(),
                B0=recon_params.B0,
                angle_map=tissue_params.angle_map.get_fdata(),
                anisotropy=True,
                dr=dr
            )
        else:
            dr_pos_data = dr
            dr_neg_data = dr if dr_neg is None else dr_neg

        # Multi-compartment hollow-cylinder WM model needs the per-voxel fibre-to-B0
        # angle theta (radians) and a white-matter mask (seg == 8). theta comes from
        # the existing V1/DTI angle_map (degrees); if it is unavailable the WM voxels
        # simply fall back to the single-compartment chi-sep decay inside
        # generate_signal (theta=None => no enrichment).
        theta_data = None
        wm_mask_data = None
        if chisep_multicompartment:
            wm_mask_data = (tissue_params.seg.get_fdata() == 8)
            if tissue_params.angle_map is not None:
                theta_raw = tissue_params.angle_map.get_fdata().astype(np.float64)
                # V1-derived angle maps are NaN where there is no fibre direction (V1 = 0);
                # such voxels get NO hollow-cylinder enrichment (single-compartment fallback in
                # GRE, SE and the shipped r2prime alike) rather than a NaN signal.
                wm_mask_data &= np.isfinite(theta_raw)
                theta_data = np.deg2rad(np.nan_to_num(theta_raw))
                print("  Multi-compartment WM model: using V1-derived theta for hollow-cylinder pools")
            else:
                print("  WARNING: chisep_multicompartment set but no angle_map; WM stays single-compartment")
            if chisep_hc_b0 is not None and chisep_hc_b0 != recon_params.B0:
                print(f"  Multi-compartment WM model: hollow-cylinder pools evaluated at B0_eff = {chisep_hc_b0} T")

        if save_dr_pos or save_dr_neg:
            # Broadcast scalar kernels to masked constant maps for saving
            mask_data = tissue_params.mask.get_fdata()
            dr_pos_save = dr_pos_data if np.ndim(dr_pos_data) else dr_pos_data * mask_data
            dr_neg_save = dr_neg_data if np.ndim(dr_neg_data) else dr_neg_data * mask_data
            if save_dr_pos:
                nib.save(grid.resample_map(nib.Nifti1Image(dataobj=np.asarray(dr_pos_save, dtype=np.float32), affine=tissue_params.nii_affine, header=tissue_params.nii_header)), filename=os.path.join(subject_dir_deriv, "anat", f"{recon_name}_Dr-pos.nii"))
            if save_dr_neg:
                nib.save(grid.resample_map(nib.Nifti1Image(dataobj=np.asarray(dr_neg_save, dtype=np.float32), affine=tissue_params.nii_affine, header=tissue_params.nii_header)), filename=os.path.join(subject_dir_deriv, "anat", f"{recon_name}_Dr-neg.nii"))

    # Longitudinal relaxation for the signal. At 3T the reference swaps in the R1_3T map
    # (Map_creation_3T.m per-region division factors, loaded by GRESimulation.m when B0==3);
    # R2/T2 are already field-scaled inside generate_t2_map, and the Ridani Dr maps are
    # generated at the target B0, so R1 is the remaining field-dependent signal input.
    R1_data = tissue_params.R1.get_fdata()
    if chisep_signal and recon_params.B0 == 3:
        print("Applying R1_3T per-region scaling for B0=3 (Map_creation_3T.m)...")
        seg_for_r1 = tissue_params.seg.get_fdata()
        for label, factor in R1_3T_DIVISION_FACTORS.items():
            m = seg_for_r1 == label
            if m.any():
                R1_data[m] = R1_data[m] / factor

    # The standard (non chi-sep) signal reads R1 and R2* directly; maps measured at 7 T (the bundled
    # head) are scaled to 3 T as Map_creation_3T.m does when the tissue says so (maps_B0=7)
    R2star_data = tissue_params.R2star.get_fdata()
    maps_B0 = getattr(tissue_params, "_maps_B0", None)
    if not chisep_signal and maps_B0 is not None and maps_B0 != recon_params.B0:
        if maps_B0 == 7 and recon_params.B0 == 3:
            print("Scaling R1 and R2* maps from 7T to 3T (Map_creation_3T.m)...")
            scaled = scale_maps_to_3t(np.zeros_like(R2star_data), R2star_data, R1_data, tissue_params.seg.get_fdata())
            R2star_data, R1_data = scaled['R2star'], scaled['R1']
        else:
            print(f"WARNING: R1/R2* maps are for {maps_B0} T and are used unchanged at {recon_params.B0} T "
                  f"(only 7 T -> 3 T scaling is available)")

    # signal-derived R2' (r2prime_source="fitted"): log-linear fits of the noiseless
    # GRE and SE magnitudes, accumulated echo by echo on the acquired grid
    gre_fit = MonoExponentialRateFit(recon_params.TEs) if fit_r2p else None
    se_fit = MonoExponentialRateFit(recon_params.se_TEs) if fit_r2p else None

    # signal model
    gre_sigma = None
    se_sigma = None
    multiecho = len(recon_params.TEs) > 1
    for i in range(len(recon_params.TEs)):
        print(f"Computing MR signal for echo {i+1}...")
        recon_name_i = f"{recon_name}_echo-{i+1}" if multiecho else recon_name

        sigHR = generate_signal(
            field=field,
            B0=recon_params.B0,
            TR=recon_params.TR,
            TE=recon_params.TEs[i],
            flip_angle=recon_params.flip_angle,
            phase_offset=phase_offset,
            R1=R1_data,
            R2star=R2star_data,
            M0=tissue_params.M0.get_fdata(),
            R2=R2_data,
            dr_pos=dr_pos_data,
            dr_neg=dr_neg_data,
            chi_pos=chi_pos_data,
            chi_neg=chi_neg_data,
            multicompartment=chisep_multicompartment,
            theta=theta_data,
            wm_mask=wm_mask_data,
            hc_b0=chisep_hc_b0,
            decay_override=None if signal_factor is None else signal_factor.gre(recon_params.TEs[i], R2_data),
        )
    
        # k-space cropping of sigHR
        print(f"k-space cropping of MR signal for echo {i+1}...")
        sigHR_cropped = grid.sample_signal(sigHR)
        del sigHR
        if gre_fit is not None:
            gre_fit.add(i, sigHR_cropped)

        # per-slice phase offsets: a property of the slice, not the echo, so the same
        # offsets go on every echo and a phase-vs-TE fit sees them only in the intercept
        if slice_phase_offsets is not None:
            sigHR_cropped = sigHR_cropped * slice_phase_ramp

        # noise: one SD for every echo, set from the first echo's peak (PeakSNR is the SNR of the
        # brightest voxel of echo 1); added whenever PeakSNR is finite, seeded if random_seed is set
        if np.isfinite(recon_params.peak_snr):
            if gre_sigma is None:
                gre_sigma = float(np.max(np.abs(sigHR_cropped))) / recon_params.peak_snr
            print(f"Simulating noise for echo {i+1} (SD {gre_sigma:.4g}, seed {recon_params.random_seed})...")
            sigHR_cropped_noisy = add_noise(sigHR_cropped, rng=rng, sigma=gre_sigma)
        else:
            sigHR_cropped_noisy = np.array(sigHR_cropped)
        del sigHR_cropped

        # save nifti images
        mag_filename = f"{recon_name_i}" + ("_part-mag" if recon_params.save_phase else "") + f"_{recon_params.suffix}"
        phs_filename = f"{recon_name_i}" + ("_part-phase" if recon_params.save_phase else "") + f"_{recon_params.suffix}"
        description = f"TE={recon_params.TEs[i]}; TR={recon_params.TR}; FlipAngle={recon_params.flip_angle}; B0={recon_params.B0}; B0_dir={recon_params.B0_dir}"
        mag_nii = nib.Nifti1Image(dataobj=np.abs(sigHR_cropped_noisy), affine=chi_downsampled_nii.affine, header=chi_downsampled_nii.header)
        mag_nii.header['descrip'] = description
        nib.save(mag_nii, filename=os.path.join(subject_dir, "anat", f"{mag_filename}.nii"))
        if recon_params.save_phase:
            phs_nii = nib.Nifti1Image(dataobj=np.angle(sigHR_cropped_noisy), affine=chi_downsampled_nii.affine, header=chi_downsampled_nii.header)
            phs_nii.header['descrip'] = description
            nib.save(phs_nii, filename=os.path.join(subject_dir, "anat", f"{phs_filename}.nii"))

        # json header
        print(f"Creating JSON headers...")
        json_dict = {
            'Subject': recon_params.subject,
            'Session': recon_params.session,
            'Acquisition': recon_params.acq,
            'Run': recon_params.run,
            'EchoTime': recon_params.TEs[i],
            'MagneticFieldStrength': recon_params.B0,
            'EchoNumber': i+1,
            'ProtocolName': recon_params.suffix,
            'ConversionSoftware': 'qsm-forward',
            'RepetitionTime': recon_params.TR,
            'FlipAngle': recon_params.flip_angle,
            'B0_dir': recon_params.B0_dir.tolist(),
            'PhaseOffset': recon_params.generate_phase_offset or phase_offset != 0,
            'ShimField': recon_params.generate_shim_field,
            'ShimmField': recon_params.generate_shim_field,     # misspelt; kept for existing readers
            'VoxelSize': grid.voxel_size.tolist(),
            'SliceThickness': grid.slice_thickness,
            'SliceGap': grid.slice_gap,
            'PeakSNR': recon_params.peak_snr if recon_params.peak_snr != np.inf else "inf",
            'NoiseSD': gre_sigma if gre_sigma is not None else 0.0,
        }
        if slice_phase_offsets is not None:
            json_dict['SlicePhaseOffsets'] = slice_phase_offsets.tolist()

        json_dict_phs = json_dict.copy()
        json_dict_phs['ImageType'] = ['P', 'PHASE']
        json_dict_mag = json_dict.copy()
        json_dict_mag['ImageType'] = ['M', 'MAGNITUDE']

        with open(os.path.join(subject_dir, "anat", f"{mag_filename}.json"), 'w') as mag_json_file:
            json.dump(json_dict_mag, mag_json_file)
        if recon_params.save_phase:
            with open(os.path.join(subject_dir, "anat", f"{phs_filename}.json"), 'w') as phs_json_file:
                json.dump(json_dict_phs, phs_json_file)

    # spin-echo signal (magnitude only; decays with R2, not R2*, and carries no susceptibility phase).
    # Simulated for the R2' fit even when it is not saved.
    if save_se or fit_r2p:
        se_TEs = np.asarray(recon_params.se_TEs)
        se_TR = recon_params.se_TR
        multiecho_se = len(se_TEs) > 1
        se_suffix = "MESE" if multiecho_se else "T2w"

        # Multicompartment WM: the SE must share the GRE's 3-pool T2 core (refocusing
        # cancels the frequency offsets and mesoscopic R2', leaving the pool-T2 mix),
        # or the signal-derivable R2' = R2* - R2 in WM drifts from the provided r2prime.
        se_wm_mask = None
        if chisep_multicompartment and chi_neg_data is not None and tissue_params.angle_map is not None:
            # Same WM set as the GRE branch (seg==8 with a finite fibre angle) so GRE, SE and
            # the shipped r2prime stay mutually consistent voxel-by-voxel.
            se_wm_mask = (tissue_params.seg.get_fdata() == 8) \
                & np.isfinite(tissue_params.angle_map.get_fdata())
            if np.any(se_wm_mask):
                se_mwf = hc_mwf_from_myelin_content(np.asarray(chi_neg_data)[se_wm_mask])
                se_spgr = tissue_params.M0.get_fdata() * (1 - np.exp(-se_TR * tissue_params.R1.get_fdata()))
                print("  Multi-compartment WM model: SE uses the hollow-cylinder pool-T2 mixture in WM")
            else:
                se_wm_mask = None

        for i in range(len(se_TEs)):
            print(f"Computing SE signal for echo {i+1}...")
            recon_name_i = f"{recon_name}_echo-{i+1}" if multiecho_se else recon_name

            # cast to complex (zero phase) so k-space cropping takes the fast
            # complex path — matching the GRE pipeline, which skips the expensive
            # Gibbs-unring step that a real-valued input would otherwise trigger
            sigHR = generate_se_signal(
                TR=se_TR,
                TE=se_TEs[i],
                R1=R1_data,
                R2=R2_data,
                M0=tissue_params.M0.get_fdata(),
            )
            if se_wm_mask is not None:
                sigHR[se_wm_mask] = se_spgr[se_wm_mask] * hc_wm_se_signal(se_TEs[i], se_mwf)
            se_override = None if signal_factor is None else signal_factor.se(se_TEs[i], R2_data)
            if se_override is not None:
                se_mask, se_values = se_override
                se_spgr_f = generate_se_signal(TR=se_TR, TE=0.0, R1=R1_data, R2=0.0,
                                               M0=tissue_params.M0.get_fdata())
                sigHR[se_mask] = se_spgr_f[se_mask] * se_values
            sigHR = sigHR.astype(np.complex128)

            # k-space cropping of sigHR
            print(f"k-space cropping of SE signal for echo {i+1}...")
            sigHR_cropped = grid.sample_signal(sigHR)
            del sigHR
            if se_fit is not None:
                se_fit.add(i, sigHR_cropped)
            if not save_se:
                continue

            # noise (complex noise -> Rician magnitude, matching the GRE path; one SD for the train)
            if np.isfinite(recon_params.peak_snr):
                if se_sigma is None:
                    se_sigma = float(np.max(np.abs(sigHR_cropped))) / recon_params.peak_snr
                print(f"Simulating noise for SE echo {i+1} (SD {se_sigma:.4g})...")
                sigHR_cropped_noisy = add_noise(sigHR_cropped, rng=rng, sigma=se_sigma)
            else:
                sigHR_cropped_noisy = np.array(sigHR_cropped)
            del sigHR_cropped

            # save nifti (magnitude only; SE phase is refocused and not informative)
            mag_filename = f"{recon_name_i}" + ("_part-mag" if recon_params.save_phase else "") + f"_{se_suffix}"
            description = f"TE={se_TEs[i]}; TR={se_TR}; B0={recon_params.B0}; B0_dir={recon_params.B0_dir}; acq=spin-echo"
            mag_nii = nib.Nifti1Image(dataobj=np.abs(sigHR_cropped_noisy), affine=chi_downsampled_nii.affine, header=chi_downsampled_nii.header)
            mag_nii.header['descrip'] = description
            nib.save(mag_nii, filename=os.path.join(subject_dir, "anat", f"{mag_filename}.nii"))
            del sigHR_cropped_noisy

            # json header
            print(f"Creating SE JSON header for echo {i+1}...")
            json_dict = {
                'Subject': recon_params.subject,
                'Session': recon_params.session,
                'Acquisition': recon_params.acq,
                'Run': recon_params.run,
                'EchoTime': se_TEs[i],
                'MagneticFieldStrength': recon_params.B0,
                'EchoNumber': i+1,
                'ProtocolName': se_suffix,
                'ConversionSoftware': 'qsm-forward',
                'RepetitionTime': se_TR,
                'B0_dir': recon_params.B0_dir.tolist(),
                'VoxelSize': grid.voxel_size.tolist(),
                'SliceThickness': grid.slice_thickness,
                'SliceGap': grid.slice_gap,
                'PeakSNR': recon_params.peak_snr if recon_params.peak_snr != np.inf else "inf",
                'NoiseSD': se_sigma if se_sigma is not None else 0.0,
                'PulseSequenceType': 'Spin Echo',
                'ImageType': ['M', 'MAGNITUDE'],
            }
            with open(os.path.join(subject_dir, "anat", f"{mag_filename}.json"), 'w') as se_json_file:
                json.dump(json_dict, se_json_file)

    if fit_r2p:
        print("Fitting R2' = R2* - R2 from the noiseless GRE and SE signals...")
        r2p_fit = _r2prime_from_fits(gre_fit, se_fit)
        nib.save(nib.Nifti1Image(dataobj=r2p_fit.astype(np.float32), affine=chi_downsampled_nii.affine, header=chi_downsampled_nii.header),
                 filename=os.path.join(subject_dir_deriv, "anat", f"{recon_name}_R2prime.nii"))

    print(f"Generating details for BIDS datset_description.json...")
    dataset_description = {
        "Name" : f"qsm-forward BIDS ({datetime.date.today()})",
        "BIDSVersion" : "1.9.0",
        "GeneratedBy" : [{
            "Name" : "qsm-forward",
            "Version": f"{get_version()}",
            "CodeURL" : "https://github.com/astewartau/qsm-forward"
        }],
        "Authors" : ["ADD AUTHORS HERE"]
    }
    print(f"Writing BIDS dataset_description.json...")
    with open(os.path.join(bids_dir, 'dataset_description.json'), 'w', encoding='utf-8') as dataset_json_file:
        json.dump(dataset_description, dataset_json_file)
    with open(os.path.join(bids_dir, 'derivatives', 'qsm-forward', 'dataset_description.json'), 'w', encoding='utf-8') as dataset_json_file:
        json.dump(dataset_description, dataset_json_file)

    print(f"Writing BIDS .bidsignore file...")
    with open(os.path.join(bids_dir, '.bidsignore'), 'w', encoding='utf-8') as bidsignore_file:
        bidsignore_file.write('')

    print(f"Writing BIDS dataset README...")
    with open(os.path.join(bids_dir, 'README'), 'w', encoding='utf-8') as readme_file:
        readme_file.write(f"Generated using qsm-forward ({get_version()})\n")
        readme_file.write(f"\nDescribe your dataset here.\n")
    
    print(f"Done! Wrote {subject_dir} and the ground truth in {subject_dir_deriv}")


def generate_field(chi, mask=None, voxel_size=[1, 1, 1], B0_dir=[0, 0, 1]):
    """
    Perform the forward convolution operation.

    This function performs the forward convolution step of the QSM simulation.

    Parameters
    ----------
    chi : numpy.ndarray
        The susceptibility distribution array.
    mask : numpy.ndarray
        A binary mask that indicates the internal region of interest.
    voxel_size : list, optional
        The voxel size. Default is [1, 1, 1].
    B0_dir : list, optional
        The B0 direction. Default is [0, 0, 1].

    Returns
    -------
    numpy.ndarray
        The resulting magnetic field array after the forward convolution operation.

    """
    dims = np.array(chi.shape)
    D = _generate_3d_dipole_kernel(data_shape=dims, voxel_size=voxel_size, B0_dir=B0_dir)
    
    chitemp = np.ones(2 * dims) * chi[-1, -1, -1]
    chitemp[:dims[0], :dims[1], :dims[2]] = chi
    field = np.real(np.fft.ifftn(np.fft.fftn(chitemp) * D))
    field = field[:dims[0], :dims[1], :dims[2]]
    if mask is not None:
        field = field - np.mean(field[mask != 0])

    return field

def generate_r2prime(chi_pos, chi_neg, dr=DR_KERNEL, dr_neg=None):
    """
    Compute the R2' map from paramagnetic and diamagnetic susceptibility components.

    R2' is the susceptibility-related (reversible) contribution to transverse
    relaxation used in chi-separation (Shin et al., 2021). By default a SINGLE
    magnitude decay kernel is applied to both source types (the standard
    static-dephasing model):

        R2' = dr * (|chi_pos| + |chi_neg|)

    A split model is available as an explicit opt-in by passing ``dr_neg`` (this
    is non-standard -- see the DR_KERNEL note above):

        R2' = dr * |chi_pos| + dr_neg * |chi_neg|

    Parameters
    ----------
    chi_pos : numpy.ndarray
        Paramagnetic susceptibility (>= 0) in ppm.
    chi_neg : numpy.ndarray
        Diamagnetic susceptibility (<= 0) in ppm.
    dr : float, optional
        Magnitude decay kernel in Hz/ppm applied to |chi_pos| (and to |chi_neg|
        too, unless ``dr_neg`` is given). Default is DR_KERNEL (137.0).
    dr_neg : float or None, optional
        Optional separate diamagnetic relaxivity in Hz/ppm. If None (default) the
        single kernel ``dr`` is used for both source types. Pass a value to opt
        into a non-standard split model.

    Returns
    -------
    numpy.ndarray
        R2' map in Hz.
    """
    if dr_neg is None:
        dr_neg = dr
    return dr * np.abs(chi_pos) + dr_neg * np.abs(chi_neg)


class MonoExponentialRateFit:
    """Streaming mono-exponential decay-rate fit, one echo at a time.

    The rate is the negated slope of an unweighted least-squares line through
    ln|S(TE)| against TE, so for a noiseless mono-exponential signal it is exact,
    and for any other decay it is what a log-linear R2* (or R2) fit returns over
    the same echo times. Only two running sums are kept, so a whole-head
    multi-echo series never has to be held in memory. Voxels where any echo has
    no signal (|S| <= ``floor``) are reported as invalid."""

    def __init__(self, TEs, floor=1e-12):
        self.TEs = np.asarray(TEs, dtype=float)
        if self.TEs.size < 2:
            raise ValueError("a decay-rate fit needs at least two echo times")
        self._t = self.TEs - self.TEs.mean()
        self._floor = floor
        self._acc = None
        self._valid = None
        self._n = 0

    def add(self, i, magnitude):
        """Add echo ``i``'s magnitude (any array shape, the same for every echo)."""
        mag = np.abs(np.asarray(magnitude))
        ok = mag > self._floor
        term = np.log(np.where(ok, mag, 1.0)) * self._t[i]
        if self._acc is None:
            self._acc, self._valid = term, ok
        else:
            self._acc = self._acc + term
            self._valid = self._valid & ok
        self._n += 1

    def rate(self):
        """Fitted decay rate (Hz) and the validity mask; 0 where invalid."""
        if self._n != self.TEs.size:
            raise ValueError(f"expected {self.TEs.size} echoes, got {self._n}")
        r = -self._acc / (self._t ** 2).sum()
        return np.where(self._valid, r, 0.0), self._valid


def fit_r2prime(gre_magnitudes, gre_TEs, se_magnitudes, se_TEs):
    """R2' = R2* - R2 from mono-exponential (log-linear) fits of a multi-echo
    gradient echo (R2*) and a multi-echo spin echo (R2), each over its own echo
    times. Magnitudes are sequences of arrays, one per echo. Returns R2' in Hz,
    clamped at 0 (R2' is a non-negative rate) and 0 wherever either series has an
    echo without signal."""
    gre = MonoExponentialRateFit(gre_TEs)
    for i, m in enumerate(gre_magnitudes):
        gre.add(i, m)
    se = MonoExponentialRateFit(se_TEs)
    for i, m in enumerate(se_magnitudes):
        se.add(i, m)
    return _r2prime_from_fits(gre, se)


def _r2prime_from_fits(gre_fit, se_fit):
    r2star, ok_gre = gre_fit.rate()
    r2, ok_se = se_fit.rate()
    return np.where(ok_gre & ok_se, np.maximum(r2star - r2, 0.0), 0.0)


def generate_t2_map(seg, R2star, M0, B0=7, t2_params=None, gaussian_sigma=0.2):
    """
    Simulate a T2 map from tissue segmentation and compute R2 = 1/T2.

    Assigns per-tissue T2 values from the literature and modulates them with
    R2* and M0 maps for realistic intra-tissue texture, following the approach
    of the NeuroPoly Susceptibility-Separation-Phantom (T2_simulation.m).

    Parameters
    ----------
    seg : numpy.ndarray
        3D tissue segmentation labels (integer-valued).
    R2star : numpy.ndarray
        3D R2* map in Hz (1/T2*).
    M0 : numpy.ndarray
        3D proton density / net magnetization map.
    B0 : float, optional
        Magnetic field strength in Tesla. Default is 7.
    t2_params : dict or None, optional
        Per-tissue T2 values in ms, keyed by label. Default uses T2_TISSUE_PARAMS_7T.
    gaussian_sigma : float, optional
        Sigma for Gaussian smoothing of the T2 map. Default is 0.2.

    Returns
    -------
    T2 : numpy.ndarray
        T2 map in milliseconds.
    R2 : numpy.ndarray
        R2 map in Hz (1/T2).
    """
    if t2_params is None:
        t2_params = T2_TISSUE_PARAMS_7T

    # Assign per-tissue T2 values
    T2_uniform = np.zeros_like(seg, dtype=np.float64)
    for label, t2_val in t2_params.items():
        T2_uniform[seg == label] = t2_val

    # Compute intra-tissue texture modulation from R2* and M0
    R2star = np.array(R2star, dtype=np.float64)
    M0 = np.array(M0, dtype=np.float64)
    R2star[np.isnan(R2star)] = 0
    M0[np.isnan(M0)] = 0

    pct_r2star = np.zeros_like(seg, dtype=np.float64)
    pct_m0 = np.zeros_like(seg, dtype=np.float64)
    for label in t2_params:
        region_mask = (seg == label)
        if not region_mask.any():
            continue
        mean_r2star = np.mean(R2star[region_mask])
        mean_m0 = np.mean(M0[region_mask])
        if mean_r2star > 0:
            pct_r2star[region_mask] = R2star[region_mask] / mean_r2star
        if mean_m0 > 0:
            pct_m0[region_mask] = M0[region_mask] / mean_m0

    pct_combined = (pct_r2star + pct_m0) / 2.0
    T2_textured = T2_uniform * pct_combined

    # Gaussian smooth
    T2_smoothed = gaussian_filter(T2_textured, sigma=gaussian_sigma)
    T2_smoothed = np.maximum(T2_smoothed, 0)  # Clamp: smoothing can produce negatives at boundaries

    # Compute R2 = 1000 / T2 (ms to Hz) at 7T, only where T2 > 0, and drop the
    # implausible R2 > 300 Hz voxels (T2_simulation.m)
    R2 = np.zeros_like(T2_smoothed)
    valid = T2_smoothed > 0
    R2[valid] = 1000.0 / T2_smoothed[valid]
    R2[R2 > 300] = 0

    # Scale for 3T once: the reference saves T2_3T = T2/0.65 (T2_simulation.m) and
    # simulates the 3T GRE with R2*0.65 (GRESimulation.m), which are the same scaling
    # (1000/(T2/0.65) = 0.65*R2). Applying both to R2 would give 0.4225*R2_7T.
    if B0 == 3:
        T2_smoothed = T2_smoothed / 0.65
        R2 = R2 * 0.65

    return T2_smoothed, R2


def generate_dr_maps(seg, B0=7, angle_map=None, anisotropy=False, dr=DR_KERNEL):
    """
    Generate spatially-varying Dr (magnitude decay kernel) maps for the
    paramagnetic and diamagnetic susceptibility components.

    Both source types share the single empirical kernel ``dr`` (see the DR_KERNEL
    note above): paramagnetic sources are assigned ``dr`` in the deep/cortical
    grey-matter regions, diamagnetic sources ``dr`` in white matter. This is only
    needed for the anisotropy opt-in; the default (isotropic) chi-separation
    signal path applies the single scalar kernel voxel-wise instead (see
    generate_bids), which is exactly consistent with generate_r2prime.

    NOTE: this function is an EXPERIMENTAL opt-in used only when anisotropy=True.
    The original NeuroPoly translation used a theoretical static-dephasing sphere
    kernel (~755 Hz/ppm at 7T); it has been rebased onto the empirical single
    kernel ``dr`` so the whole pipeline shares one relaxivity scale. When
    anisotropy=True the diamagnetic (white-matter) kernel is modulated by
    sin^2(theta) of the fibre-to-field angle (maximal perpendicular to B0, zero
    parallel); the amplitude is the empirical kernel rather than the theoretical
    one, so absolute anisotropic values differ from the NeuroPoly original.

    Parameters
    ----------
    seg : numpy.ndarray
        3D tissue segmentation labels.
    B0 : float, optional
        Magnetic field strength in Tesla. Retained for API compatibility; the
        empirical kernel is applied field-agnostically (as chi-sep methods do),
        so B0 does not scale the amplitude. Default is 7.
    angle_map : numpy.ndarray or None, optional
        3D map of fiber-to-field angle in degrees. Required when anisotropy=True.
    anisotropy : bool, optional
        If True, use orientation-dependent Dr_neg for white matter. Default is False.
    dr : float, optional
        Magnitude decay kernel in Hz/ppm. Default is DR_KERNEL (137.0).

    Returns
    -------
    dr_pos : numpy.ndarray
        Paramagnetic relaxivity map in Hz/ppm (non-zero in gray matter regions).
    dr_neg : numpy.ndarray
        Diamagnetic relaxivity map in Hz/ppm (non-zero in white matter).
    """
    # Dr_pos: single kernel in the (non-WM) grey-matter regions
    non_wm_labels = [1, 2, 3, 4, 5, 6, 7, 9, 10, 11]

    dr_pos = np.zeros_like(seg, dtype=np.float64)
    for label in non_wm_labels:
        dr_pos[seg == label] = dr

    # Dr_neg: depends on anisotropy flag
    dr_neg = np.zeros_like(seg, dtype=np.float64)
    wm_mask = (seg == 8)

    if anisotropy and angle_map is not None:
        # Orientation-dependent: single kernel modulated by sin^2(theta)
        angle_rad = np.deg2rad(angle_map.astype(np.float64))
        dr_neg[wm_mask] = dr * np.sin(angle_rad[wm_mask])**2
    else:
        # Isotropic single kernel for WM
        dr_neg[wm_mask] = dr

    dr_neg[np.isnan(dr_neg)] = 0

    return dr_pos, dr_neg


def generate_dr_maps_ridani(seg, theta, B0=7, anisotropic=True, dr_fixed=None):
    """
    Generate the paramagnetic/diamagnetic R2' relaxivity (Dr) maps (calculate_Dr.m).

    Paramagnetic (Dr_pos), non-WM regions [1,2,3,4,5,6,7,9,10,11]:
        Dr_pos = (2*pi * 2*pi * 42.58 * B0) / (9*sqrt(3))
    (0 in WM label 8, 0 elsewhere).

    Diamagnetic (Dr_neg), WM label 8:
        anisotropic=True  : Dr_neg = 0.5 * 42.58 * 2*pi * B0 * sin(theta_rad)^2
        anisotropic=False : Dr_neg = 700.8 (the constant option in calculate_Dr.m)

    NOTE: calculate_Dr.m hard-codes B0=7 in the numeric constants; ``B0`` here
    scales those expressions the same way the formulae are written, so B0=7
    reproduces the MATLAB exactly.

    Parameters
    ----------
    seg : numpy.ndarray
        3D SegmentedModel labels.
    theta : numpy.ndarray
        3D fibre-to-field angle map in degrees (generate_theta_from_v1); used only
        for the anisotropic Dr_neg.
    B0 : float
        Field strength in Tesla. Default 7 (matches calculate_Dr.m constants).
    anisotropic : bool
        If True, WM Dr_neg is the sin^2(theta) variable form; if False, the 700.8
        constant form. Default True.
    dr_fixed : float or None
        If given, both maps are rescaled so the paramagnetic relaxivity equals
        ``dr_fixed`` Hz/ppm (field-independent), preserving the sin^2(theta) shape.
        If None (default), the field-scaled static-dephasing magnitudes are used.

    Returns
    -------
    dr_pos_map : numpy.ndarray
        Paramagnetic relaxivity map (Hz).
    dr_neg_map : numpy.ndarray
        Diamagnetic relaxivity map (Hz).
    """
    seg = np.asarray(seg, dtype=np.float64)
    regions_to_modify = [1, 2, 3, 4, 5, 6, 7, 9, 10, 11]

    value_positive = (2 * np.pi * 2 * np.pi * 42.58 * B0) / (9 * np.sqrt(3))
    dr_pos_map = np.zeros_like(seg)
    for region in regions_to_modify:
        dr_pos_map[seg == region] = value_positive
    dr_pos_map[seg == 8] = 0

    wm = (seg == 8)
    dr_neg_map = np.zeros_like(seg)
    if anisotropic:
        theta = np.asarray(theta, dtype=np.float64)
        drneg = 0.5 * 42.58 * 2 * np.pi * B0 * np.sin(np.deg2rad(theta)) ** 2
        drneg[np.isnan(drneg)] = 0
        dr_neg_map[wm] = drneg[wm]
    else:
        # calculate_Dr.m hard-codes 700.8 at its fixed B0=7; the reference reaches other
        # fields by scaling Dr in the signal (GRESimulation.m multiplies by 3/7 at 3T),
        # so the field-consistent constant is 700.8 * (B0/7).
        dr_neg_map[wm] = 700.8 * (B0 / 7.0)

    if dr_fixed is not None:
        scale = dr_fixed / value_positive
        dr_pos_map = dr_pos_map * scale
        dr_neg_map = dr_neg_map * scale

    return dr_pos_map, dr_neg_map


def scale_maps_to_3t(R2, R2star, R1, seg, T2=None):
    """
    Scale tissue parameter maps from 7T to 3T field strength.

    Translated from NeuroPoly Susceptibility-Separation-Phantom Map_creation_3T.m.

    Parameters
    ----------
    R2 : numpy.ndarray
        R2 map in Hz at 7T.
    R2star : numpy.ndarray
        R2* map in Hz at 7T.
    R1 : numpy.ndarray
        R1 map in Hz at 7T.
    seg : numpy.ndarray
        Tissue segmentation labels.
    T2 : numpy.ndarray or None, optional
        T2 map in ms at 7T. If provided, also scaled.

    Returns
    -------
    dict
        Dictionary with keys 'R2', 'R2star', 'R1', and optionally 'T2',
        each containing the 3T-scaled map.
    """
    result = {
        'R2': np.array(R2, dtype=np.float64) * 0.65,
        'R2star': np.array(R2star, dtype=np.float64) * 0.5,
    }

    R1_3t = np.array(R1, dtype=np.float64).copy()
    for label, factor in R1_3T_DIVISION_FACTORS.items():
        mask = (seg == label)
        if mask.any():
            R1_3t[mask] = R1_3t[mask] / factor
    result['R1'] = R1_3t

    if T2 is not None:
        result['T2'] = np.array(T2, dtype=np.float64) / 0.65

    return result


# -----------------------------------------------------------------------------
# Faithful helpers ported from the Susceptibility-Separation-Phantom MATLAB utils
# (func/utils/{smooth3D.m, gradient_3D.m, sos.m, WaveletDenoising/Wavedec3Denoising.m}).
# -----------------------------------------------------------------------------

def smooth3d_fft(X, fwhm, vox=(1, 1, 1)):
    """
    3D Gaussian smoothing via FFT, port of smooth3D.m.

    dev = FWHM/2.35; the Gaussian is centred on an ndgrid of physical coordinates
    ((-dim/2 : dim/2-1)*vox) and normalised by ``sum(abs(GAUSS))`` before an
    FFT-domain multiply. Both the image and the kernel are transformed with an
    unshifted fftn (``fft3s``/``ifft3s`` in the MATLAB), so the returned array
    matches MATLAB's ``real(smooth3D(...))`` usage.

    Parameters
    ----------
    X : numpy.ndarray
        3D input volume.
    fwhm : float
        Full width at half maximum in mm.
    vox : sequence of float
        Voxel size in mm (3-element).

    Returns
    -------
    numpy.ndarray
        Smoothed volume (real part), same shape as X.
    """
    X = np.asarray(X, dtype=np.float64)
    dim = X.shape
    # ndgrid coordinates: (-n/2 : n/2-1) * vox, matching MATLAB smooth3D.m exactly.
    axes = [(np.arange(-d / 2, d / 2)) * v for d, v in zip(dim, vox)]
    X1, X2, X3 = np.meshgrid(axes[0], axes[1], axes[2], indexing='ij')
    dev = fwhm / 2.35
    gauss = np.exp(-(X1 ** 2 + X2 ** 2 + X3 ** 2) / (2 * dev ** 2))
    gauss = gauss / np.sum(np.abs(gauss))
    # MATLAB smooth3D uses fft3s = fftshift(fft(ifftshift(x))): the ifftshift moves the
    # centre-peaked Gaussian to the array ORIGIN so the convolution introduces NO spatial
    # shift. Working this through, S = ifftn(fftn(X) * fftn(ifftshift(gauss))). Omitting the
    # ifftshift convolves with a centre-peaked kernel and shifts the result by dim/2 in every
    # axis (the bug that zeroed the smooth-branch tissues); the ifftshift below fixes it.
    S = np.fft.ifftn(np.fft.fftn(X) * np.fft.fftn(np.fft.ifftshift(gauss)))
    return np.real(S)


def gradient_3d_midpoint(I, res=(1, 1, 1)):
    """
    Midpoint (central-difference) 3D gradient, port of gradient_3D.m
    method 0 (the default). One-sided differences at the two boundary planes
    along each axis, central differences in the interior, each divided by the
    corresponding voxel size in ``res``.

    Parameters
    ----------
    I : numpy.ndarray
        3D input volume.
    res : sequence of float
        Voxel size in mm (3-element).

    Returns
    -------
    (dx, dy, dz) : tuple of numpy.ndarray
        Gradient components along each axis.
    """
    I = np.asarray(I, dtype=np.float64)

    def _grad_axis(A, axis):
        g = np.empty_like(A)
        sl = [slice(None)] * A.ndim

        def s(a, b=None):
            idx = list(sl)
            idx[axis] = slice(a, b)
            return tuple(idx)

        def si(i):
            idx = list(sl)
            idx[axis] = i
            return tuple(idx)

        # first plane: I(2)-I(1)
        g[si(0)] = A[si(1)] - A[si(0)]
        # interior: 0.5*(I(k+1)-I(k-1))
        g[s(1, -1)] = 0.5 * (A[s(2, None)] - A[s(0, -2)])
        # last plane: I(end)-I(end-1)
        g[si(-1)] = A[si(-1)] - A[si(-2)]
        return g

    dx = _grad_axis(I, 0) / res[0]
    dy = _grad_axis(I, 1) / res[1]
    dz = _grad_axis(I, 2) / res[2]
    return dx, dy, dz


def sos(x, dim=-1, pnorm=2):
    """
    Square root of the sum of squares along an axis, port of sos.m.

        res = (sum(|x|^pnorm, dim))^(1/pnorm)

    Default reduces over the last axis with pnorm=2.
    """
    x = np.asarray(x, dtype=np.float64)
    return (np.sum(np.abs(x) ** pnorm, axis=dim)) ** (1.0 / pnorm)


def wavelet_denoise(inmat, threshold, level, wavelet, method, mask=None):
    """
    Wavelet-domain denoising, port of Wavedec3Denoising.m.

    Uses pywt.wavedecn / waverecn (db2, ``level`` levels) and applies a
    hard / soft / verysoft threshold to every detail (and approximation) band,
    with the optional mask-weighting logic from the MATLAB (a band coefficient is
    only eligible for thresholding where the all-ones decomposition is NOT much
    larger than the mask decomposition, i.e. away from the mask's own edges).

    NOTE: pywt is algorithmically equivalent to MATLAB wavedec3, not
    byte-identical (different boundary handling / coefficient ordering), so the
    denoised output matches the MATLAB in behaviour but not bit-for-bit.

    Parameters
    ----------
    inmat : numpy.ndarray
        3D input volume.
    threshold : float
        Threshold (same units as the wavelet coefficients).
    level : int
        Number of decomposition levels (MATLAB L; the phantom uses 8).
    wavelet : str
        Wavelet name (the phantom uses 'db2').
    method : str
        'hard', 'soft', or 'verysoft'.
    mask : numpy.ndarray or None
        Optional weighting mask (same shape as inmat). Matches the MATLAB
        varargin{1} mask-weighting term.

    Returns
    -------
    numpy.ndarray
        Denoised volume (complex-capable; callers take abs(real(.))).
    """
    import pywt  # lazy import

    inmat = np.asarray(inmat, dtype=np.float64)
    coeffs = pywt.wavedecn(inmat, wavelet, level=level)

    # Build the per-band mask weighting (w_mask.dec) as in the MATLAB: for each
    # band, compare the wavedec of ones(size) against the wavedec of the mask.
    wmask = None
    if mask is not None:
        mask = np.asarray(mask, dtype=np.float64)
        cmask = pywt.wavedecn(mask, wavelet, level=level)
        cones = pywt.wavedecn(np.ones_like(mask), wavelet, level=level)
        wmask = []
        for cm, co in zip(cmask, cones):
            if isinstance(cm, dict):
                wm = {}
                for key in cm:
                    m = cm[key]
                    o = co[key]
                    w = np.ones_like(o)
                    w[np.abs(o) > 1.1 * np.abs(m)] = 0
                    w[np.abs(o) <= 1.1 * np.abs(m)] = 1
                    w[np.abs(m) < 0.01] = 1
                    wm[key] = w
                wmask.append(wm)
            else:
                m = cm
                o = co
                w = np.ones_like(o)
                w[np.abs(o) > 1.1 * np.abs(m)] = 0
                w[np.abs(o) <= 1.1 * np.abs(m)] = 1
                w[np.abs(m) < 0.01] = 1
                wmask.append(w)

    # Global max over all bands (for the 'verysoft' rescale factor). The MATLAB
    # computes max(abs(y_r.dec{k}(:))) per band k.
    def _threshold_band(band, wband):
        band = band.astype(np.complex128)
        w = np.ones_like(band, dtype=bool) if wband is None else (wband != 0)
        below = (np.abs(band) < threshold) & w
        keep = ~((np.abs(band) < threshold) & w)
        if method == 'hard':
            band[below] = 0
        elif method == 'soft':
            band[below] = 0
            ang = np.angle(band[keep])
            band[keep] = band[keep] - np.exp(1j * ang) * threshold
        elif method == 'verysoft':
            band[below] = 0
            mx = np.max(np.abs(band)) if band.size else 0.0
            denom = (mx - threshold)
            if denom != 0:
                ang = np.angle(band[keep])
                band[keep] = mx / denom * (band[keep] - np.exp(1j * ang) * threshold)
        else:
            raise ValueError(f"Unknown wavelet denoising method: {method}")
        return band

    for i, band in enumerate(coeffs):
        wband_group = wmask[i] if wmask is not None else None
        if isinstance(band, dict):
            for key in band:
                wband = wband_group[key] if wband_group is not None else None
                band[key] = _threshold_band(band[key], wband)
        else:
            coeffs[i] = _threshold_band(band, wband_group)

    out = pywt.waverecn(coeffs, wavelet)
    # waverecn may pad by one sample per level; crop back to input shape.
    slices = tuple(slice(0, s) for s in inmat.shape)
    return out[slices]


def generate_theta_from_v1(v1, B0_dir=np.array([0, 0, 1]), mask=None):
    """
    Compute the fibre-to-field angle theta (degrees) from the primary eigenvector
    V1, port of the PhantomCreation.m "Theta" block.

    The MATLAB uses (with B0 along z, i.e. the in-plane components are 1:2):
        numerator   = sum(V1(:,:,:,1:2).^2, 4)
        denominator = sum(V1.^2, 4).^2      % NOTE: the denominator is SQUARED
        sin2        = numerator ./ denominator
        theta       = asin(sqrt(sin2)) * 180/pi

    This reproduces that expression EXACTLY, including the squared denominator
    (a quirk of the original code). The "in-plane" components are taken as those
    perpendicular to ``B0_dir``; for the default z-oriented B0 these are the x,y
    components, matching V1(:,:,:,1:2).

    Parameters
    ----------
    v1 : numpy.ndarray
        4D array (x, y, z, 3) of the primary eigenvector.
    B0_dir : numpy.ndarray
        B0 direction (3-element). Default [0, 0, 1].
    mask : numpy.ndarray or None
        Optional 3D ROI mask; V1 is zeroed outside it before the computation
        (matching the MATLAB roi_mask multiply). If None, the whole volume is used.

    Returns
    -------
    numpy.ndarray
        theta in degrees (3D). NaNs (from zero-norm voxels) are left as produced,
        as in the MATLAB (they are handled downstream).
    """
    v1 = np.asarray(v1, dtype=np.float64)
    B0_dir = np.asarray(B0_dir, dtype=np.float64)
    B0_dir = B0_dir / np.linalg.norm(B0_dir)

    if mask is not None:
        v1 = v1 * (mask[..., None] != 0)

    # component index parallel to B0 (the "z" axis in the default case)
    par_axis = int(np.argmax(np.abs(B0_dir)))
    perp_axes = [a for a in range(3) if a != par_axis]

    numerator = np.sum(v1[..., perp_axes] ** 2, axis=-1)
    denominator = np.sum(v1 ** 2, axis=-1) ** 2  # squared denominator, as in PhantomCreation.m
    with np.errstate(divide='ignore', invalid='ignore'):
        sin2 = numerator / denominator
        theta = np.arcsin(np.sqrt(sin2)) * (180.0 / np.pi)
    return theta


def apply_wm_anisotropy(chi_neg, wm_tract_mask, theta, R1=None, seg=None,
                        tract_params=None, region8_r1_weighting=True,
                        noise_mean=-0.04, noise_std=0.05, noise_seed=0):
    """
    Apply per-tract white-matter susceptibility anisotropy to chi- (the "Apparent
    susceptibility" block of PhantomCreation.m).

    For each WM tract label (1..11) in ``wm_tract_mask`` the apparent diamagnetic
    susceptibility is
        chi_neg = delta_chi * cos^2(theta) + chi_0
    with (delta_chi, chi_0) taken from the phantom's deltaX_values/Xzero_values
    (WM_TRACT_ANISOTROPY_ARRAYS) and theta the fibre-to-field angle in DEGREES
    (see generate_theta_from_v1). This overwrites chi- in the union of the WM
    tracts, exactly as the MATLAB replaces ``chi_negative_data(segmentation==region)``.

    Parameters
    ----------
    chi_neg : numpy.ndarray
        3D diamagnetic susceptibility map (ppm). Modified in the WM-tract voxels.
    wm_tract_mask : numpy.ndarray
        3D white_matter_mask with tract labels 1..11 (0 elsewhere).
    theta : numpy.ndarray
        3D fibre-to-field angle map in degrees (from generate_theta_from_v1).
    R1 : numpy.ndarray or None
        3D R1 map, used for the region-8 R1-weighting step below (only when
        ``region8_r1_weighting`` and ``seg`` are provided).
    seg : numpy.ndarray or None
        3D SegmentedModel labels; region 8 (generic WM) is where the R1-weighting
        is applied in PhantomCreation.m.
    tract_params : dict or None
        {label: (delta_chi, chi_0)}. Default WM_TRACT_ANISOTROPY_ARRAYS.
    region8_r1_weighting : bool
        If True and R1 and seg are given, apply the R1-percentage texture in
        SegmentedModel region 8.
    noise_mean, noise_std : float
        Mean and standard deviation of the Gaussian noise added to the
        R1-percentage term at each of the three iterations. Defaults (-0.04, 0.05)
        are the eta ~ N(-0.04, 0.05) of Ridani et al. (MRM 10.1002/mrm.70468) —
        the published GitHub PhantomCreation.m instead uses N(0, 0.01), but the
        paper's OSF ground truth is only consistent with the paper's parameters
        (fitted magnitude scale 0.92 ~= (1-0.04)^3 and residual scatter 0.0038 ~=
        sqrt(3)*0.05*|chi|). Set noise_std=0 for the deterministic term only.
    noise_seed : int or None
        Seed for the noise generator, so the (otherwise random) texture is
        reproducible. Default 0. Ignored when ``noise_std`` is 0 or None.

    Returns
    -------
    numpy.ndarray
        chi_neg with anisotropic WM susceptibility (float, NaNs -> 0).
    """
    if tract_params is None:
        tract_params = WM_TRACT_ANISOTROPY_ARRAYS

    chi_neg = np.asarray(chi_neg, dtype=np.float64).copy()
    theta = np.asarray(theta, dtype=np.float64)

    # Build the delta_X and Xzero maps and the apparent susceptibility Xapp
    # exactly as PhantomCreation.m: Xapp = deltaX.*cos(theta*pi/180).^2 + Xzero.
    delta_map = np.zeros_like(chi_neg)
    xzero_map = np.zeros_like(chi_neg)
    tract_union = np.zeros_like(chi_neg, dtype=bool)
    for label, (delta_chi, chi_0) in tract_params.items():
        m = (wm_tract_mask == label)
        if not m.any():
            continue
        delta_map[m] = delta_chi
        xzero_map[m] = chi_0
        tract_union |= m

    xapp = delta_map * (np.cos(theta * np.pi / 180.0) ** 2) + xzero_map

    # Region-8 (WM in SegmentedModel) R1-percentage weighting: three iterations of
    # xapp *= (pct + N(noise_mean, noise_std)), where pct = R1/mean(R1) over the
    # region. The noise generator is seeded (noise_seed) so the texture is
    # reproducible (the reference's normrnd is unseeded).
    region8 = (seg == 8) if seg is not None else tract_union
    if region8_r1_weighting and R1 is not None and seg is not None:
        R1 = np.asarray(R1, dtype=np.float64)
        if region8.any():
            mean_r1 = np.mean(R1[region8])
            if mean_r1 != 0:
                pct = np.zeros_like(chi_neg)
                pct[region8] = R1[region8] / mean_r1
                rng = np.random.default_rng(noise_seed) if noise_std else None
                for _ in range(3):
                    weight = pct if not noise_std else pct + rng.normal(noise_mean, noise_std, size=pct.shape)
                    xapp = np.where(region8, xapp * weight, xapp)

    # Replace chi- in the SegmentedModel WM (label 8), exactly as PhantomCreation.m
    # (`chi_negative_data(segmentation==8) = Xapp_masked(...)`). The white-matter tract
    # mask supplies the per-tract delta_chi/chi_0; it covers ~99% of WM(8), and the
    # uncovered WM voxels get xapp≈0 there, matching the reference.
    overwrite = region8 if seg is not None else tract_union
    chi_neg[overwrite] = xapp[overwrite]
    chi_neg[np.isnan(chi_neg)] = 0
    return chi_neg


def _build_chisep_component(seg, R1, R2star, weighting_between_models,
                            r12chi, r2star2chi, base_chi, smooth_fwhm, voxel_size,
                            hg_mask_index):
    """
    Build ONE chi component (chi+ or chi-) bottom-up per PhantomCreationFunction.m.

    ``r12chi``/``r2star2chi`` are per-label 1-based lists of the R1 / R2* modulation
    coefficients for this component; ``base_chi`` is the per-label base value
    (chipos or chineg). ``hg_mask_index`` is the boolean LG_mask (HighGrad==0|1).
    Returns Chimap5 = W^4*Chimap3 + (1-W^4)*Chimap4.
    """
    shape = seg.shape
    chimap3 = np.zeros(shape, dtype=np.float64)
    chimap4 = np.zeros(shape, dtype=np.float64)
    prob_acc = np.zeros(shape, dtype=np.float64)

    NSTD = 3
    smoothThresh = 0.9
    smoothThresh2 = 0.05

    labels = sorted(base_chi.keys())
    for k in labels:
        mask_k = (seg == k)
        n = int(mask_k.sum())
        if n <= 1:
            continue

        # FAITHFUL: PhantomCreationFunction.m calls smooth3D(Mask, FWHM_V, [1,1,1]) — i.e. the
        # probability-blend Gaussian FWHM is in VOXEL units ([1,1,1]), NOT the real voxel size.
        # Using the real 0.64 mm here widens the kernel ~1.5x, over-spreading the tissue
        # probabilities (over-reduces the hard-branch tissues like blood and smears deep-GM
        # interiors low). Pass [1,1,1] to match the reference exactly.
        mask_smooth = np.real(smooth3d_fft(mask_k.astype(np.float64), smooth_fwhm, (1.0, 1.0, 1.0)))
        r2s_mean = np.mean(R2star[mask_k])
        r1_mean = np.mean(R1[mask_k])
        chipos_k = base_chi[k]

        if k <= 10:
            prob_acc += mask_smooth
            lg = hg_mask_index  # boolean over full volume
            # chitemp over the LG voxels
            chitemp = (r2star2chi[k] * (R2star[lg] - r2s_mean)
                       + r12chi[k] * (R1[lg] - r1_mean))
            ms_lg = mask_smooth[lg]

            sel_hi = ms_lg > smoothThresh
            if sel_hi.any():
                mod_std = np.std(chitemp[sel_hi], ddof=1) if sel_hi.sum() > 1 else 0.0
                mod_mean = np.mean(chitemp[sel_hi])
            else:
                mod_std = 0.0
                mod_mean = 0.0
            clamp = (ms_lg > smoothThresh2) & (np.abs(chitemp - mod_mean) > NSTD * mod_std)
            chitemp = chitemp.copy()
            chitemp[clamp] = mod_mean

            add3 = np.zeros(shape, dtype=np.float64)
            add3[lg] = ms_lg * (chipos_k + chitemp)
            chimap3 += add3

            # second clamp pass (Chimap4 uses the re-clamped chitemp)
            if sel_hi.any():
                mod_std = np.std(chitemp[sel_hi], ddof=1) if sel_hi.sum() > 1 else 0.0
                mod_mean = np.mean(chitemp[sel_hi])
            else:
                mod_std = 0.0
                mod_mean = 0.0
            clamp = (ms_lg > smoothThresh2) & (np.abs(chitemp - mod_mean) > NSTD * mod_std)
            chitemp[clamp] = mod_mean

            add4 = np.zeros(shape, dtype=np.float64)
            add4[lg] = ms_lg * (chipos_k + chitemp)
            chimap4 += add4
        else:
            idx = mask_k
            chitemp = (r2star2chi[k] * (R2star[idx] - r2s_mean)
                       + r12chi[k] * (R1[idx] - r1_mean))
            # In the MATLAB, Mask(indexes) is all-ones inside the region, so the
            # (Mask>smoothThresh) selection is the whole region and the two
            # inequality-clamps (chitemp>m+3s AND chitemp<m+3s) together set
            # EVERY voxel to modulation_mean.
            # Reproduces the MATLAB clamp, which sets chitemp to its mean over the region.
            mod_mean = np.mean(chitemp)
            chitemp = np.full_like(chitemp, mod_mean)

            prob_here = (1.0 - prob_acc[idx])  # (Mask - ProbabilityAccumulated)
            chimap3[idx] += prob_here * (chipos_k + chitemp)

            # second pass: chitemp already flat -> mean unchanged
            mod_mean = np.mean(chitemp)
            chitemp = np.full_like(chitemp, mod_mean)
            chimap4[idx] += prob_here * (chipos_k + chitemp)

    W4 = weighting_between_models ** 4
    return W4 * chimap3 + (1.0 - W4) * chimap4


def generate_chisep_maps(seg, mask, R1, R2star, raw_field, high_grad,
                         voxel_size=(0.64, 0.64, 0.64), tissue_params=None,
                         boundary_smooth_fwhm=1.2, v1_map=None,
                         wm_tract_mask=None, anisotropy=False,
                         B0_dir=np.array([0, 0, 1]), apply_brain_mask=True,
                         enforce_sign=True):
    """
    Build paramagnetic (chi+) and diamagnetic (chi-) susceptibility maps BOTTOM-UP,
    a port of PhantomCreationFunction.m (+ the anisotropy block of
    PhantomCreation.m).

    chi+ and chi- are each constructed
    independently from the per-tissue base values (chipos / chineg) plus real
    intra-tissue texture derived from the wavelet-denoised R1 and R2* maps:

        chitemp = R2star2chi*(R2* - tissue_mean) + R12chi*(R1 - tissue_mean)

    with a NSTD=3 outlier clamp, a smooth3D(FWHM=1.2) probability blend, and a
    two-model field-gradient weighting
        Chimap5 = W^4 * Chimap3 + (1-W^4) * Chimap4,  W = cos(fieldgradient).
    See PhantomCreationFunction.m for the exact construction.

    Parameters
    ----------
    seg : numpy.ndarray
        3D SegmentedModel labels (1..16), matching CHISEP_TISSUE_PARAMS.
    mask : numpy.ndarray
        3D brain mask (applied to the outputs).
    R1 : numpy.ndarray
        3D R1 map (1/T1). Wavelet-denoised internally (threshold 25/1000, db2,
        'verysoft', mask R1!=0), per the MATLAB.
    R2star : numpy.ndarray
        3D R2* map (1/T2*). Wavelet-denoised internally (threshold 45/10, db2,
        'soft').
    raw_field : numpy.ndarray
        3D raw field map; its gradient magnitude drives the two-model weighting.
    high_grad : numpy.ndarray
        3D high-gradient mask (0/1); defines the LG mask and modulates the field
        gradient.
    voxel_size : tuple of float
        Voxel size in mm. Default (0.64, 0.64, 0.64).
    tissue_params : dict or None
        Per-tissue 6-tuples (chipos, chineg, R12chipos, R2star2chipos, R12chineg,
        R2star2chineg). Default CHISEP_TISSUE_PARAMS.
    boundary_smooth_fwhm : float
        FWHM (mm) for smooth3D probability blending. Default 1.2.
    v1_map : numpy.ndarray or None
        4D (x,y,z,3) primary-eigenvector map; required when anisotropy=True.
    wm_tract_mask : numpy.ndarray or None
        3D white_matter_mask with tract labels 1..11; required when anisotropy=True.
    anisotropy : bool
        If True, overwrite chi- in the WM tracts with the apparent
        (orientation-dependent) susceptibility (apply_wm_anisotropy).
    B0_dir : numpy.ndarray
        B0 direction for the theta computation. Default [0, 0, 1].

    Returns
    -------
    chi_pos : numpy.ndarray (float32)
        Paramagnetic susceptibility map (ppm).
    chi_neg : numpy.ndarray (float32)
        Diamagnetic susceptibility map (ppm).
    """
    if tissue_params is None:
        tissue_params = CHISEP_TISSUE_PARAMS

    seg = np.asarray(seg, dtype=np.float64)
    mask = np.asarray(mask, dtype=np.float64)
    R1 = np.asarray(R1, dtype=np.float64)
    R2star = np.asarray(R2star, dtype=np.float64)
    raw_field = np.asarray(raw_field, dtype=np.float64)
    high_grad = np.asarray(high_grad, dtype=np.float64)
    vox = tuple(voxel_size)

    # Wavelet denoise R1 (verysoft) and R2* (soft), matching PhantomCreationFunction.m.
    R1_dn = np.abs(np.real(wavelet_denoise(R1, 25.0 / 1000.0, 8, 'db2', 'verysoft', mask=(R1 != 0).astype(np.float64))))
    R2star_dn = np.abs(np.real(wavelet_denoise(R2star, 45.0 / 10.0, 8, 'db2', 'soft', mask=(R1_dn != 0).astype(np.float64))))

    # Field-gradient two-model weighting (WeightingBetweenModels = cos(fieldgradient)).
    gx, gy, gz = gradient_3d_midpoint(raw_field, res=(1, 1, 1))
    fieldgradient = sos(np.stack([gx, gy, gz], axis=-1), dim=-1)
    fieldgradient[seg >= 11] = 0
    fieldgradient = fieldgradient * high_grad
    nz = fieldgradient != 0
    fieldgradient[nz & (fieldgradient > 0.2)] = 0.2
    fieldgradient[nz & (fieldgradient < 0.05)] = 0.05
    nz = fieldgradient != 0
    fieldgradient[nz] = (fieldgradient[nz] - 0.05) / (0.2 - 0.05)
    weighting_between_models = np.cos(fieldgradient)

    # LG mask index: HighGrad == 0 or == 1 (i.e. essentially the whole defined volume).
    hg_mask_index = (high_grad == 0) | (high_grad == 1)

    # Per-label modulation coefficient lookups (1-based labels).
    r12chipos = {k: v[2] for k, v in tissue_params.items()}
    r2star2chipos = {k: v[3] for k, v in tissue_params.items()}
    r12chineg = {k: v[4] for k, v in tissue_params.items()}
    r2star2chineg = {k: v[5] for k, v in tissue_params.items()}
    base_chipos = {k: v[0] for k, v in tissue_params.items()}
    base_chineg = {k: v[1] for k, v in tissue_params.items()}

    chi_pos = _build_chisep_component(
        seg, R1_dn, R2star_dn, weighting_between_models,
        r12chipos, r2star2chipos, base_chipos, boundary_smooth_fwhm, vox, hg_mask_index)
    chi_neg = _build_chisep_component(
        seg, R1_dn, R2star_dn, weighting_between_models,
        r12chineg, r2star2chineg, base_chineg, boundary_smooth_fwhm, vox, hg_mask_index)

    # Optional WM susceptibility anisotropy (chi- only), per PhantomCreation.m.
    if anisotropy:
        if v1_map is None or wm_tract_mask is None:
            raise ValueError("anisotropy=True requires both v1_map and wm_tract_mask")
        theta = generate_theta_from_v1(v1_map, B0_dir=B0_dir, mask=(seg == 8))
        chi_neg = apply_wm_anisotropy(chi_neg, wm_tract_mask, theta, R1=R1_dn, seg=seg)

    # Enforce the physical sign of each source (paramagnetic chi+ >= 0, diamagnetic
    # chi- <= 0). The R1/R2* modulation can otherwise push a few voxels past zero.
    if enforce_sign:
        chi_pos = np.maximum(chi_pos, 0.0)
        chi_neg = np.minimum(chi_neg, 0.0)

    # Restrict to the brain mask unless a whole-head map is requested.
    if apply_brain_mask:
        brain = (mask > 0)
        chi_pos = chi_pos * brain
        chi_neg = chi_neg * brain
    chi_pos[np.isnan(chi_pos)] = 0
    chi_neg[np.isnan(chi_neg)] = 0

    return chi_pos.astype(np.float32), chi_neg.astype(np.float32)


def generate_phase_offset(M0, mask, dims):
    """
    Generate a suitable phase offset.

    Parameters
    ----------
    M0 : numpy.ndarray
        The initial magnetization.
    mask : numpy.ndarray
        A binary mask that indicates the internal region of interest.
    dims : tuple of int
        The dimensions of the input image.

    Returns
    -------
    numpy.ndarray
        The phase offset of the input image.

    """

    c, w = _center_of_mass(M0)
    
    x, y, z = np.meshgrid(
        np.arange(1, dims[1]+1)-c[1],
        np.arange(1, dims[0]+1)-c[0],
        np.arange(1, dims[2]+1)-c[2]
    )
    
    temp = (x/w[1])**2 + (y/w[0])**2 + (z/w[2])**2
    
    max_temp = np.max(temp[mask != 0])
    min_temp = np.min(temp[mask != 0])
    
    phase_offset = -temp / (max_temp - min_temp) * np.pi

    return phase_offset


def generate_shimmed_field(field, mask, order=2):
    """
    Simulate field shimming by fitting the field with second- and third-order Legendre polynomials.

    Parameters
    ----------
    field : numpy.ndarray
        3D array representing the magnetic field to fit.
    mask : numpy.ndarray
        3D binary array. Must be the same shape as `field`. A True value at a coordinate will 
        include that point in the fit.
    order : int, optional
        The order of the polynomial to fit. Must be 0, 1, or 2. Default is 2.

    Returns
    -------
    FIT3D : numpy.ndarray
        3D array representing the fitted field.
    Residuals : numpy.ndarray
        3D array representing the residuals of the fit.
    b : numpy.ndarray
        1D array representing the coefficients of the fitted polynomial.

    Raises
    ------
    ValueError
        If `field` and `mask` shapes are not the same.
    """

    dim = field.shape
    
    ## for volume fitting
    #mask = np.ones(mask.shape)
    indices = np.nonzero(mask)
    x1, y1, z1 = indices
    R = field[indices]
    b = None
    
    if len(indices[0]) > (3*order)**2:
        model = _create_model(x1, y1, z1, dim, order)
        b = np.linalg.pinv(model) @ R
        temp = R - model @ b
        del model, R
        
        indices = np.meshgrid(*[range(d) for d in dim], indexing='ij')
        x1, y1, z1 = [ind.flatten() for ind in indices]
        model = _create_model(x1, y1, z1, dim, order)
        
        Fit = model @ b
        del model
        
        FIT3D = Fit.reshape(dim)
        Residuals = (field-FIT3D)
    else:
        FIT3D = np.zeros_like(field)
        Residuals = (field-FIT3D) * mask
    
    return FIT3D, Residuals, b


# ---------------------------------------------------------------------------
# Hollow-cylinder multi-compartment white-matter GRE model.
#
# Wharton & Bowtell (2012, PNAS 109:18559) model the myelin sheath as an infinite
# hollow cylinder of material with a cylindrically-symmetric, radially-oriented
# anisotropic susceptibility tensor (isotropic part chi_I, anisotropic part chi_A).
# A myelinated-axon voxel then holds three water pools — myelin water (MW), axonal
# water (AW) and extra-axonal water (EW) — each with a volume fraction f, a T2, and
# a theta-dependent resonance-frequency offset (theta = fibre-to-B0 angle):
#
#   S(TE) = S0 · e^{i·2π·f_bulk·TE} · Σ_p  f_p · e^{−TE/T2_p} · e^{i·2π·Δf_p(θ)·TE}
#
# This makes the multi-echo magnitude non-mono-exponential and the phase non-linear,
# with the compartment frequencies (and hence the whole signal shape) depending on
# theta — so a fit of a single-orientation multi-echo GRE recovers theta and the
# myelin-water fraction. The shipped scalar-chi + mono-exponential model does NOT
# encode theta in the signal shape; this branch is the fix.
#
# The three frequency closed forms, the seed/calibrated parameters, and the wiring
# recipe are ported verbatim from the de-risked prototype at
# prototypes/hollow_cylinder/hollow_cylinder.py (see its REPORT.md for the
# literature validation: analytical self-consistency, empirical realism vs
# Wharton & Bowtell, and theta/MWF recoverability to ~1° at SNR 100).
#
# References:
#   Wharton S, Bowtell R. Fiber orientation-dependent white matter contrast in
#     gradient echo MRI. PNAS 2012;109:18559.
#   Yablonskiy & Sukstanskii, MRM 2014;71:2059; Nam et al., NeuroImage 2015;116:214.
# ---------------------------------------------------------------------------

# 1H gyromagnetic ratio / 2π (Hz/T). Matches the prototype exactly (42.577e6) so the
# wired-in model reproduces hollow_cylinder.py to ~1e-6; the bulk-phase term below
# keeps the pipeline's own 42.58 MHz/T convention for the common field phase.
GAMMA_BAR_HC = 42.577e6

# Calibrated white-matter hollow-cylinder parameters (prototype WMParams defaults).
# chi_I/chi_A/E in SI (dimensionless, i.e. ppm × 1e-6); g dimensionless; T2 in seconds.
WM_HC_PARAMS = {
    "chi_I": -0.06e-6,   # isotropic susceptibility (W&B Table 3: -0.06±0.02)
    "chi_A": -0.10e-6,   # anisotropic susceptibility (W&B Table 3: -0.12±0.02; seed -0.1)
    "E": 0.02e-6,        # isotropic exchange offset (ppm)
    "g": 0.7,            # g-ratio (W&B 0.7-0.8)
    "T2_M": 10e-3,       # myelin-water T2 (~10 ms)
    "T2_A": 64e-3,       # axonal-water T2 (long pool)
    "T2_E": 48e-3,       # extra-axonal-water T2 (long pool)
    "f_axon": 0.55,      # axonal fraction of the NON-myelin water
    "R2p_meso": 0.0,     # optional common mesoscopic R2' (Hz); TODO: still 0 (prototype)
}


def _hc_freq_axon(theta, B0, chi_A, g):
    """Intra-axonal water frequency offset (Hz).

    Field inside an infinite cylinder is uniform, driven ENTIRELY by chi_A:
        Δf_A(θ) = w0 · (3/4) · chi_A · ln(1/g) · sin²θ,   w0 = γ̄·B0.
    Vanishes at θ=0, as g→1 (no myelin) or chi_A→0. Ported from
    hollow_cylinder.freq_axon."""
    w0 = GAMMA_BAR_HC * B0
    return w0 * 0.75 * chi_A * np.log(1.0 / g) * np.sin(theta) ** 2


def _hc_freq_extra(theta):
    """Extra-axonal (extracellular) water frequency offset (Hz): reference ≈ 0.
    Ported from hollow_cylinder.freq_extra."""
    theta = np.asarray(theta, dtype=float)
    return np.zeros_like(theta)


def _hc_freq_myelin(theta, B0, chi_I, chi_A, g, E):
    """Myelin (sheath) water frequency offset (Hz), hollow-cylinder annular avg + E:

        Δf_M(θ) = w0 · [ (chi_I/2)(2/3 − sin²θ)
                         + chi_A(1/12 − (5/12) sin²θ)
                         + (3/4) chi_A ln(1/g) sin²θ + E ].

    Ported from hollow_cylinder.freq_myelin."""
    s2 = np.sin(theta) ** 2
    w0 = GAMMA_BAR_HC * B0
    iso_term = chi_I * (2.0 / 3.0 - s2) / 2.0
    aniso_term = chi_A * (1.0 / 12.0 - 5.0 / 12.0 * s2)
    ln_term = 0.75 * chi_A * np.log(1.0 / g) * s2
    return w0 * (iso_term + aniso_term + ln_term + E)


def hc_compartment_freqs(theta, B0, p=None):
    """Return (Δf_myelin, Δf_axon, Δf_extra) in Hz for fibre-to-B0 angle ``theta``
    (radians) at field ``B0`` (T). ``p`` (dict) overrides WM_HC_PARAMS entries.

    Matches hollow_cylinder.compartment_freqs; exposed for tests/verification."""
    q = dict(WM_HC_PARAMS)
    if p:
        q.update(p)
    return (_hc_freq_myelin(theta, B0, q["chi_I"], q["chi_A"], q["g"], q["E"]),
            _hc_freq_axon(theta, B0, q["chi_A"], q["g"]),
            _hc_freq_extra(theta))


def hc_mwf_from_myelin_content(chi_neg, chi_neg_ref=-0.038, mwf_ref=0.12,
                               mwf_min=0.03, mwf_max=0.25):
    """Map diamagnetic (myelin) susceptibility content χ⁻ (in PPM) to a
    myelin-water fraction.

    ``chi_neg`` and ``chi_neg_ref`` are in ppm — the unit of the phantom's
    susceptibility maps and of every caller in this module. (The original default
    reference was written in SI, −0.10e-6; fed ppm inputs, the ratio blew up by
    ~1e6 and every WM voxel clipped to ``mwf_max``, flattening all myelin-driven
    texture.)

    More diamagnetic myelin ⇒ larger MWF. We use a simple monotone-linear mapping,
    anchored so that the Ridani-phantom WM-mean myelin content ``chi_neg_ref``
    (−0.038 ppm) maps to the reference MWF (0.12):

        MWF = clip( mwf_ref · |χ⁻| / |χ_neg_ref|,  mwf_min, mwf_max )

    The anchor is deliberately the phantom's WM mean rather than the prototype's
    −0.10 ppm chi-sep seed: with the −0.10 ppm anchor a WM-mean voxel would land
    at MWF ≈ 0.05, below the physiological ≈0.10–0.15 band, whereas anchoring the
    WM-mean χ⁻ to 0.12 centres WM at a physiological MWF with spread coming from
    the χ⁻ texture.

    Voxels with little diamagnetic content get the ``mwf_min`` floor (small myelin
    pool). The clip keeps MWF in a physiological band (≈3–25%). A more biophysical
    calibration (e.g. a saturating χ⁻→MWF curve, or a per-tract mapping) is a
    documented TODO; this monotone form is enough to make θ/MWF encode into the
    signal shape, which is the point of the wired-in model."""
    frac = mwf_ref * np.abs(chi_neg) / abs(chi_neg_ref)
    return np.clip(frac, mwf_min, mwf_max)


def hc_wm_signal(TE, theta, B0, mwf, bulk_freq=0.0, S0=1.0, p=None, R2p_meso=None):
    """Complex hollow-cylinder WM signal at a single echo time ``TE`` (scalar).

    ``theta`` (rad), ``mwf``, ``bulk_freq`` (Hz) and ``R2p_meso`` (Hz) may be scalars
    or arrays; the result broadcasts to their common shape. Volume fractions come from
    ``mwf`` (myelin) and the ``f_axon`` split of the remaining water. This reproduces
    hollow_cylinder.gre_signal echo-by-echo (with the same TE/θ/B0/params), and is
    the per-voxel WM factor used inside :func:`generate_signal`'s multicompartment
    branch (there ``bulk_freq`` is left 0 because the common field phase is applied
    by the outer bulk-phase term).

    ``R2p_meso`` is the mesoscopic reversible dephasing rate R2' (Hz) applied on top of
    the compartment T2 decay. Pass the phantom's source R2' (Dr_pos*|chi+| +
    Dr_neg*|chi-|) so WM keeps its susceptibility contrast and stays consistent with the
    provided r2prime map — the pool T2s carry the irreversible R2, R2' carries the
    reversible part. Defaults to ``WM_HC_PARAMS['R2p_meso']`` when None."""
    q = dict(WM_HC_PARAMS)
    if p:
        q.update(p)
    theta = np.asarray(theta, dtype=float)
    mwf = np.asarray(mwf, dtype=float)

    fM = mwf
    rest = 1.0 - fM
    fA = rest * q["f_axon"]
    fE = rest * (1.0 - q["f_axon"])

    dfM, dfA, dfE = hc_compartment_freqs(theta, B0, q)

    def pool(f, T2, df):
        return f * np.exp(-TE / T2) * np.exp(2j * np.pi * df * TE)

    S = (pool(fM, q["T2_M"], dfM)
         + pool(fA, q["T2_A"], dfA)
         + pool(fE, q["T2_E"], dfE))
    r2p = q["R2p_meso"] if R2p_meso is None else np.asarray(R2p_meso, dtype=float)
    S = S * np.exp(-r2p * TE) * np.exp(2j * np.pi * np.asarray(bulk_freq) * TE)
    return S0 * S


def hc_wm_r2prime(theta, mwf, TEs, B0=7.0, p=None):
    """Analytic mono-exponential-equivalent reversible dephasing rate (Hz) of the
    hollow-cylinder pool interference, over the acquisition's TE grid.

    The pools' static frequency offsets dephase against one another in a gradient
    echo but are refocused by a spin echo — a reversible (R2'-type) decay that IS the
    mechanistic origin of WM's orientation-dependent R2'. This returns the log-linear
    fit rate of |hc GRE pools| / (SE pool mixture) over ``TEs``, i.e. exactly the R2'
    a mono-exponential R2*-minus-R2 pipeline would extract from the noiseless
    multicompartment signal (beyond any R2p_meso applied on top). Use it to build a
    shipped r2prime map that is consistent with the multicompartment signal instead
    of double-counting the myelin contribution with a Dr-(theta)*|chi-| term.

    ``theta`` (rad) and ``mwf`` may be arrays (broadcast together); returns their
    common shape."""
    theta = np.asarray(theta, dtype=float)
    mwf = np.asarray(mwf, dtype=float)
    TEs = np.asarray(TEs, dtype=float)
    t = TEs - TEs.mean()
    denom = (t ** 2).sum()
    acc = 0.0
    for te, tc in zip(TEs, t):
        ratio = np.abs(hc_wm_signal(te, theta, B0, mwf, R2p_meso=0.0, p=p)) \
            / np.maximum(hc_wm_se_signal(te, mwf, p=p), 1e-12)
        acc = acc + np.log(np.maximum(ratio, 1e-12)) * tc
    return np.maximum(-acc / denom, 0.0)


def hc_wm_se_signal(TE, mwf, p=None):
    """Spin-echo WM magnitude factor under the hollow-cylinder 3-pool model.

    The 180° refocusing pulse cancels the compartment frequency offsets AND the
    mesoscopic (reversible) R2' dephasing, so the SE decay is the plain pool-T2
    mixture — the multi-exponential decay that myelin-water imaging measures:

        S_SE(TE) = f_M·exp(-TE/T2_M) + f_A·exp(-TE/T2_A) + f_E·exp(-TE/T2_E)

    Volume fractions come from ``mwf`` and the ``f_axon`` split of the remaining
    water, exactly as in :func:`hc_wm_signal`. Using this for the WM spin-echo when
    ``chisep_multicompartment`` is on keeps the SE consistent with the
    multicompartment GRE: the R2* and R2 fits then share the same irreversible pool
    core, so the signal-derivable R2' = R2* - R2 remains consistent with the
    provided r2prime map (without this, WM R2' from the signal is inflated by the
    pool-T2-vs-R2-map gap)."""
    q = dict(WM_HC_PARAMS)
    if p:
        q.update(p)
    mwf = np.asarray(mwf, dtype=float)
    fM = mwf
    rest = 1.0 - fM
    fA = rest * q["f_axon"]
    fE = rest * (1.0 - q["f_axon"])
    return (fM * np.exp(-TE / q["T2_M"])
            + fA * np.exp(-TE / q["T2_A"])
            + fE * np.exp(-TE / q["T2_E"]))


def generate_signal(field, B0=3, TR=1, TE=30e-3, flip_angle=90, phase_offset=0, R1=1, R2star=50, M0=1,
                    R2=None, dr_pos=None, dr_neg=None, chi_pos=None, chi_neg=None, multicompartment=False,
                    theta=None, wm_mask=None, hc_b0=None, decay_override=None):
    """
    Compute the MRI signal based on the given parameters.

    Supports two decay models:
    - Standard R2* model (default): decay = exp(-TE * R2star)
    - Chi-sep-aware model: decay = exp(-TE * (R2 + dr_pos*|chi+| + dr_neg*|chi-|))
      Activated when R2, dr_pos, dr_neg, chi_pos, and chi_neg are all provided.

    Parameters
    ----------
    field : numpy.ndarray
        The magnetic field distribution.
    B0 : float, optional
        The main magnetic field strength. Default is 3.
    TR : float, optional
        The repetition time. Default is 1.
    TE : float, optional
        The echo time. Default is 30e-3.
    flip_angle : float, optional
        The flip angle in degrees. Default is 90.
    phase_offset : float, optional
        The phase offset. Default is 0.
    R1 : float or numpy.ndarray, optional
        The longitudinal relaxation rate. Can be a single value or a 3D numpy array. Default is 1.
    R2star : float or numpy.ndarray, optional
        The effective transverse relaxation rate. Can be a single value or a 3D numpy array. Default is 50.
    M0 : float or numpy.ndarray, optional
        The equilibrium magnetization. Can be a single value or a 3D numpy array. Default is 1.
    R2 : numpy.ndarray or None, optional
        Transverse relaxation rate (exchange-only, no susceptibility). Used with chi-sep model.
    dr_pos : numpy.ndarray or None, optional
        Paramagnetic relaxivity map in Hz/ppm. Used with chi-sep model.
    dr_neg : numpy.ndarray or None, optional
        Diamagnetic relaxivity map in Hz/ppm. Used with chi-sep model.
    chi_pos : numpy.ndarray or None, optional
        Paramagnetic susceptibility map in ppm. Used with chi-sep model.
    chi_neg : numpy.ndarray or None, optional
        Diamagnetic susceptibility map in ppm. Used with chi-sep model.
    multicompartment : bool, optional
        If True (and the chi-sep maps are provided), white-matter voxels use the
        hollow-cylinder multi-compartment model (see :func:`hc_wm_signal`) so the
        multi-echo signal carries recoverable fibre-orientation (theta) information;
        all other voxels keep the single-compartment chi-sep behaviour. Requires
        ``theta`` and ``wm_mask``. When False the function is byte-identical to the
        pre-existing single-compartment path. Default is False.
    theta : numpy.ndarray or None, optional
        Per-voxel fibre-to-B0 angle in RADIANS (from the V1/DTI ``angle_map``). Only
        used by the multicompartment WM branch.
    wm_mask : numpy.ndarray or None, optional
        Boolean white-matter mask (e.g. ``seg == 8``). Only WM voxels get the
        hollow-cylinder model. Only used by the multicompartment branch.
    hc_b0 : float or None, optional
        Effective field strength (T) at which the hollow-cylinder pool physics is
        evaluated; the acquisition (bulk-field phase) stays at ``B0``. The pool
        frequency offsets scale with field, so at 7 T they imply a WM R2' far
        above the phantom's field-independent Dr=137 calibration scale — this
        knob lets the pool interference be evaluated at a chosen effective field.
        None (default) means use ``B0``. Only used by the multicompartment branch.
    decay_override : (mask, values) or None, optional
        Replaces the decay envelope in ``mask`` voxels with the complex ``values`` (one per
        mask voxel), e.g. a mesoscopic signal model's factor; the field phase and steady-state
        weighting are applied on top. Default None.

    Returns
    -------
    numpy.ndarray
        The computed MRI signal.

    """

    # Choose decay model
    chisep = R2 is not None and dr_pos is not None and dr_neg is not None and chi_pos is not None and chi_neg is not None
    if chisep and multicompartment:
        # Hollow-cylinder multi-compartment chi-sep model (see the module-level
        # block above and prototypes/hollow_cylinder/). WHITE-MATTER voxels get
        # three theta-dependent water pools (myelin/axonal/extra-axonal), each with
        # its own T2 and its own hollow-cylinder frequency offset Δf_p(theta); the
        # pools beat against one another so the multi-echo magnitude is non-mono-
        # exponential and the phase non-linear, and theta is recoverable from the
        # signal SHAPE. Volume fractions come from a myelin-water fraction driven by
        # the diamagnetic (myelin) content χ⁻ (more diamagnetic ⇒ larger MWF), NOT
        # the old source-content split. NON-WM voxels keep the single-compartment
        # chi-sep decay, so only white matter is enriched.
        #
        # The complex compartment factor replaces the real `decay` envelope; the
        # common bulk-field phase (and SPGR weighting) below carries the f_bulk term,
        # so hc_wm_signal is evaluated with bulk_freq=0 here.
        decay = np.exp(-TE * (R2 + dr_pos * np.abs(chi_pos) + dr_neg * np.abs(chi_neg)))
        decay = decay.astype(np.complex128)
        if wm_mask is not None and theta is not None and np.any(wm_mask):
            # Voxels without a finite fibre angle keep the single-compartment decay
            # (defensive: V1-derived angle maps are NaN where there is no fibre direction).
            wm = np.asarray(wm_mask, dtype=bool) & np.isfinite(np.asarray(theta, dtype=float))
            mwf_wm = hc_mwf_from_myelin_content(np.asarray(chi_neg)[wm])
            theta_wm = np.asarray(theta, dtype=float)[wm]
            # WM keeps only the PARAMAGNETIC mesoscopic R2' (Dr_pos*|chi+|, iron) on top of the
            # pools: the diamagnetic/orientation-dependent reversible dephasing is supplied
            # MECHANISTICALLY by the pool frequency offsets (they dephase in the GRE and are
            # refocused in the SE). Adding Dr_neg(theta)*|chi-| on top as well would double-count
            # the same physics — the shipped WM r2prime is instead Dr_pos*|chi+| plus the
            # analytic pool-interference equivalent (see hc_wm_r2prime / generate_bids).
            r2p_para = dr_pos * np.abs(chi_pos)
            # The pool physics may be evaluated at an effective field (hc_b0) while
            # the acquisition (bulk-field phase above) stays at B0.
            b0_hc = B0 if hc_b0 is None else hc_b0
            decay[wm] = hc_wm_signal(TE, theta_wm, b0_hc, mwf_wm, bulk_freq=0.0,
                                     R2p_meso=np.asarray(r2p_para, dtype=float)[wm])
    elif chisep:
        # Chi-sep-aware signal model: S ~ exp(-TE * (R2 + Dr_pos*|chi+| + Dr_neg*|chi-|))
        decay = np.exp(-TE * (R2 + dr_pos * np.abs(chi_pos) + dr_neg * np.abs(chi_neg)))
    else:
        # Standard R2* model
        decay = np.exp(-TE * R2star)

    if decay_override is not None:
        ov_mask, ov_values = decay_override
        decay = np.array(np.broadcast_to(decay, np.shape(ov_mask)), dtype=np.complex128)
        decay[ov_mask] = ov_values

    sigHR = M0 * np.exp(1j * (2 * np.pi * field * B0 * 42.58 * TE + phase_offset)) * decay \
        * (1 - np.exp(-TR * R1)) * np.sin(np.deg2rad(flip_angle)) / (1 - np.cos(np.deg2rad(flip_angle)) * np.exp(-TR * R1))
    sigHR[np.isnan(sigHR)] = 0

    return sigHR

def generate_se_signal(TR=1.0, TE=30e-3, R1=1, R2=50, M0=1):
    """
    Compute the spin-echo (SE) magnitude signal.

        S_SE = M0 * (1 - exp(-TR * R1)) * exp(-TE * R2)

    Unlike the gradient-echo signal, the 180-degree refocusing pulse reverses
    static (susceptibility-induced) dephasing, so the SE magnitude decays with
    the irreversible transverse relaxation rate R2 (not R2*) and carries no
    susceptibility-induced phase. This is the forward-model extension of Stoll
    (2025), Eq. 3.5 — pairing an SE R2 acquisition with the GRE R2* acquisition
    lets a chi-separation method derive R2' = R2* - R2 the same way it would from
    real data, instead of being handed a ground-truth R2' map.

    Parameters
    ----------
    TR : float, optional
        Repetition time in seconds. Default is 1.0.
    TE : float, optional
        Echo time in seconds. Default is 30e-3.
    R1 : float or numpy.ndarray, optional
        Longitudinal relaxation rate in Hz. Default is 1.
    R2 : float or numpy.ndarray, optional
        Transverse relaxation rate in Hz (1/T2), NOT R2*. Default is 50.
    M0 : float or numpy.ndarray, optional
        Equilibrium magnetization. Default is 1.

    Returns
    -------
    numpy.ndarray
        The computed SE magnitude signal (real, non-negative).
    """
    sig = M0 * (1 - np.exp(-TR * R1)) * np.exp(-TE * R2)
    sig = np.asarray(sig, dtype=np.float64)
    sig[np.isnan(sig)] = 0
    return sig

def add_noise(sig, peak_snr=np.inf, rng=None, sigma=None):
    """
    Add complex Gaussian noise to a signal.

    Parameters
    ----------
    sig : numpy.ndarray
        The input signal to which noise will be added.
    peak_snr : float, optional
        The peak signal-to-noise ratio, by default np.inf
    rng : numpy.random.Generator, optional
        A random number Generator. If None, a new Generator will be created.
    sigma : float, optional
        Noise SD per channel. Default max|sig| / peak_snr. Pass the same sigma for every echo of
        an acquisition (noise does not change with echo time; see generate_bids).

    Returns
    -------
    numpy.ndarray
        The input signal with added noise.
    """

    # Create a new RNG if one was not provided
    if rng is None:
        rng = np.random.default_rng()

    noise = rng.standard_normal(sig.shape) + 1j * rng.standard_normal(sig.shape)
    if sigma is None:
        sigma = np.max(np.abs(sig)) / peak_snr
    return sig + noise * sigma


def resize(nii, voxel_size, interpolation='continuous'):
    """
    Resize a Nifti image to a voxel size.

    Parameters
    ----------
    nii : nibabel.nifti1.Nifti1Image
        The input Nifti image.
    voxel_size : list of float
        The desired voxel size after resizing.
    interpolation : str
        Can be 'continuous', 'linear', or 'nearest'. Indicates the resample method. Default='continuous'.

    Returns
    -------
    nibabel.nifti1.Nifti1Image
        The resized Nifti image.

    """
    # Store the original dtype
    original_dtype = nii.get_data_dtype()

    original_shape = np.array(nii.header.get_data_shape())
    target_shape = np.array(np.round((np.array(nii.header.get_zooms()) / voxel_size) * original_shape), dtype=int)

    if np.array_equal(original_shape, target_shape):
        return nii

    # Scale each column of the affine (voxel axis i) by the new / old voxel size and keep the
    # translation, so voxel i of the new grid sits at old voxel i * scale, as with k-space cropping
    # (crop_kspace). Scaling only the diagonal is wrong for rotated or permuted affines.
    zooms = np.linalg.norm(nii.affine[:3, :3], axis=0)
    new_affine = nii.affine.copy()
    new_affine[:3, :3] = nii.affine[:3, :3] * (np.asarray(voxel_size, float)[:3] / zooms)[None, :]

    # If using nearest interpolation (binary mask), cast the data to float32 to avoid casting issues
    if interpolation == 'nearest':
        nii = nib.Nifti1Image(nii.get_fdata().astype(np.float32), nii.affine, nii.header)

    # Resample the image
    resampled_nii = resample_img(
        nii,
        target_affine=new_affine,
        target_shape=target_shape,
        interpolation=interpolation
    )

    # Cast back to the original dtype
    resampled_data = resampled_nii.get_fdata().astype(original_dtype)
    resampled_nii = nib.Nifti1Image(resampled_data, resampled_nii.affine, resampled_nii.header)

    return resampled_nii


def crop_imagespace(x, shape):
    """
    Crop a nD matrix around its center.

    Parameters
    ----------
    x : numpy.ndarray
        The input n-dimensional matrix.
    shape : tuple of int
        The desired shape after cropping.

    Returns
    -------
    numpy.ndarray
        The cropped matrix.

    """

    if np.array_equal(x.shape, np.array(shape)):
        return x
        
    m = np.array(x.shape)
    s = np.array(shape)
    if s.size < m.size:
        s = np.concatenate((s, np.ones(m.size - s.size, dtype=int)))
    if np.array_equal(m, s):
        res = x
        return res
    idx = []
    for n in range(s.size):
        start = np.floor_divide(m[n], 2) + np.ceil(-s[n] / 2)
        end = np.floor_divide(m[n], 2) + np.ceil(s[n] / 2)
        idx.append(slice(int(start), int(end)))
    res = x[tuple(idx)]
    return res

def crop_kspace(volume, dims, scaling=True, gibbs_correction=True):
    """
    Crop a 3D volume in k-space and apply optional scaling and Gibbs ringing correction.

    Parameters
    ----------
    volume : numpy.ndarray
        The input 3D volume.
    dims : tuple of int
        The desired dimensions after cropping.
    scaling : bool, optional
        Whether to scale the cropped volume to maintain the total energy. Default is True.
    gibbs_correction : bool, optional
        Whether to apply Gibbs ringing correction. Default is True.

    Returns
    -------
    numpy.ndarray
        The cropped volume.

    """

    if np.array_equal(volume.shape, dims):
        return volume

    working_volume = np.fft.ifftn(np.fft.ifftshift(crop_imagespace(np.fft.fftshift(np.fft.fftn(volume)), dims)))
    
    # gibbs correction is only needed for non-complex volumes
    if not np.iscomplexobj(volume):
        working_volume = np.real(working_volume)
        
        if gibbs_correction:
            working_volume = gibbs_removal(gibbs_removal(working_volume, slice_axis=2), slice_axis=1)

    if scaling:
        working_volume *= np.prod(dims) / np.prod(volume.shape)
    
    return working_volume


def generate_slice_phase_offsets(n_slices, mode, amplitude=np.pi, rng=None):
    """
    Generate the per-slice receive phase offsets of a 2D multi-slice acquisition.

    Each slice of a 2D multi-slice acquisition is excited separately and carries its own
    constant phase offset. The offset is a property of the slice, not of the echo, so the
    same array is applied to every echo of a multi-echo train.

    Parameters
    ----------
    n_slices : int
        Number of acquired slices.
    mode : None or str or array-like
        ``None`` (or ``False``) for no offsets; ``'random'`` for independent offsets drawn
        uniformly from ``[-amplitude, amplitude)``; ``'interleaved'`` for a two-value pattern
        alternating between ``-amplitude/2`` and ``+amplitude/2``, which mimics the
        slice-to-slice jumps of an interleaved acquisition acquired in two passes; or an
        explicit sequence of ``n_slices`` offsets in radians.
    amplitude : float, optional
        Offset amplitude in radians. Default is pi, which makes the neighbouring-slice jump
        of ``'interleaved'`` equal to pi.
    rng : numpy.random.Generator, optional
        Generator used by ``'random'``. A default generator is created if omitted.

    Returns
    -------
    numpy.ndarray
        Array of ``n_slices`` phase offsets in radians, or None if ``mode`` is falsy.

    """
    if mode is None or mode is False:
        return None
    if isinstance(mode, str):
        if rng is None:
            rng = np.random.default_rng()
        if mode == 'random':
            return rng.uniform(-amplitude, amplitude, n_slices)
        if mode == 'interleaved':
            # two acquisition passes (even slices, then odd slices), one offset each
            return np.where(np.arange(n_slices) % 2 == 0, -amplitude / 2, amplitude / 2)
        raise ValueError(f"Unknown slice_phase_offsets mode '{mode}'; expected 'random', 'interleaved', None, or an explicit sequence")
    offsets = np.asarray(mode, dtype=float).reshape(-1)
    if offsets.size != n_slices:
        raise ValueError(f"slice_phase_offsets has {offsets.size} entries but the acquisition has {n_slices} slices")
    return offsets


class ReconGrid:
    """
    The grid an acquisition actually samples, derived from the tissue model and ReconParams.

    Two things stop the acquired grid from being "the tissue grid divided by voxel_size".

    The field of view is fixed by the tissue model and the matrix size is a whole number, so
    the achievable voxel size is ``FOV / matrix`` and the requested size is quantised to the
    nearest matrix. This matters: the k-space-cropped signal lands on the ``FOV / matrix``
    grid whatever the affine claims, so labelling it with the requested size leaves the
    signal and the interpolated ground-truth maps on grids that disagree. Asking for 3 mm
    slices across a 64 mm FOV gives 21 slices of 3.048 mm, and calling them 3 mm puts the
    signal and the ground truth 0.7 mm - about a quarter of a slice - apart at the edge.

    A 2D multi-slice acquisition with a slice gap excites slabs of ``slice_thickness`` at a
    pitch of ``slice_thickness + slice_gap``, so the sampled volume is not contiguous. That
    cannot be produced by k-space cropping at all, and is instead sampled by averaging the
    tissue-resolution slices each slab covers.

    Parameters
    ----------
    tissue_shape : sequence of int
        Shape of the tissue-resolution model.
    tissue_voxel_size : sequence of float
        Voxel size (mm) of the tissue-resolution model.
    voxel_size : sequence of float
        Requested acquisition voxel size (mm). Along the slice axis this is the slice
        thickness, not the slice pitch.
    slice_gap : float, optional
        Gap (mm) between the excited slabs of consecutive slices. Default 0 (contiguous).
    slice_axis : int, optional
        Axis slices are stacked along. Default 2.

    """

    def __init__(self, tissue_shape, tissue_voxel_size, voxel_size, slice_gap=0.0, slice_axis=2):
        self.tissue_shape = np.asarray(tissue_shape, dtype=int)[:3]
        self.tissue_voxel_size = np.asarray(tissue_voxel_size, dtype=float)[:3]
        self.requested_voxel_size = np.asarray(voxel_size, dtype=float)[:3]
        self.slice_axis = int(slice_axis)
        slice_gap = float(slice_gap)
        if slice_gap < 0:
            raise ValueError(f"slice_gap must be >= 0 (got {slice_gap})")

        # Matrix size, by the same expression generate_bids has always used, so a run
        # without a slice gap keeps exactly the shape it had before.
        matrix = np.array(np.round(
            (self.tissue_voxel_size / self.requested_voxel_size) * self.tissue_shape
        ), dtype=int)
        self.matrix = np.maximum(matrix, 1)
        achieved = (self.tissue_shape * self.tissue_voxel_size) / self.matrix

        if slice_gap == 0:
            self._slab = None
            self.shape = tuple(int(n) for n in self.matrix)
            self.voxel_size = achieved
            self.slice_thickness = float(achieved[self.slice_axis])
            self.slice_gap = 0.0
            return

        # Gapped: slabs are selected on the tissue grid, so the thickness and pitch are
        # quantised to whole tissue voxels and the achieved values are reported back.
        ax = self.slice_axis
        dz = float(self.tissue_voxel_size[ax])
        n_hi = int(self.tissue_shape[ax])
        thickness_vox = max(int(round(self.requested_voxel_size[ax] / dz)), 1)
        pitch_vox = max(int(round((self.requested_voxel_size[ax] + slice_gap) / dz)), thickness_vox + 1)
        if thickness_vox > n_hi:
            raise ValueError(f"slice thickness {self.requested_voxel_size[ax]} mm exceeds the {n_hi * dz} mm field of view")
        n_slices = (n_hi - thickness_vox) // pitch_vox + 1
        coverage = (n_slices - 1) * pitch_vox + thickness_vox
        start = (n_hi - coverage) // 2
        self._slab = (start, thickness_vox, pitch_vox, n_slices)

        shape = list(int(n) for n in self.matrix)
        shape[ax] = int(n_slices)
        self.shape = tuple(shape)
        self.voxel_size = achieved.copy()
        self.voxel_size[ax] = pitch_vox * dz      # NIfTI encodes the pitch, not the thickness
        self.slice_thickness = thickness_vox * dz
        self.slice_gap = (pitch_vox - thickness_vox) * dz

    @property
    def n_slices(self):
        return self.shape[self.slice_axis]

    @property
    def slice_pitch(self):
        return float(self.voxel_size[self.slice_axis])

    def _reduce_slabs(self, data, nearest=False):
        """Collapse the tissue-resolution slice axis onto the acquired slabs."""
        start, thickness, pitch, n_slices = self._slab
        ax = self.slice_axis
        out = []
        for s in range(n_slices):
            lo = start + s * pitch
            idx = [slice(None)] * data.ndim
            if nearest:
                idx[ax] = lo + (thickness - 1) // 2
                out.append(data[tuple(idx)])
            else:
                idx[ax] = slice(lo, lo + thickness)
                out.append(data[tuple(idx)].mean(axis=ax))
        return np.stack(out, axis=ax)

    def resample_map(self, nii, interpolation='continuous'):
        """Resample a tissue-resolution map onto the acquired grid."""
        if self._slab is None:
            return resize(nii, self.voxel_size, interpolation)
        ax = self.slice_axis
        # in-plane first (the slice axis is left at tissue resolution), then slab selection
        inplane = np.array(self.voxel_size, dtype=float)
        inplane[ax] = self.tissue_voxel_size[ax]
        inplane_nii = resize(nii, inplane, interpolation)
        data = self._reduce_slabs(inplane_nii.get_fdata(), nearest=(interpolation == 'nearest'))
        affine = inplane_nii.affine.copy()
        affine[:, ax] *= self.slice_pitch / self.tissue_voxel_size[ax]
        return nib.Nifti1Image(data.astype(nii.get_data_dtype()), affine)

    def sample_signal(self, signal):
        """Sample a tissue-resolution complex signal onto the acquired grid."""
        if self._slab is None:
            return crop_kspace(signal, self.shape)
        ax = self.slice_axis
        inplane_shape = list(self.shape)
        inplane_shape[ax] = int(self.tissue_shape[ax])
        return self._reduce_slabs(crop_kspace(signal, tuple(inplane_shape)))

    def broadcast_along_slices(self, values):
        """Reshape a per-slice array so it broadcasts against a volume on this grid."""
        shape = [1, 1, 1]
        shape[self.slice_axis] = -1
        return np.asarray(values).reshape(shape)


def _unit(v):
    """``v`` as a float unit vector."""
    v = np.asarray(v, dtype=float).reshape(3)
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError("B0_dir must not be the zero vector")
    return v / n


def _generate_3d_dipole_kernel(data_shape, voxel_size, B0_dir):
    """
    Generate a 3D dipole kernel.

    This function generates a 3D dipole kernel used in the forward convolution step of the QSM simulation.

    Parameters
    ----------
    data_shape : tuple of int
        The shape of the data array (nx, ny, nz).
    voxel_size : list of float
        The size of a voxel in each direction (dx, dy, dz).
    B0_dir : list of float
        The direction of the B0 field (B0x, B0y, B0z).

    Returns
    -------
    numpy.ndarray
        A 3D array representing the dipole kernel.

    """
    # k along array axis i comes from that axis's size and voxel size ('ij' indexing); the grid
    # is 2N per axis (the field is computed on a 2x padded volume) with spacing 1 / (2 N v)
    b = _unit(B0_dir)
    k0, k1, k2_ = np.meshgrid(
        *[np.arange(-int(n), int(n)) / (2.0 * float(v) * int(n)) for n, v in zip(data_shape[:3], voxel_size[:3])],
        indexing='ij'
    )

    k2 = k0**2 + k1**2 + k2_**2
    k2[k2 == 0] = np.finfo(float).eps
    D = np.fft.fftshift(1 / 3 - ((k0 * b[0] + k1 * b[1] + k2_ * b[2])**2 / k2))
    
    return D


def _center_of_mass(data):
    """
    Compute the center of mass of a 3D array.

    Parameters
    ----------
    data : numpy.ndarray
        The input 3D array.

    Returns
    -------
    tuple
        A tuple containing two arrays:
        1) The coordinates of the center of mass.
        2) The standard deviation along each axis.

    """

    data = np.abs(data)
    dims = np.shape(data)
    coord = np.zeros(len(dims))
    width = np.zeros(len(dims))

    for k in range(len(dims)):
        dimsvect = np.ones(len(dims), dtype=int)
        dimsvect[k] = dims[k]
        temp = np.multiply(data, np.reshape(np.arange(1, dims[k]+1), dimsvect))
        coord[k] = np.sum(temp)/np.sum(data)
        temp = np.multiply(data, np.power(np.reshape(np.arange(1, dims[k]+1), dimsvect)-coord[k], 2))
        width[k] = np.sqrt(np.sum(temp)/np.sum(data))

    return coord, width

def _create_model(x1, y1, z1, dim, order):
    """
    Creates a model based on x, y, z coordinates and the specified order.

    Parameters
    ----------
    x1, y1, z1 : numpy.ndarray
        1D arrays of the x, y, z coordinates respectively.
    dim : tuple of int
        The shape of the 3D space.
    order : int
        The order of the model to create. Must be 0, 1, or 2.

    Returns
    -------
    model : numpy.ndarray
        2D array where each row is the model for the corresponding point.

    Raises
    ------
    ValueError
        If order is not 0, 1, or 2.
    """
    Nsize = [1, 4, 10, 20, 35]
    N = Nsize[order+1]
    model = np.zeros((len(x1), N), dtype=float)
    
    # zeroth order
    if order >= 0:
        model[:, 0] = 1
    
    # first order
    if order >= 1:
        model[:, 1] = np.reshape(x1 - dim[0]/2, (len(x1),))
        model[:, 2] = np.reshape(y1 - dim[1]/2, (len(x1),))
        model[:, 3] = np.reshape(z1 - dim[2]/2, (len(x1),))
    
    # second order
    if order >= 2:
        model[:, 4] = model[:, 1] * model[:, 1] - model[:, 2] * model[:, 2] # siemens x^2 - y^2
        model[:, 5] = model[:, 1] * model[:, 2] # x^1 y^1 z^0 - siemens xy
        model[:, 6] = 2 * model[:, 3] * model[:, 3] - model[:, 2] * model[:, 2] - model[:, 1] * model[:, 1] # 2 z^2 - x^2 - y^2
        model[:, 7] = model[:, 2] * model[:, 3] # x^0 y^1 z^1 - siemens yz
        model[:, 8] = model[:, 3] * model[:, 1] # x^1 y^0 z^1 - siemens xz

    return model

def generate_susceptibility_phantom(resolution, background, large_cylinder_val, small_cylinder_radii, small_cylinder_vals):
    assert len(small_cylinder_radii) == len(small_cylinder_vals), "Number of small cylinders and their values should be the same"
    
    # Initialize the 3D array with the background value
    array = np.full(resolution, fill_value=background, dtype=float)

    # Calculate the center and the large radius
    center = [res//2 for res in resolution]
    large_radius = min(center[1:]) * 0.75

    # Create coordinates for the 3D array
    z,y,x = np.indices(resolution)
    
    # Calculate the lower and upper limit for the height
    lower_limit1 = (1 - 0.75) / 2 * resolution[0]
    upper_limit2 = (1 + 0.75) / 2 * resolution[0]

    lower_limit3 = (1 - 0.6) / 2 * resolution[0]
    upper_limit4 = (1 + 0.6) / 2 * resolution[0]
    
    # Create the large cylinder along x-axis
    large_cylinder = ((z-center[2])**2 + (y-center[1])**2 < large_radius**2) & (x >= lower_limit1) & (x < upper_limit2)
    array[large_cylinder] = large_cylinder_val

    # Calculate angle between each small cylinder
    angle = 2*np.pi/len(small_cylinder_radii)
    
    # Create the small cylinders
    for i, (small_radius, small_val) in enumerate(zip(small_cylinder_radii, small_cylinder_vals)):
        # Calculate center of the small cylinder
        small_center_z = center[2] + large_radius/2 * np.cos(i*angle)
        small_center_y = center[1] + large_radius/2 * np.sin(i*angle)
        
        small_cylinder = ((z-small_center_z)**2 + (y-small_center_y)**2 < small_radius**2) & (x >= lower_limit3) & (x < upper_limit4)
        array[small_cylinder] = small_val
    
    return array

def generate_chisep_phantom(resolution, para_vals=None, dia_vals=None, para_radii=None, dia_radii=None):
    """
    Generate a phantom with separate paramagnetic and diamagnetic susceptibility sources.

    Creates concentric cylinders: inner cylinders are paramagnetic (iron-like),
    surrounded by shells that are diamagnetic (myelin-like). This mimics the
    spatial relationship in brain tissue where iron-rich deep gray matter
    nuclei are surrounded by myelinated white matter.

    Parameters
    ----------
    resolution : list of int
        The dimensions of the phantom [nx, ny, nz].
    para_vals : list of float, optional
        Paramagnetic susceptibility values (ppm, positive) for each source.
        Default is [0.05, 0.10, 0.15, 0.20].
    dia_vals : list of float, optional
        Diamagnetic susceptibility values (ppm, negative) for each source.
        Default is [-0.02, -0.03, -0.04, -0.05].
    para_radii : list of float, optional
        Radii of paramagnetic inner cylinders (voxels). Default is [4, 4, 4, 5].
    dia_radii : list of float, optional
        Outer radii of diamagnetic shells (voxels). Default is [7, 7, 7, 9].

    Returns
    -------
    chi_pos : numpy.ndarray
        Paramagnetic susceptibility map (>= 0).
    chi_neg : numpy.ndarray
        Diamagnetic susceptibility map (<= 0).
    mask : numpy.ndarray
        Binary mask of the phantom region.
    """
    if para_vals is None:
        para_vals = [0.05, 0.10, 0.15, 0.20]
    if dia_vals is None:
        dia_vals = [-0.02, -0.03, -0.04, -0.05]
    if para_radii is None:
        para_radii = [4, 4, 4, 5]
    if dia_radii is None:
        dia_radii = [7, 7, 7, 9]

    assert len(para_vals) == len(dia_vals) == len(para_radii) == len(dia_radii), \
        "All source parameter lists must have the same length"

    chi_pos = np.zeros(resolution, dtype=float)
    chi_neg = np.zeros(resolution, dtype=float)

    center = [res // 2 for res in resolution]
    large_radius = min(center[1:]) * 0.75

    z, y, x = np.indices(resolution)

    # Cylinder height limits
    lower_limit = (1 - 0.6) / 2 * resolution[0]
    upper_limit = (1 + 0.6) / 2 * resolution[0]

    # Large background cylinder (mask region)
    mask = ((z - center[2])**2 + (y - center[1])**2 < large_radius**2) & \
           (x >= (1 - 0.75) / 2 * resolution[0]) & (x < (1 + 0.75) / 2 * resolution[0])

    # Place sources in a circle
    n_sources = len(para_vals)
    angle = 2 * np.pi / n_sources

    for i in range(n_sources):
        cy = center[1] + large_radius / 2 * np.sin(i * angle)
        cz = center[2] + large_radius / 2 * np.cos(i * angle)

        dist2 = (z - cz)**2 + (y - cy)**2
        in_height = (x >= lower_limit) & (x < upper_limit)

        # Diamagnetic shell (outer - inner)
        shell = (dist2 < dia_radii[i]**2) & (dist2 >= para_radii[i]**2) & in_height
        chi_neg[shell] = dia_vals[i]

        # Paramagnetic core
        core = (dist2 < para_radii[i]**2) & in_height
        chi_pos[core] = para_vals[i]

    return chi_pos, chi_neg, mask.astype(float)


def simulate_susceptibility_sources(
    simulation_dim=160,
    rectangles_total=50,
    spheres_total=50,
    sus_std=1,
    shape_size_min_factor=0.01,
    shape_size_max_factor=0.5,
    seed=None
):
    """
    This function simulates susceptibility sources by generating a three-dimensional numpy array, 
    and populating it with a certain number of randomly generated and positioned rectangular prisms and spheres.
    
    Parameters
    ----------
    simulation_dim : int
        The size of the simulation space in each dimension (i.e., the simulation space is simulation_dim^3).
        
    rectangles_total : int
        The total number of rectangular prisms to generate in the simulation space.
        
    spheres_total : int
        The total number of spheres to generate in the simulation space.
        
    sus_std : float
        The standard deviation of the Gaussian distribution from which susceptibility values are drawn.
        
    shape_size_min_factor : float
        A factor to determine the minimum size of the shapes (both rectangular prisms and spheres). 
        The actual minimum size in each dimension is calculated as simulation_dim * shape_size_min_factor.
        
    shape_size_max_factor : float
        A factor to determine the maximum size of the shapes (both rectangular prisms and spheres). 
        The actual maximum size in each dimension is calculated as simulation_dim * shape_size_max_factor.

    seed : int, optional
        A seed for the random number generator. If None, a random seed will be used.
        
    Returns
    -------
    temp_sources : ndarray
        A three-dimensional numpy array of size (simulation_dim, simulation_dim, simulation_dim) 
        that contains the simulated susceptibility sources. Rectangular prisms and spheres have susceptibility 
        values drawn from a Gaussian distribution, while all other points are set to zero.
    """

    temp_sources = np.zeros((simulation_dim, simulation_dim, simulation_dim))

    # Create a new generator instance with the provided seed if one was given
    rng = np.random.default_rng(seed)

    # Generate rectangles
    for shapes in range(rectangles_total):
        shrink_factor = 1 / ((shapes / rectangles_total + 1))
        shape_size_min = np.floor(
            simulation_dim * shrink_factor * shape_size_min_factor
        )
        shape_size_max = np.floor(
            simulation_dim * shrink_factor * shape_size_max_factor
        )

        susceptibility_value = rng.normal(loc=0.0, scale=sus_std)
        random_sizex = rng.integers(low=shape_size_min, high=shape_size_max)
        random_sizey = rng.integers(low=shape_size_min, high=shape_size_max)
        random_sizez = rng.integers(low=shape_size_min, high=shape_size_max)
        x_pos = rng.integers(simulation_dim)
        y_pos = rng.integers(simulation_dim)
        z_pos = rng.integers(simulation_dim)

        x_pos_max = x_pos + random_sizex
        if x_pos_max >= simulation_dim:
            x_pos_max = simulation_dim

        y_pos_max = y_pos + random_sizey
        if y_pos_max >= simulation_dim:
            y_pos_max = simulation_dim

        z_pos_max = z_pos + random_sizez
        if z_pos_max >= simulation_dim:
            z_pos_max = simulation_dim

        temp_sources[
            x_pos:x_pos_max, y_pos:y_pos_max, z_pos:z_pos_max
        ] = susceptibility_value

    # Generate spheres
    for sphere in range(spheres_total):
        susceptibility_value = rng.normal(loc=0.0, scale=sus_std)
        sphere_radius = rng.integers(low=shape_size_min//2, high=shape_size_max//2)
        x_center = rng.integers(simulation_dim)
        y_center = rng.integers(simulation_dim)
        z_center = rng.integers(simulation_dim)

        # Iterate over the 3D array
        for x in range(max(0, x_center-sphere_radius), min(simulation_dim, x_center+sphere_radius)):
            for y in range(max(0, y_center-sphere_radius), min(simulation_dim, y_center+sphere_radius)):
                for z in range(max(0, z_center-sphere_radius), min(simulation_dim, z_center+sphere_radius)):
                    # Determine if this point is inside the sphere
                    if (x - x_center) ** 2 + (y - y_center) ** 2 + (z - z_center) ** 2 <= sphere_radius ** 2:
                        temp_sources[x, y, z] = susceptibility_value

    return temp_sources


