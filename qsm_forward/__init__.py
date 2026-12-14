"""qsm-forward: simulate multi-echo GRE magnitude and phase with a known susceptibility (χ) truth.

Where to start:

- :func:`qsm_forward.generate_bids` with :class:`TissueParams` and :class:`ReconParams`: the
  simple phantom (``generate_susceptibility_phantom``) and the 2019 QSM challenge head phantom;
  ``qsm-forward simple`` and ``qsm-forward head`` on the command line.
- :mod:`qsm_forward.phantoms`: head phantoms built from in vivo χ and magnitude data, strong sources
  and pathology.
- :mod:`qsm_forward.challenge`: challenge datasets from the Shi et al. 2022 data, with or without
  edited regional χ (``qsm-forward-challenge make``).
- :mod:`qsm_forward.cases`: hidden-truth cases with random, seeded edits, and their grading
  (``qsm-forward-challenge case`` and ``grade``).
- :mod:`qsm_forward.heads`: new heads (warped, tissue values and texture redrawn) from any
  multi-echo GRE head; hidden-truth cases use them by default.
- :mod:`qsm_forward.chisep` and :mod:`qsm_forward.degrade`: chi-separation phantoms and degraded
  inputs (``qsm-forward chi-sep``, ``qsm-forward degrade``).
- :mod:`qsm_forward.checks`: the unit and range checks every entry point runs.
"""
from .qsm_forward import (
    generate_bids, generate_field, generate_signal, generate_se_signal, add_noise,
    generate_shimmed_field, generate_phase_offset, resize,
    crop_imagespace, crop_kspace, TissueParams, ReconParams, ReconGrid,
    generate_slice_phase_offsets,
    generate_susceptibility_phantom, generate_chisep_phantom,
    generate_chisep_maps, generate_r2prime, CHISEP_TISSUE_PARAMS, DR_KERNEL,
    chisep_tissue_params, CALCIFICATION_CHI_PPM,
    MonoExponentialRateFit, fit_r2prime,
    get_version,
    generate_t2_map, generate_dr_maps, generate_dr_maps_ridani, scale_maps_to_3t,
    apply_wm_anisotropy,
    smooth3d_fft, gradient_3d_midpoint, sos, wavelet_denoise, generate_theta_from_v1,
    T2_TISSUE_PARAMS_7T, R1_3T_DIVISION_FACTORS,
    WM_TRACT_ANISOTROPY_PARAMS, WM_TRACT_ANISOTROPY_ARRAYS,
    hc_compartment_freqs, hc_wm_signal, hc_wm_se_signal, hc_wm_r2prime,
    hc_mwf_from_myelin_content,
    WM_HC_PARAMS, GAMMA_BAR_HC,
)
__all__ = [
    'generate_bids', 'generate_field', 'generate_signal', 'generate_se_signal', 'add_noise',
    'generate_shimmed_field', 'generate_phase_offset', 'resize',
    'crop_imagespace', 'crop_kspace', 'TissueParams', 'ReconParams', 'ReconGrid',
    'generate_slice_phase_offsets',
    'generate_susceptibility_phantom', 'generate_chisep_phantom',
    'generate_chisep_maps', 'generate_r2prime', 'CHISEP_TISSUE_PARAMS', 'DR_KERNEL',
    'chisep_tissue_params', 'CALCIFICATION_CHI_PPM',
    'MonoExponentialRateFit', 'fit_r2prime',
    'get_version',
    'generate_t2_map', 'generate_dr_maps', 'generate_dr_maps_ridani', 'scale_maps_to_3t',
    'apply_wm_anisotropy',
    'smooth3d_fft', 'gradient_3d_midpoint', 'sos', 'wavelet_denoise', 'generate_theta_from_v1',
    'T2_TISSUE_PARAMS_7T', 'R1_3T_DIVISION_FACTORS',
    'WM_TRACT_ANISOTROPY_PARAMS', 'WM_TRACT_ANISOTROPY_ARRAYS',
    'hc_compartment_freqs', 'hc_wm_signal', 'hc_wm_se_signal', 'hc_wm_r2prime',
    'hc_mwf_from_myelin_content',
    'WM_HC_PARAMS', 'GAMMA_BAR_HC',
]

from . import chisep  # noqa: E402  (named chi-separation phantoms; imports the names above)
from . import phantoms  # noqa: E402  (in vivo-derived head phantoms, strong sources and pathology)
from . import challenge  # noqa: E402  (challenge datasets with edited regional susceptibility)
from . import heads  # noqa: E402  (warped heads from a source head)
from . import cases  # noqa: E402  (hidden-truth cases with random edits, and their grading)
from . import checks  # noqa: E402  (unit and range checks)
