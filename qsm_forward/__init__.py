# in qsm_forward/__init__.py
from .qsm_forward import (
    generate_bids, generate_field, generate_signal, generate_se_signal, add_noise,
    generate_shimmed_field, generate_phase_offset, resize,
    crop_imagespace, crop_kspace, TissueParams, ReconParams, ReconGrid,
    generate_slice_phase_offsets,
    generate_susceptibility_phantom, generate_chisep_phantom,
    generate_chisep_maps, generate_r2prime, CHISEP_TISSUE_PARAMS, DR_KERNEL,
    chisep_tissue_params, split_texture_coefficients, CALCIFICATION_CHI_PPM,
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
    'chisep_tissue_params', 'split_texture_coefficients', 'CALCIFICATION_CHI_PPM',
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
