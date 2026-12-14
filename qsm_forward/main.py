#!/usr/bin/env python3

import argparse
import qsm_forward
from qsm_forward import chisep, degrade
import numpy as np


def argparse_bool(user_in):
    if user_in is None: return None
    if isinstance(user_in, bool): return user_in
    user_in = user_in.strip().lower()
    if user_in in ['on', 'true', 'yes']: return True
    if user_in in ['off', 'false', 'no']: return False
    raise ValueError(f"Invalid boolean value {user_in}; use on/yes/true or off/false/no")


ONOFF = dict(nargs='?', type=argparse_bool, const=True, metavar='on/off')


def add_common_args(p):
    """Reconstruction / output arguments shared by all subcommands."""
    p.add_argument('bids', help='output BIDS folder')
    p.add_argument('--overwrite', action='store_true',
                   help='remove files of the same recording (subject, session, acquisition, run, suffix) from an earlier '
                        'run first; without it they are kept, with a warning (a rerun with fewer echoes would '
                        'otherwise leave the old later echoes). Other recordings are never touched')
    ids = p.add_argument_group('BIDS names')
    ids.add_argument('--subject', default='1', help='subject label (sub-<label>)')
    ids.add_argument('--session', default=None, help='session label (ses-<label>); default: none')
    ids.add_argument('--acq', default=None, help='acquisition label (acq-<label>); default: none')
    ids.add_argument('--run', default=None, help='run label (run-<label>); default: none')
    ids.add_argument('--suffix', default='MEGRE', help='BIDS suffix of the magnitude and phase files')
    acq = p.add_argument_group('acquisition')
    acq.add_argument('--TR', default=50e-3, type=float, help='repetition time (s)')
    acq.add_argument('--TEs', default=[4e-3, 12e-3, 20e-3, 28e-3], type=float, nargs='+',
                     help='echo times (s), increasing')
    acq.add_argument('--flip_angle', default=15, type=float, help='flip angle (degrees)')
    acq.add_argument('--B0', default=7, type=float, help='field strength (T)')
    acq.add_argument('--B0-dir', default=[0., 0., 1.], type=float, nargs=3, metavar=('X', 'Y', 'Z'),
                     help='B0 direction in the array axes (normalised)')
    acq.add_argument('--voxel-size', default=[1., 1., 1.], type=float, nargs=3, metavar=('X', 'Y', 'Z'),
                     help='acquisition voxel size (mm); along the slice axis this is the slice thickness')
    acq.add_argument('--generate-phase-offset', default=True, help='add a smooth receive phase offset', **ONOFF)
    acq.add_argument('--generate-shim-field', default=True, help='remove a fitted shim field from the total field',
                     **ONOFF)
    acq.add_argument('--peak-snr', default=np.inf, type=float,
                     help='peak SNR of the first echo; noise SD is max|S| of echo 1 / this, the same for all echoes '
                          '(inf: no noise)')
    acq.add_argument('--random-seed', default=42, type=int, help='seed for the noise and the slice phase offsets')
    ms = p.add_argument_group('2D multi-slice')
    ms.add_argument('--slice-gap', default=0.0, type=float,
                    help='gap (mm) between the excited slabs of consecutive slices, for 2D multi-slice. '
                         'A gap makes the sampled volume non-contiguous, which invalidates the FFT-based '
                         'dipole kernel')
    ms.add_argument('--slice-phase-offsets', default=None, choices=['random', 'interleaved'],
                    help='add a per-slice receive phase offset, the defining artifact of 2D multi-slice: '
                         'independent offsets per slice, or a two-value pattern alternating between '
                         'adjacent slices as in an interleaved acquisition; default: none')
    ms.add_argument('--slice-phase-offset-amplitude', default=np.pi, type=float,
                    help='amplitude (radians) of the generated slice phase offsets')
    ms.add_argument('--slice-axis', default=2, type=int, help='axis slices are stacked along')
    out = p.add_argument_group('outputs (on/off)')
    out.add_argument('--save-phase', default=True, help='save the phase images', **ONOFF)
    out.add_argument('--save-chi', default=True, help='save the ground-truth χ map (derivatives)', **ONOFF)
    out.add_argument('--save-mask', default=True, help='save the brain mask (derivatives)', **ONOFF)
    out.add_argument('--save-segmentation', default=True, help='save the segmentation (derivatives)', **ONOFF)
    out.add_argument('--save-r2', default=False, help='save the computed R2 map (default: off)', **ONOFF)
    out.add_argument('--save-dr-pos', default=False, help='save the paramagnetic relaxivity (Dr+) map (default: off)',
                     **ONOFF)
    out.add_argument('--save-dr-neg', default=False, help='save the diamagnetic relaxivity (Dr-) map (default: off)',
                     **ONOFF)
    out.add_argument('--save-t2', default=False, help='save the computed T2 map (default: off)', **ONOFF)
    out.add_argument('--save-se', default=False, help='save a simulated multi-echo spin-echo acquisition (magnitude '
                     'decays with R2, not R2*) (default: off)', **ONOFF)
    out.add_argument('--se-TR', default=1.0, type=float, help='repetition time (s) of the spin echo')
    out.add_argument('--se-TEs', default=[10e-3, 30e-3, 50e-3, 70e-3], type=float, nargs='+',
                     help='echo times (s) of the spin echo')


def check_args(args):
    """Unit and range checks of the acquisition flags, before anything is loaded."""
    from qsm_forward.checks import check_acquisition
    check_acquisition(TEs=args.TEs, TR=args.TR, B0=args.B0, voxel_size=args.voxel_size,
                      flip_angle=args.flip_angle, B0_dir=args.B0_dir, peak_snr=args.peak_snr)


def check_head_data(data):
    """The head phantom folder exists and has the files the simulation reads."""
    import os
    from qsm_forward.checks import InputError
    need = ['chimodel/ChiModelMIX.nii', 'maps/M0.nii.gz', 'maps/R1.nii.gz', 'maps/R2star.nii.gz',
            'masks/BrainMask.nii.gz', 'masks/SegmentedModel.nii.gz']
    get = 'Request the 2019 QSM challenge head phantom from https://doi.org/10.34973/m20r-jt17.'
    if not os.path.isdir(data):
        raise InputError(f"head phantom folder {data} does not exist. {get}")
    missing = [f for f in need if not os.path.exists(os.path.join(data, f))]
    if missing:
        raise InputError(f"{data} is missing {', '.join(missing)}; give the head phantom folder (it holds "
                         f"chimodel/, maps/ and masks/). {get}")


def parse_overrides(items):
    """PARAM=VALUE strings -> a dict of :class:`qsm_forward.degrade.DegradationParams` overrides,
    each value converted to the field's type ('none' -> None)."""
    import dataclasses
    types = {f.name: f.type for f in dataclasses.fields(degrade.DegradationParams)}
    out = {}
    for item in items:
        key, _, val = item.partition('=')
        if key not in types or not _:
            raise SystemExit(f"--set: expected PARAM=VALUE with PARAM in {sorted(types)}, got {item!r}")
        t = str(types[key])
        if val.lower() == 'none':
            out[key] = None
        elif 'bool' in t:
            out[key] = argparse_bool(val)
        elif 'int' in t:
            out[key] = int(val)
        elif 'float' in t:
            out[key] = float(val)
        else:
            out[key] = val
    return out


def make_recon_params(args):
    return qsm_forward.ReconParams(
        subject=args.subject, session=args.session, acq=args.acq, run=args.run,
        TR=args.TR, TEs=np.array(args.TEs), flip_angle=args.flip_angle,
        B0=args.B0, B0_dir=np.array(args.B0_dir), phase_offset=0,
        generate_phase_offset=args.generate_phase_offset, generate_shim_field=args.generate_shim_field,
        voxel_size=np.array(args.voxel_size), slice_gap=args.slice_gap,
        slice_phase_offsets=args.slice_phase_offsets,
        slice_phase_offset_amplitude=args.slice_phase_offset_amplitude, slice_axis=args.slice_axis,
        peak_snr=args.peak_snr, random_seed=args.random_seed,
        save_phase=args.save_phase, suffix=args.suffix, se_TR=args.se_TR, se_TEs=np.array(args.se_TEs),
    )


def build_parser():
    from qsm_forward.checks import help_formatter
    fmt = help_formatter()
    parser = argparse.ArgumentParser(
        prog='qsm-forward', formatter_class=fmt,
        description='Simulate multi-echo GRE magnitude and phase with a known susceptibility (χ) truth. Writes a BIDS '
                    'folder: magnitude and phase in sub-<label>/anat, the truth in derivatives/qsm-forward. '
                    'For in vivo heads (Shi et al. 2022) and hidden-truth cases, see qsm-forward-challenge.')
    parser.add_argument('--version', action='version', version=f'%(prog)s {qsm_forward.get_version()}')
    subparsers = parser.add_subparsers(dest='mode', metavar='{simple,head,chi-sep,degrade}')

    simple_parser = subparsers.add_parser('simple', formatter_class=fmt,
                                          help='simple susceptibility sources (cylinders); needs no data')
    head_parser = subparsers.add_parser('head', formatter_class=fmt,
                                        help='realistic head phantom (2019 QSM challenge data, requested from Donders)')
    chisep_parser = subparsers.add_parser('chi-sep', formatter_class=fmt,
                                          help='susceptibility source-separation phantom (Ridani et al. 2026)')
    degrade_parser = subparsers.add_parser(
        'degrade', formatter_class=fmt,
        help="write degraded derived inputs (local field, chi, R2', per-echo chi) of an existing chi-sep phantom")
    degrade_parser.add_argument('bids', help="BIDS folder of a chi-sep phantom ('qsm-forward chi-sep ... --preset NAME')")
    degrade_parser.add_argument('--subject', default='1', help='subject label')
    degrade_parser.add_argument('--levels', nargs='+', default=['L1', 'L2', 'L3'], choices=list(degrade.LEVELS),
                                help='degradation levels to write (see qsm_forward.degrade; L0 is the ground truth itself)')
    degrade_parser.add_argument('--seed', type=int, default=None,
                                help="noise seed shared by every level (default: the phantom's own seed, else 42)")
    degrade_parser.add_argument('--set', nargs='+', default=[], metavar='PARAM=VALUE',
                                help='override a degradation parameter at every level (e.g. chi_lowk_loss=0.3); default: none')

    head_parser.add_argument('data', help='head phantom folder (chimodel/, maps/, masks/; request it from '
                                          'https://doi.org/10.34973/m20r-jt17)')
    chisep_parser.add_argument('data', help='head phantom folder; must also contain maps/V1.nii.gz and '
                                            'masks/white_matter_mask.nii.gz for anisotropy, and raw/rawField.nii.gz')

    for p in (simple_parser, head_parser, chisep_parser):
        add_common_args(p)

    # head / simple chi-sep-aware signal knobs (single-kernel Dr)
    for p in (head_parser, simple_parser):
        g = p.add_argument_group('single-kernel chi-separation signal (for the Ridani model use chi-sep)')
        g.add_argument('--save-field', default=False, help='save the total field (default: off)', **ONOFF)
        g.add_argument('--save-shimmed-field', default=False, help='save the field after shimming (default: off)', **ONOFF)
        g.add_argument('--save-shimmed-offset-field', default=False,
                       help='save the shimmed field plus the phase offset (default: off)', **ONOFF)
        g.add_argument('--save-chi-pos', default=False, help='save the paramagnetic susceptibility map (chi+) (default: off)',
                       **ONOFF)
        g.add_argument('--save-chi-neg', default=False, help='save the diamagnetic susceptibility map (chi-) (default: off)',
                       **ONOFF)
        g.add_argument('--save-r2prime', default=False, help="save the R2' map computed from chi+ and chi- (default: off)",
                       **ONOFF)
        g.add_argument('--dr', default=qsm_forward.DR_KERNEL, type=float,
                       help="magnitude decay kernel (Hz/ppm) relating |chi| to R2'")
        g.add_argument('--dr-neg', default=None, type=float,
                       help='separate diamagnetic relaxivity (Hz/ppm) for a split model; default: same as --dr')
        g.add_argument('--chisep-signal', default=False,
                       help="use the chi-sep-aware signal model (R2 + Dr*|chi|) instead of R2* (default: off)", **ONOFF)
        g.add_argument('--chisep-multicompartment', default=False,
                       help='multi-compartment GRE magnitude; implies --chisep-signal (default: off)', **ONOFF)
        g.add_argument('--anisotropy', default=False,
                       help='white-matter susceptibility anisotropy; needs --v1 or --angle-map (default: off)', **ONOFF)

    # head-specific
    hg = head_parser.add_argument_group('optional head inputs')
    hg.add_argument('--chi-pos', default=None, help='paramagnetic susceptibility map (chi+); default: max(chi, 0)')
    hg.add_argument('--chi-neg', default=None, help='diamagnetic susceptibility map (chi-); default: min(chi, 0)')
    hg.add_argument('--v1', default=None, help='V1 eigenvector map (4D NIfTI) for white-matter anisotropy')
    hg.add_argument('--r2', default=None, help='pre-computed R2 map; default: from the segmentation')
    hg.add_argument('--angle-map', default=None, help='fibre-to-field angle map (degrees)')

    # simple-specific
    sg = simple_parser.add_argument_group('phantom')
    sg.add_argument('--resolution', default=[100, 100, 100], type=int, nargs=3, metavar=('NX', 'NY', 'NZ'),
                    help='matrix size of the phantom (voxels, 1 mm each)')
    sg.add_argument('--background', default=0, type=float, help='χ of the background (ppm)')
    sg.add_argument('--large-cylinder-val', default=0.005, type=float, help='χ of the large cylinder (ppm)')
    sg.add_argument('--small-cylinder-radii', default=[4, 4, 4, 7], type=float, nargs='+',
                    help='radii of the small cylinders (voxels)')
    sg.add_argument('--small-cylinder-vals', default=[0.05, 0.1, 0.2, 0.5], type=float, nargs='+',
                    help='χ of the small cylinders (ppm)')

    # chi-sep-specific
    cg = chisep_parser.add_argument_group('chi-separation model')
    cg.add_argument('--dr-model', choices=['fixed', 'scaled'], default='fixed',
                    help="Dr magnitude: 'fixed' anchors Dr+ = 137 Hz/ppm (Shin et al. 2021), field-independent; "
                         "'scaled' uses the static-dephasing Dr+ = 107.84*B0 (Yablonskiy & Haacke 1994). Both keep the "
                         "sin^2(theta) shape.")
    cg.add_argument('--isotropic', action='store_true', help='disable white-matter anisotropy (constant Dr-)')
    cg.add_argument('--no-brain-mask', action='store_true',
                    help='do not restrict chi to the brain mask (simulate the whole head, with background field)')
    cg.add_argument('--preset', choices=sorted(chisep.PRESETS), default=None,
                    help='named phantom configuration (field, echoes, resolution, relaxation, signal model, noise); '
                         'the acquisition and chi-sep options above are then ignored. See qsm_forward.chisep. '
                         'Default: none')
    cg.add_argument('--r2prime-source', choices=list(chisep.R2PRIME_SOURCES), default=None,
                    help="with --preset: override what the shipped R2' holds ('formula': the imposed R2'; "
                         "'fitted': R2* - R2 fitted from the noiseless GRE and spin echo); default: the preset's")
    cg.add_argument('--degrade', nargs='+', default=None, choices=list(degrade.LEVELS), metavar='LEVEL',
                    help="with --preset: also write these degraded-input levels next to the ground truth "
                         "(qsm_forward.degrade); default: the preset's degrade_levels")
    cg.add_argument('--wm-rois', default=None,
                    help='with --preset: white-matter label atlas on the native grid (e.g. Ridani WM_fibers_seg.nii.gz) '
                         'to resample into the derivatives')
    return parser


# acquisition flags that --preset replaces (chi-sep prints a note when one of them was given)
PRESET_IGNORES = ('TR', 'TEs', 'flip_angle', 'B0', 'B0_dir', 'voxel_size', 'peak_snr', 'random_seed',
                  'generate_phase_offset', 'generate_shim_field', 'dr_model', 'isotropic', 'no_brain_mask')


def main(argv=None):
    from qsm_forward.checks import run_cli
    return run_cli('qsm-forward', _main, argv)


def _main(argv=None):
    import os
    from qsm_forward.checks import InputError, recording_files
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.mode == 'degrade':
        deriv = os.path.join(args.bids, 'derivatives', 'qsm-forward', f'sub-{args.subject}', 'anat')
        if not any(f.endswith('_fieldmap-local.nii') for f in (os.listdir(deriv) if os.path.isdir(deriv) else [])):
            raise InputError(f"{args.bids} has no chi-sep ground truth for sub-{args.subject} (no *_fieldmap-local.nii "
                             f"in {deriv}). degrade needs a chi-sep phantom: run 'qsm-forward chi-sep DATA OUT "
                             f"--preset NAME' first.")
        written = degrade.degrade_bids(args.bids, args.levels, subject=args.subject, seed=args.seed,
                                       overrides=parse_overrides(args.set))
        for level, paths in written.items():
            for k, v in paths.items():
                print(f"  {level} {k}: {v}")
        return 0
    if args.mode is None:
        parser.print_help()
        return 0

    check_args(args)
    if args.mode == 'head' or (args.mode == 'chi-sep' and not args.preset):
        check_head_data(args.data)

    # ---- chi-separation phantom (Ridani et al. 2026) ----
    if args.mode == 'chi-sep' and args.preset:
        defaults = build_parser().parse_args(['chi-sep', args.data, args.bids])
        if args.overwrite:
            for f in recording_files(args.bids, args.subject):
                os.remove(f)
        given = [n for n in PRESET_IGNORES if getattr(args, n) != getattr(defaults, n)]
        if given:
            print(f"Note: --preset {args.preset} sets the acquisition; ignored: "
                  + ", ".join('--' + n.replace('_', '-') if n != 'flip_angle' else '--flip_angle' for n in given))
        overrides = {} if args.r2prime_source is None else {"r2prime_source": args.r2prime_source}
        if args.degrade is not None:
            overrides["degrade_levels"] = tuple(args.degrade)
        written = chisep.generate_chisep_bids(args.data, args.bids, chisep.preset(args.preset, **overrides),
                                              subject=args.subject, wm_rois=args.wm_rois)
        for k, v in written.items():
            print(f"  {k}: {v}")
        return 0
    if args.mode == 'chi-sep':
        anisotropy = not args.isotropic
        tissue_params = qsm_forward.TissueParams(
            args.data, chisep_anisotropy=anisotropy, chisep_apply_brain_mask=not args.no_brain_mask,
        )
        theta = (qsm_forward.generate_theta_from_v1(tissue_params.v1.get_fdata(), np.array(args.B0_dir))
                 if tissue_params.v1 is not None else None)
        dr_pos_map, dr_neg_map = qsm_forward.generate_dr_maps_ridani(
            tissue_params.seg.get_fdata(), theta, B0=args.B0, anisotropic=anisotropy,
            dr_fixed=(qsm_forward.DR_KERNEL if args.dr_model == 'fixed' else None),
        )
        qsm_forward.generate_bids(
            tissue_params, make_recon_params(args), args.bids,
            save_chi=args.save_chi, save_mask=args.save_mask, save_segmentation=args.save_segmentation,
            save_field=True, save_chi_pos=True, save_chi_neg=True, save_r2prime=True,
            dr_pos_map=dr_pos_map, dr_neg_map=dr_neg_map, chisep_signal=True,
            save_r2=args.save_r2, save_dr_pos=args.save_dr_pos, save_dr_neg=args.save_dr_neg,
            save_t2=args.save_t2, save_se=True, overwrite=args.overwrite,
        )
        return 0

    # ---- head / simple ----
    if args.mode == 'head':
        tissue_params = qsm_forward.TissueParams(
            args.data, chi_pos=args.chi_pos, chi_neg=args.chi_neg,
            v1=args.v1, R2=args.r2, angle_map=args.angle_map,
            maps_B0=7,     # the head phantom's R1 and R2* maps are 7 T; 3 T runs scale them
        )
    else:
        tissue_params = qsm_forward.TissueParams(
            chi=qsm_forward.generate_susceptibility_phantom(
                resolution=args.resolution, background=args.background,
                large_cylinder_val=args.large_cylinder_val,
                small_cylinder_radii=args.small_cylinder_radii,
                small_cylinder_vals=args.small_cylinder_vals,
            )
        )

    qsm_forward.generate_bids(
        tissue_params, make_recon_params(args), args.bids,
        save_chi=args.save_chi, save_mask=args.save_mask, save_segmentation=args.save_segmentation,
        save_field=args.save_field, save_shimmed_field=args.save_shimmed_field,
        save_shimmed_offset_field=args.save_shimmed_offset_field,
        save_chi_pos=args.save_chi_pos, save_chi_neg=args.save_chi_neg, save_r2prime=args.save_r2prime,
        dr=args.dr, dr_neg=args.dr_neg, chisep_signal=args.chisep_signal,
        chisep_multicompartment=args.chisep_multicompartment, anisotropy=args.anisotropy,
        save_r2=args.save_r2, save_dr_pos=args.save_dr_pos, save_dr_neg=args.save_dr_neg,
        save_t2=args.save_t2, save_se=args.save_se, overwrite=args.overwrite,
    )
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
