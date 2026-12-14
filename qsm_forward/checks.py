"""Input checks shared by the command line and the Python API.

:func:`check_acquisition` catches values in the wrong unit (echo times in ms, field strength in mT)
and impossible protocols before a simulation runs, and raises :class:`InputError` with a message
that says what to change. The command-line tools print an :class:`InputError` without a traceback.
"""

from __future__ import annotations

import glob
import os

import numpy as np

# The strongest human MRI scanners are 11.7 T; 21.1 T is the highest field used for MRI at all.
MAX_B0_T = 21.1
MAX_TE_S = 1.0
MAX_TR_S = 10.0
MAX_VOXEL_MM = 10.0


class InputError(ValueError):
    """A user input that cannot be right (wrong unit, wrong order, missing data). The command-line
    tools print the message and exit with status 2, without a traceback."""


def check_acquisition(TEs=None, TR=None, B0=None, voxel_size=None, flip_angle=None, B0_dir=None,
                      peak_snr=None, what="") -> None:
    """Raise :class:`InputError` if an acquisition parameter is out of range or looks like the wrong
    unit. Units: ``TEs`` and ``TR`` in seconds, ``B0`` in tesla, ``voxel_size`` in mm,
    ``flip_angle`` in degrees. Parameters left as None are not checked. ``what`` names the source of
    the values in the message (e.g. "--TEs")."""
    pre = f"{what}: " if what else ""
    if TEs is not None:
        t = np.atleast_1d(np.asarray(TEs, float))
        if t.size == 0:
            raise InputError(f"{pre}no echo times given")
        if not np.all(np.isfinite(t)) or np.any(t <= 0):
            raise InputError(f"{pre}echo times must be positive numbers in seconds; got {t.tolist()}")
        if np.any(t >= MAX_TE_S):
            ms = ", ".join(f"{v / 1000:g}" for v in t)
            raise InputError(f"{pre}echo times are in seconds; {t.tolist()} looks like milliseconds. "
                             f"Did you mean {ms}?")
        if t.size > 1 and np.any(np.diff(t) <= 0):
            raise InputError(f"{pre}echo times must increase from one echo to the next; got {t.tolist()}")
    if TR is not None:
        if not np.isfinite(TR) or TR <= 0:
            raise InputError(f"{pre}repetition time must be a positive number in seconds; got {TR}")
        if TR > MAX_TR_S:
            raise InputError(f"{pre}repetition time is in seconds; {TR} looks like milliseconds. "
                             f"Did you mean {TR / 1000:g}?")
        if TEs is not None and TR < float(np.max(TEs)):
            raise InputError(f"{pre}repetition time {TR} s is shorter than the last echo time "
                             f"{float(np.max(TEs))} s")
    if B0 is not None:
        if not np.isfinite(B0) or B0 <= 0:
            raise InputError(f"{pre}field strength must be a positive number in tesla; got {B0}")
        if B0 > MAX_B0_T:
            hint = f" Did you mean {B0 / 1000:g} T?" if B0 / 1000 <= MAX_B0_T else ""
            raise InputError(f"{pre}field strength is in tesla and at most {MAX_B0_T} T; got {B0}.{hint}")
    if voxel_size is not None:
        v = np.atleast_1d(np.asarray(voxel_size, float))
        if not np.all(np.isfinite(v)) or np.any(v <= 0):
            raise InputError(f"{pre}voxel size must be positive numbers in mm; got {v.tolist()}")
        if np.any(v > MAX_VOXEL_MM):
            raise InputError(f"{pre}voxel size is in mm and at most {MAX_VOXEL_MM:g} mm; got {v.tolist()}")
    if flip_angle is not None and (not np.isfinite(flip_angle) or not 0 < flip_angle <= 180):
        raise InputError(f"{pre}flip angle is in degrees, between 0 and 180; got {flip_angle}")
    if B0_dir is not None:
        d = np.asarray(B0_dir, float).ravel()
        if d.size != 3 or not np.all(np.isfinite(d)) or np.linalg.norm(d) == 0:
            raise InputError(f"{pre}B0 direction must be three numbers, not all zero; got {d.tolist()}")
    if peak_snr is not None and (np.isnan(peak_snr) or peak_snr <= 0):
        raise InputError(f"{pre}peak SNR must be positive (inf for no noise); got {peak_snr}")


def recording_files(bids_dir: str, subject, session=None, acq=None, run=None, suffix=None,
                    derivatives: bool = True) -> list:
    """Files that :func:`qsm_forward.generate_bids` writes for one recording (subject, session,
    acquisition, run) and that already exist in ``bids_dir``: the raw ``anat`` files (with
    ``suffix``, only those of that BIDS suffix, e.g. MEGRE) and, if ``derivatives``, the ground truth
    in ``derivatives/qsm-forward``. Other subjects, sessions and runs are not listed."""
    name = f"sub-{subject}"
    for key, val in (("ses", session), ("acq", acq), ("run", run)):
        if val:
            name += f"_{key}-{val}"
    found = []
    tops = [bids_dir] + ([os.path.join(bids_dir, "derivatives", "qsm-forward")] if derivatives else [])
    for top in tops:
        d = os.path.join(top, f"sub-{subject}")
        if session:
            d = os.path.join(d, f"ses-{session}")
        for f in sorted(glob.glob(os.path.join(glob.escape(d), "anat", glob.escape(name) + "_*"))):
            stem = os.path.basename(f)[len(name):]
            # sub-1_echo-1_... belongs to this recording; sub-1_run-2_... is another recording
            if (not acq and stem.startswith("_acq-")) or (not run and stem.startswith("_run-")):
                continue
            if suffix and top == bids_dir and not stem.endswith(
                    tuple(f"_{suffix}{x}" for x in (".nii", ".nii.gz", ".json"))):
                continue
            found.append(f)
    return found


def nonempty(path: str) -> bool:
    """True if ``path`` is a folder with anything in it."""
    return os.path.isdir(path) and any(os.scandir(path))


def help_formatter():
    """An argparse formatter that adds "(default: X)" to every option whose help does not already
    say its default (None and False defaults are left out)."""
    import argparse

    class _Formatter(argparse.ArgumentDefaultsHelpFormatter):
        def _get_help_string(self, action):
            h = action.help or ""
            if action.default in (None, False, argparse.SUPPRESS) or "default" in h.lower():
                return h
            if action.default is True:
                return h + " (default: on)"
            return super()._get_help_string(action)

    return _Formatter


def run_cli(prog: str, fn, argv=None) -> int:
    """Run a command-line entry point with line-buffered output (progress shows up in a log file as
    it happens) and print an :class:`InputError` or a missing file as one line, without a traceback."""
    import sys
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):     # pragma: no cover  (stdout replaced, e.g. in tests)
        pass
    try:
        return fn(argv)
    except (InputError, FileNotFoundError, FileExistsError) as e:
        msg = str(e) if not isinstance(e, OSError) or not e.filename else f"{e.strerror}: {e.filename}"
        print(f"{prog}: error: {msg}", file=sys.stderr)
        return 2

