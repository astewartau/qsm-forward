# QSM Forward Model

This package provides a Python API and CLI for simulating input data for Quantitative Susceptibility Mapping (QSM), including BIDS-compliant magnitude and phase MRI. This is also known as the QSM *forward problem* or *forward model*. A good quality forward model is important for testing and evaluating QSM algorithms under controlled conditions and in developing deep-learning models for QSM.

Based on Marques, J. P., et al. (2021). QSM reconstruction challenge 2.0: A realistic in silico head phantom for MRI data simulation and evaluation of susceptibility mapping procedures. Magnetic Resonance in Medicine, 86(1), 526-542. https://doi.org/10.1002/mrm.28716

The optional chi-separation model (paramagnetic/diamagnetic susceptibility splitting, per-tissue χ⁺/χ⁻ reference values, white-matter anisotropy, and the chi-sep-aware GRE signal, T2/R2, Dr, R2′ and 3T-scaling maps) is a Python port of the [Susceptibility-Separation-Phantom](https://github.com/neuropoly/Susceptibility-Separation-Phantom) (MIT, © NeuroPoly 2024). Per-tissue χ⁺/χ⁻ and white-matter anisotropy values are taken from that phantom's `data/chimodel/SusceptibilityValues.mat` and README Tables 1–2. If you use these features, please also cite Ridani, D., De Leener, B., & Alonso-Ortiz, E. (2026). A realistic in-silico brain phantom for quantifying susceptibility anisotropy-induced error in susceptibility separation. Magnetic Resonance in Medicine. https://doi.org/10.1002/mrm.70468. See the [`NOTICE`](NOTICE) file for full attribution.

Includes code for:

 - Field model (forward multiplication with dipole kernel based on chi)
 - Signal model (magnitude and phase simulation based on field/M0/R1/R2star)
 - Phase offset model
 - Noise model
 - Shim field model
 - k-space cropping
 - Chi-separation model (paramagnetic χ⁺ / diamagnetic χ⁻ splitting, R2/R2′/Dr maps, chi-sep-aware GRE signal, and white-matter anisotropy)

## Install

```bash
pip install qsm-forward
```

The hidden-truth cases (`qsm-forward-challenge case`, `download-shi`) are newer than the last
release; until the next one, install from GitHub:

```bash
pip install "git+https://github.com/astewartau/qsm-forward"
```

## Quickstart

A simple phantom, no data needed (about 5 s and 1 GB of memory):

```bash
qsm-forward simple bids
```

```
├── .bidsignore
├── README
├── dataset_description.json
├── derivatives
│   └── qsm-forward
│       ├── dataset_description.json
│       └── sub-1
│           └── anat
│               ├── sub-1_Chimap.nii
│               ├── sub-1_dseg.nii
│               └── sub-1_mask.nii
└── sub-1
    └── anat
        ├── sub-1_echo-1_part-mag_MEGRE.json
        ├── sub-1_echo-1_part-mag_MEGRE.nii
        ├── sub-1_echo-1_part-phase_MEGRE.json
        ├── sub-1_echo-1_part-phase_MEGRE.nii
        ├── sub-1_echo-2_part-mag_MEGRE.json
        ├── sub-1_echo-2_part-mag_MEGRE.nii
        ├── sub-1_echo-2_part-phase_MEGRE.json
        ├── sub-1_echo-2_part-phase_MEGRE.nii
        ├── sub-1_echo-3_part-mag_MEGRE.json
        ├── sub-1_echo-3_part-mag_MEGRE.nii
        ├── sub-1_echo-3_part-phase_MEGRE.json
        ├── sub-1_echo-3_part-phase_MEGRE.nii
        ├── sub-1_echo-4_part-mag_MEGRE.json
        ├── sub-1_echo-4_part-mag_MEGRE.nii
        ├── sub-1_echo-4_part-phase_MEGRE.json
        └── sub-1_echo-4_part-phase_MEGRE.nii
```

Magnitude and phase are in `bids/sub-1/anat`; the susceptibility truth (`*_Chimap.nii`, ppm), brain
mask and segmentation are in `bids/derivatives/qsm-forward`. The defaults are 7 T, four echoes
(4, 12, 20, 28 ms), 1 mm voxels and no noise; `qsm-forward simple --help` lists every option with its
default. Times are in seconds and the field in tesla: `--TEs 4 12 20` is rejected with a hint that
it looks like milliseconds. Running again into the same folder replaces the files it writes and
warns about older ones (for example, echoes a shorter run does not write); `--overwrite` removes them
first.

A realistic head from the public Shi et al. 2022 data, as a hidden-truth case with random edits
(about 330 MB download, 4 minutes and 4 GB of memory):

```bash
qsm-forward-challenge download-shi 1 --out shi
qsm-forward-challenge case --shi-raw shi/raw/subject1/1.mat --shi-processed shi/processed/Subject1 --out cases/c001
qsm-forward-challenge grade cases/c001/answers --chi-map cases/c001/answers/chi.nii.gz   # the truth itself passes
```

Give `cases/c001/task` to the solver and grade the χ map it returns. Leave out the edits
(`--augmentations intact`) for a plain simulation of the head. The notebooks in
[`notebooks/`](notebooks/) walk through both, and the hidden-truth case end to end.

## Which command or function for which task

| Task | Command line | Python |
|---|---|---|
| Simple phantom, no data needed | `qsm-forward simple OUT` | `TissueParams(chi=generate_susceptibility_phantom(...))` + `generate_bids` |
| Head from the 2019 QSM challenge phantom (data on request from [Donders](https://doi.org/10.34973/m20r-jt17)) | `qsm-forward head DATA OUT` | `TissueParams(DATA, maps_B0=7)` + `generate_bids` |
| Head from the Shi et al. 2022 data, no edits | `qsm-forward-challenge download-shi N`, then `qsm-forward-challenge case ... --augmentations intact` or `make` without `--values` | `cases.make_case(out, augmentations="intact", **cases.download_shi(N, "shi"))` |
| Head from any in vivo χ map and multi-echo magnitude | `qsm-forward-challenge make --chi ... --magnitude ... --mask ... --regions ... --region-names ... --source-TEs ...` | `phantoms.build_invivo_phantom` + `phantoms.simulate_acquisition` |
| Strong sources, lesions, calcifications | the script [`examples/invivo_phantoms.py`](qsm_forward/examples/invivo_phantoms.py) | `phantoms.insert_sources` |
| Challenge task with chosen edits | `qsm-forward-challenge values -o v.yaml`, then `make --values v.yaml` | `challenge.make_challenge(values=...)` |
| Hidden-truth case with random edits | `qsm-forward-challenge case` | `cases.make_case` |
| New heads from one subject (warped, tissue values and texture redrawn; on by default in `case`) | `qsm-forward-challenge head ... --out DIR` to look at one; `case --texture marques\|chi`, `case --no-warp` | `heads.generate_head(heads.load_shi_head(...), seed)`; any multi-echo GRE head: `heads.load_nifti_head` |
| Grade a χ map or region means | `qsm-forward-challenge grade ANSWERS --chi-map MAP` or `grade ANSWERS means.csv` | `cases.grade_case`, `challenge.grade` |
| Chi-separation phantom | `qsm-forward chi-sep DATA OUT --preset NAME` | `chisep.generate_chisep_bids(DATA, OUT, chisep.preset(NAME))` |
| Degraded derived inputs of a chi-sep phantom | `qsm-forward degrade OUT` | `degrade.degrade_bids` |
| 2D multi-slice | `--voxel-size 1 1 3 --slice-phase-offsets interleaved --slice-gap 1` | `ReconParams(slice_phase_offsets=..., slice_gap=...)` |
| Oblique B0 | `--B0-dir X Y Z` | `ReconParams(B0_dir=...)` |
| Add noise afterwards | | `phantoms.add_bids_noise` |

**Python and the command line.** `qsm-forward head` scales the head phantom's 7 T R1 and R2* maps
to the simulated field (`maps_B0=7`). In Python, `TissueParams(DATA)` uses them unchanged unless you
pass `maps_B0=7`, as before, and prints a warning when the field is not 7 T. The CLI also sets
`random_seed=42` and `suffix="MEGRE"`, where `ReconParams` defaults to no seed and to `MEGRE` (several
echoes) or `T2starw` (one echo).

## Example using simulated sources

In this example, we simulated susceptibility sources (spheres and rectangles) to generate a BIDS directory:

```python
import qsm_forward

if __name__ == "__main__":
    recon_params = qsm_forward.ReconParams()
    recon_params.subject = "simulated-sources"
    recon_params.peak_snr = 100
    recon_params.random_seed = 42

    tissue_params = qsm_forward.TissueParams(
        chi=qsm_forward.generate_susceptibility_phantom(
            resolution=[100, 100, 100],
            background=0,
            large_cylinder_val=0.005,
            small_cylinder_radii=[4, 4, 4, 7],
            small_cylinder_vals=[0.05, 0.1, 0.2, 0.5]
        )
    )

    qsm_forward.generate_bids(tissue_params, recon_params, "bids")
```

```
├── .bidsignore
├── README
├── dataset_description.json
├── derivatives
│   └── qsm-forward
│       ├── dataset_description.json
│       └── sub-simulated-sources
│           └── anat
│               ├── sub-simulated-sources_Chimap.nii
│               ├── sub-simulated-sources_dseg.nii
│               └── sub-simulated-sources_mask.nii
└── sub-simulated-sources
    └── anat
        ├── sub-simulated-sources_echo-1_part-mag_MEGRE.json
        ├── sub-simulated-sources_echo-1_part-mag_MEGRE.nii
        ├── sub-simulated-sources_echo-1_part-phase_MEGRE.json
        ├── sub-simulated-sources_echo-1_part-phase_MEGRE.nii
        ├── sub-simulated-sources_echo-2_part-mag_MEGRE.json
        ├── sub-simulated-sources_echo-2_part-mag_MEGRE.nii
        ├── sub-simulated-sources_echo-2_part-phase_MEGRE.json
        ├── sub-simulated-sources_echo-2_part-phase_MEGRE.nii
        ├── sub-simulated-sources_echo-3_part-mag_MEGRE.json
        ├── sub-simulated-sources_echo-3_part-mag_MEGRE.nii
        ├── sub-simulated-sources_echo-3_part-phase_MEGRE.json
        ├── sub-simulated-sources_echo-3_part-phase_MEGRE.nii
        ├── sub-simulated-sources_echo-4_part-mag_MEGRE.json
        ├── sub-simulated-sources_echo-4_part-mag_MEGRE.nii
        ├── sub-simulated-sources_echo-4_part-phase_MEGRE.json
        └── sub-simulated-sources_echo-4_part-phase_MEGRE.nii
```

Some representative images including the mask, first and last-echo phase image, and ground truth susceptibility (chi):

![simulated sources](images/sources.png)

## Example using head phantom data

In this example, we generate a BIDS-compliant dataset based on the [realistic in-silico head phantom](https://doi.org/10.34973/m20r-jt17). If you have access to the head phantom, you need to retain the `data` directory which provides relevant tissue parameters (`chimodel/`, `maps/` and `masks/`). Its R1 and R2* maps are 7 T: add `maps_B0=7` to `TissueParams` when you simulate another field strength, as `qsm-forward head` does.

```python
import qsm_forward
import numpy as np

if __name__ == "__main__":
    tissue_params = qsm_forward.TissueParams(root_dir="~/data")
    
    recon_params_all = [
        qsm_forward.ReconParams(voxel_size=voxel_size, peak_snr=100, random_seed=42, session=session)
        for (voxel_size, session) in [
            (np.array([0.8, 0.8, 0.8]), "0p8"),
            (np.array([1.0, 1.0, 1.0]), "1p0"),
            (np.array([1.2, 1.2, 1.2]), "1p2")
        ]
    ]

    for recon_params in recon_params_all:    
        qsm_forward.generate_bids(tissue_params=tissue_params, recon_params=recon_params, bids_dir="bids")
```

```
bids/
├── .bidsignore
├── README
├── dataset_description.json
├── derivatives
│   └── qsm-forward
│       ├── dataset_description.json
│       └── sub-1
│           ├── ses-0p8
│           │   └── anat
│           │       ├── sub-1_ses-0p8_Chimap.nii
│           │       ├── sub-1_ses-0p8_dseg.nii
│           │       └── sub-1_ses-0p8_mask.nii
│           ├── ses-1p0   (the same files with ses-1p0)
│           └── ses-1p2   (the same files with ses-1p2)
└── sub-1
    ├── ses-0p8
    │   └── anat
    │       ├── sub-1_ses-0p8_echo-1_part-mag_MEGRE.json
    │       ├── sub-1_ses-0p8_echo-1_part-mag_MEGRE.nii
    │       ├── sub-1_ses-0p8_echo-1_part-phase_MEGRE.json
    │       ├── sub-1_ses-0p8_echo-1_part-phase_MEGRE.nii
    │       ├── ...   (echoes 2 and 3)
    │       ├── sub-1_ses-0p8_echo-4_part-mag_MEGRE.json
    │       ├── sub-1_ses-0p8_echo-4_part-mag_MEGRE.nii
    │       ├── sub-1_ses-0p8_echo-4_part-phase_MEGRE.json
    │       └── sub-1_ses-0p8_echo-4_part-phase_MEGRE.nii
    ├── ses-1p0   (the same files with ses-1p0)
    └── ses-1p2   (the same files with ses-1p2)
```

Some representative images including the ground truth chi map, first-echo magnitude image, and first and last-echo phase images:

![head phantom](images/head_phantom.png)

## Example including T1-weighted images

```python
import qsm_forward
import numpy as np

if __name__ == "__main__":
    tissue_params = qsm_forward.TissueParams(root_dir="~/data")
    
    recon_params_all = [
        qsm_forward.ReconParams(voxel_size=voxel_size, session=session, TEs=TEs, TR=TR, flip_angle=flip_angle, random_seed=42, suffix=suffix, save_phase=save_phase)
        for (voxel_size, session, TEs, TR, flip_angle, suffix, save_phase) in [
            (np.array([0.64, 0.64, 0.64]), "0p64", np.array([3.5e-3]), 7.5e-3, 40, "T1w", False),
            (np.array([0.64, 0.64, 0.64]), "0p64", np.array([0.004, 0.012, 0.02, 0.028]), 0.05, 15, "T2starw", True),
        ]
    ]

    for recon_params in recon_params_all:    
        qsm_forward.generate_bids(tissue_params=tissue_params, recon_params=recon_params, bids_dir="bids")
```

```
├── .bidsignore
├── README
├── dataset_description.json
├── derivatives
│   └── qsm-forward
│       ├── dataset_description.json
│       └── sub-1
│           └── ses-0p64
│               └── anat
│                   ├── sub-1_ses-0p64_Chimap.nii
│                   ├── sub-1_ses-0p64_dseg.nii
│                   └── sub-1_ses-0p64_mask.nii
└── sub-1
    └── ses-0p64
        └── anat
            ├── sub-1_ses-0p64_T1w.json
            ├── sub-1_ses-0p64_T1w.nii
            ├── sub-1_ses-0p64_echo-1_part-mag_T2starw.json
            ├── sub-1_ses-0p64_echo-1_part-mag_T2starw.nii
            ├── sub-1_ses-0p64_echo-1_part-phase_T2starw.json
            ├── sub-1_ses-0p64_echo-1_part-phase_T2starw.nii
            ├── sub-1_ses-0p64_echo-2_part-mag_T2starw.json
            ├── sub-1_ses-0p64_echo-2_part-mag_T2starw.nii
            ├── sub-1_ses-0p64_echo-2_part-phase_T2starw.json
            ├── sub-1_ses-0p64_echo-2_part-phase_T2starw.nii
            ├── sub-1_ses-0p64_echo-3_part-mag_T2starw.json
            ├── sub-1_ses-0p64_echo-3_part-mag_T2starw.nii
            ├── sub-1_ses-0p64_echo-3_part-phase_T2starw.json
            ├── sub-1_ses-0p64_echo-3_part-phase_T2starw.nii
            ├── sub-1_ses-0p64_echo-4_part-mag_T2starw.json
            ├── sub-1_ses-0p64_echo-4_part-mag_T2starw.nii
            ├── sub-1_ses-0p64_echo-4_part-phase_T2starw.json
            └── sub-1_ses-0p64_echo-4_part-phase_T2starw.nii
```

Some representative images including the T2starw and T1w magnitude images:

![T1w and T2starw](images/t1w.png)

## Example simulating oblique acquisition

In this [example](qsm_forward/examples/simulated_sources_oblique.py), we simulated spherical susceptibility sources to generate a BIDS directory with a range of B0 directions:

![oblique acquisition](images/oblique.png)

On the left is the phase image with the two sources with an axial B0 direction. On the right is a phase image with the two sources with a B0 direction rotated 30 degrees about the x axis.

## Example simulating a 2D multi-slice acquisition

3D acquisitions sample a contiguous volume. A 2D multi-slice acquisition excites one slice at a
time, which gives it two properties that break tools written for 3D data, and both can be
simulated here.

Each slice is excited separately and so carries its own constant receive phase offset.
`slice_phase_offsets` applies them to the complex signal: `'random'` draws an independent offset
per slice, and `'interleaved'` alternates between two values, mimicking an acquisition collected
in two passes. The offsets are a property of the slice rather than the echo, so they are shared by
every echo of a multi-echo train — which is why they land in the intercept of `phi(TE) = phi0 +
gamma*dB*TE` and cancel in a linear fit across echoes. They are recorded in the sidecar as
`SlicePhaseOffsets`.

Slices are also often sampled at a pitch larger than their thickness. `slice_gap` leaves a gap
between the excited slabs, so the sampled volume is no longer contiguous. This case is worth
generating deliberately: the FFT-based dipole kernel assumes a contiguous grid, so on gapped data
it is invalid and any susceptibility map derived from it is wrong rather than approximate. The
sidecar records `SliceThickness` and `SliceGap` separately, since NIfTI can only carry the pitch.

```python
recon_params = qsm_forward.ReconParams(
    voxel_size=np.array([1.0, 1.0, 3.0]),   # 3 mm slices, 1 mm in plane
    slice_phase_offsets='interleaved',      # or 'random', or an explicit list of radians
    slice_gap=1.0,                          # 3 mm slabs at a 4 mm pitch (omit for contiguous)
)
```

```
qsm-forward head ~/data bids --voxel-size 1 1 3 --slice-phase-offsets interleaved --slice-gap 1
```

Note that the field of view is fixed by the tissue model and the matrix size is a whole number, so
the achievable voxel size is `FOV / matrix` and the request is quantised to the nearest matrix.
Asking for 3 mm slices across a 64 mm field of view gives 21 slices of 3.048 mm. The sidecar and
the NIfTI affine report what was actually sampled, not what was asked for, so the signal and the
ground-truth maps always describe the same grid.

## Example building phantoms from in vivo data, with strong sources and pathology

`qsm_forward.phantoms` turns an in vivo χ map and the multi-echo magnitude it came from into a head
phantom with an exact truth, so each subject and scanner gives a new anatomy, and inserts strong
sources with known position, size and strength. The module docstring describes each step.

- **Choice of χ source**: a single-orientation reconstruction carries its inversion's cone
  suppression into the truth, and reconstructions of the phantom are then suppressed twice. A
  multi-orientation COSMOS map has no single-orientation cone deficit and is the preferred source
  where one exists; any well-regularised single-orientation map works, with that caveat.
- **χ truth**: the in vivo map inside the brain, cleaned by `clean_chi`: outliers at the mask rim
  (and isolated ones inside) replaced, the rim that V-SHARP eroded filled with mirrored texture,
  streak power on the magic cone clamped to the off-cone level, and the white-noise floor removed
  by a Wiener filter fitted to the map's own power-law spectrum. Whatever noise and streaking
  survive become "anatomy"; more cleaning makes the truth too smooth. `clean_chi` reports what it
  removed.
- **Outside the brain**: a head model from the first-echo magnitude (soft tissue, bone, air
  cavities, outside air) with the χ values of the 2019 head phantom (air +9.2, bone -2.1, soft
  tissue 0 ppm), so background fields come from real head geometry. M0 and R2* are fitted from
  the echoes. The phantom is extended inferiorly (`neck_mm`) so the FFT forward model sees neck,
  not air, below the field of view; `simulate` crops the outputs back.
- **Strong sources**: `insert_sources(phantom, specs or preset, seed)` adds calcifications,
  haemorrhages, microbleeds, MS-like lesions with paramagnetic rims and central veins, and enlarged
  veins, with matching M0 and R2* (signal voids), an instance label map and a source table. The
  `streak-heavy` preset puts many strong sources of both signs in one brain. Calcifications carry
  seg label 16, which QSM-CI's calcification metrics read.
- **Streak labels**: `cone_restricted_error(recon, truth, mask, voxel_size, B0_dir)` is the
  reconstruction error restricted to the magic-angle cone in k-space.
- **Brain labels**: pass `seg=` to `build_invivo_phantom` with labels in the 2019 head phantom's
  scheme (1 caudate, 2 globus pallidus, 3 putamen, 4 red nucleus, 5 dentate, 6 substantia nigra,
  7 thalamus, 8 white matter, 9 grey matter, 10 CSF), which is what QSM-CI's region metrics read and
  what `insert_sources` uses to place lesions in white matter or deep grey matter.
  `seg_from_freesurfer(aseg, overrides)` maps a SynthSeg/FreeSurfer segmentation (e.g.
  `qsmxt segment magnitude.nii.gz -o aseg.nii.gz`) to that scheme; the red nucleus, dentate and
  substantia nigra are not in aseg and come from `overrides` (another atlas). Labels set R1 per
  tissue from literature T1 values at 3 T (`T1_3T_BY_LABEL`).
- **No inverse crime**: `upsample_phantom(phantom, 1.5)` puts the phantom on a finer grid (smooth
  class boundaries, spline χ); insert sources after it so their edges have fine partial volume.
  `simulate_acquisition(phantom, bids_dir, TEs, B0, TR, flip_angle, voxel_size, noise_sigma=...)`
  then simulates the signal there and reduces it to the acquisition matrix by k-space cropping, as
  `ReconGrid` does, and writes reference maps (χ, mask, total/shimmed/local field) as partial-volume
  averages over each acquisition voxel. It uses a single-precision dipole field (`dipole_field`)
  and a subsampled shim fit, so a 0.67 mm head (about 35 M voxels) simulates in about 1.5 min and
  3 GB, where `generate_bids` pads to 8x the volume in double precision.
- **Noise**: `noise_sigma` (or `add_bids_noise` afterwards) is complex Gaussian noise in the
  signal's own units. M0 is in the units of the source magnitude, so a σ measured on the source
  data applies directly; measure it inside the brain, since coil-combined data often has a
  suppressed background.
- **Simulation**: `simulate(phantom, recon_params, bids_dir)` calls `generate_bids` with the true
  total field (`*_fieldmap.nii`), true local field (`*_fieldmap-local.nii`) and shimmed total field
  saved, and writes the source labels (`*_desc-sources_dseg.nii`) and the source table
  (`*_phantom.json`).

```python
import nibabel as nib, numpy as np
from qsm_forward import ReconParams, phantoms

chi = nib.load("chi.nii.gz")                      # in vivo χ (ppm), e.g. iLSQR with a BET mask
mag = nib.load("magnitude.nii.gz").get_fdata()    # echoes last
brain = nib.load("mask.nii.gz").get_fdata() > 0
ph = phantoms.build_invivo_phantom(chi.get_fdata(), mag, TEs, chi.header.get_zooms()[:3], brain,
                                   affine=chi.affine, TR=0.035, flip_angle=15)
ph = phantoms.insert_sources(ph, "streak-heavy", seed=1)
ph.save("phantom")
phantoms.simulate(ph, ReconParams(TEs=np.array(TEs), B0=3, peak_snr=100, random_seed=1), "bids")
```

Simulating on a finer grid than the truth, with labels and a measured noise level:

```python
aseg = nib.load("aseg.nii.gz").get_fdata()        # qsmxt segment on the first-echo magnitude
seg = phantoms.seg_from_freesurfer(aseg)
ph = phantoms.build_invivo_phantom(cosmos, mag, TEs, (1, 1, 1), brain, seg=seg, TR=0.044, flip_angle=20)
fine = phantoms.upsample_phantom(ph, 1.5)          # 0.667 mm
fine = phantoms.insert_sources(fine, "streak-heavy", seed=1)
phantoms.simulate_acquisition(fine, "bids", TEs, B0=3, TR=0.044, flip_angle=20,
                              voxel_size=(1, 1, 1), noise_sigma=7.0, seed=1)
```

[`examples/invivo_phantoms.py`](qsm_forward/examples/invivo_phantoms.py) does both from the command
line for a QSM-CI harmonization acquisition (`--seg`, `--upsample`, `--noise-sigma`).

## QSM challenge datasets with edited regional susceptibility

`qsm-forward-challenge` makes QSM tasks with known answers. Each task is a simulated multi-echo scan
(magnitude and phase NIfTI with BIDS sidecars) of a real head, from the Shi et al. 2022 COSMOS data,
with chosen regions changed (for example, left globus pallidus +0.06 ppm against the right, or a
random value per seed). The answers go to a separate folder. Region values are set in a plain YAML
file, and runs are reproducible from a seed.

```bash
qsm-forward-challenge download-shi 1 --out shi           # shi/raw/subject1/1.mat, shi/processed/Subject1
qsm-forward-challenge values -o my-values.yaml          # edit: keep / set / offset / scale per region
qsm-forward-challenge make --shi-raw shi/raw/subject1/1.mat --shi-processed shi/processed/Subject1 \
    --values my-values.yaml --out tasks/s1               # -> task/ and answers/
qsm-forward-challenge grade tasks/s1/answers submission.csv
```

`qsm-forward-challenge case` makes hidden-truth cases with random, seeded edits and grades the
solver's χ map (see the quickstart above). Each case is built on a new head made from the subject for
its seed: warped, with redrawn tissue values and a texture that follows the head's own R2* (Marques
et al. 2021 model) or the subject's COSMOS texture (`--texture chi`); `--no-warp` uses the subject as
it is. The head generator takes any multi-echo GRE head with a brain mask and a label map
(`qsm_forward.heads`; docs/challenges.md, "Warped heads"). The run log shows progress and the output folders only;
the edits and the seed are in the answers folder.

Guide (download, run, edit values, outputs, grading, what could still allow cheating):
[docs/challenges.md](docs/challenges.md).

## Example simulating chi-separation (paramagnetic/diamagnetic) sources

The optional chi-separation model splits total susceptibility into paramagnetic (χ⁺, e.g. iron) and diamagnetic (χ⁻, e.g. myelin/calcium) components and derives the associated relaxation maps. When you don't supply explicit χ⁺/χ⁻ maps, they are derived from the phantom's tissue segmentation using per-tissue reference values (see the attribution note above). Passing `chisep_signal=True` additionally switches the MEGRE magnitude to the chi-sep-aware signal model (R2 + Dr·|χ|) instead of R2*.

The dedicated `chi-sep` CLI subcommand reproduces the Ridani et al. (2026) source-separation phantom directly — orientation-dependent white-matter relaxivity and all — from a head-phantom data directory:

```
qsm-forward chi-sep ~/data bids --B0 7 --voxel-size 1 1 1 --peak-snr 100 --save-se
# --dr-model {fixed,scaled}    relaxivity magnitude (default fixed; see "How the model works")
# --isotropic                  disable white-matter anisotropy (constant Dr-)
# --chisep-multicompartment    hollow-cylinder WM signal (θ recoverable from the beat)
# --no-brain-mask              simulate the whole head (keep the background field)
```

### Named chi-separation phantoms

`qsm-forward chi-sep DATA BIDS --preset NAME` (or `qsm_forward.chisep.generate_chisep_bids` in Python) builds a complete phantom from one named configuration. All presets share the same Ridani χ⁺/χ⁻ anatomy; they differ in how the sources relax, the signal model and the protocol.

| Preset | B0 | Voxel | GRE echoes (ms) | Spin echo | Noise | Relaxation (R2′) | R2 | Shipped R2′ |
|---|---|---|---|---|---|---|---|---|
| `ridani-3t-iso` | 3 T | 0.64 mm | 3:4:23 | – | none | region-disjoint, Dr⁺ = 107.84·B0, Dr⁻ = 700.8·B0/7 | tissue | formula |
| `ridani-3t-aniso` | 3 T | 0.64 mm | 3:4:23 | – | none | region-disjoint, Dr⁻ = 133.77·B0·sin²θ | tissue | formula |
| `ridani-7t-aniso` | 7 T | 0.64 mm | 4:8:28 | – | none | as above at 7 T | tissue | formula |
| `chisep-mc` | 7 T | 1 mm | 3:6:45 | 10:20:70 | SNR 100 | region-disjoint, Dr⁺ = 320; hollow-cylinder white matter | tissue | formula |
| `linear-3t-dr142` | 3 T | 1 mm | 5:5:30 | 10:20:70 | SNR 100 | co-located, R2′ = 141.7·(\|χ⁺\| + \|χ⁻\|) (137·B0/2.9) | tissue | fitted |
| `linear-3t-dr114` | 3 T | 1 mm | 5:5:30 | 10:20:70 | SNR 100 | co-located, Dr = 114 | tissue | fitted |
| `linear-3t-dr324` | 3 T | 1 mm | 5:5:30 | 10:20:70 | SNR 100 | co-located, Dr = 323.5 (2πγB0/(9√3)) | tissue | fitted |
| `r2star-3t` | 3 T | 1 mm | 5:5:30 | 10:20:70 | SNR 100 | co-located, Dr = 141.7 | (274 − Dr)·(\|χ⁺\| + \|χ⁻\|) | fitted |
| `meso-3t` | 3 T | 1 mm | 2.7:2.9:46.2 | 10:20:70 | SNR 100 | mesoscopic sub-voxel sources (diffusion LUT) | tissue | fitted |
| `wm-micro-7t` | 7 T | 1 mm | 3:6:45 | 10:20:70 | SNR 100 | mesoscopic sub-voxel sources (diffusion LUT) | tissue | fitted |
| `spheres-3t-paper` | 3 T | 1 mm | 2.7:2.9:46.2 | 10:20:70 | SNR 100 | water-containing spheres, intra-source water at (2/3)χγB0 | tissue | fitted |
| `spheres-3t-lorentz` | 3 T | 1 mm | 2.7:2.9:46.2 | 10:20:70 | SNR 100 | water-containing spheres, Lorentz-corrected | tissue | fitted |
| `spheres-3t-paper-highchi` | 3 T | 1 mm | 2.7:2.9:46.2 | 10:20:70 | SNR 100 | as `spheres-3t-paper`, source χ up to 0.40 ppm (outside the authors' range; robustness) | tissue | fitted |
| `spheres-3t-lorentz-highchi` | 3 T | 1 mm | 2.7:2.9:46.2 | 10:20:70 | SNR 100 | as `spheres-3t-lorentz`, source χ up to 0.40 ppm (outside the authors' range; robustness) | tissue | fitted |

- **Region-disjoint** (Ridani et al., 2026): only χ⁺ relaxes outside white matter and only χ⁻ inside it. **Co-located**: both sources relax in every voxel with one relaxivity, mono-exponential, phase linear in TE.
- `r2star-3t` makes R2\* = 274·(|χ⁺| + |χ⁻|) hold exactly (Dimov et al., 2022). Its R2 is zero wherever there is no source (e.g. CSF), which is not physical.
- **Shipped R2′.** *formula* is the R2′ the generator imposes. *fitted* is R2\* − R2 from log-linear fits of the noiseless GRE and spin echo over the protocol's echo times (the spin echo is simulated for the fit even when it is not saved). With *fitted*, the formula map is also written as `*_desc-formula_R2prime.nii`. `--r2prime-source` overrides a preset's choice.
- **Mesoscopic** (`qsm_forward.mesoscopic`): brain voxels get the signal of explicit sub-voxel sources from a look-up table: myelinated axons as hollow cylinders with the Wharton & Bowtell sheath tensor, and iron as clusters plus ferritin-scale spheres (Dr⁺ ≈ 140 Hz/ppm at 3 T emerges from the diffusion table). White matter uses its fibre angle, other tissue the orientation average. χ⁻ is scored as the orientation-independent sheath χ·MVF (`*_Chimap-neg.nii`). The field follows the apparent χ⁻ (`*_desc-apparent_Chimap-neg.nii`), and `*_Chimap.nii` is χ⁺ + apparent χ⁻, the total the field is computed from, so in white matter it differs from χ⁺ + χ⁻ (scored). The water's intrinsic R2 is the tissue R2 minus the table's own spin-echo loss (iron, myelin water), floored at the head model's CSF R2, so the simulated spin echo reproduces `*_R2map.nii` except where the floor binds (recorded in the sidecar and `*_desc-r2floor_mask.nii`).
- **Spheres** (after Chen et al., 2021): water-containing para- and diamagnetic spheres, static dephasing, in two intra-source conventions. Each voxel's bulk χ± is split into a sphere volume fraction ζ± and a source susceptibility χ_s± (ζ·χ_s = bulk). The `spheres-3t-*` presets keep χ_s within the range the authors simulated: at most 0.127 ppm, the value at which the source water's phase (2/3)γB0·χ_s·TE reaches π at the last echo. Strong sources reach their bulk χ through a larger fraction instead, up to a total ζ+ + ζ− of 0.6. Where even that is not enough (mostly the pallidus, dentate, red nucleus and substantia nigra), χ_s rises above the cap. Those voxels are marked in `*_desc-sourcerange_mask.nii` and summarised in the sidecar (`SignalModel.Sources`); the ground truth is unchanged. The `-highchi` presets keep the earlier split (ζ ≤ 0.35, χ_s up to 0.40 ppm in deep grey matter). That is outside the authors' validated range, and it makes the voxel signal beat in a way DECOMPOSE's model cannot fit, so use them as robustness phantoms only. `*_Chimap-echoes.nii` is the per-echo χ(TE): the ground-truth χ plus STAR(echo i) − STAR_ref(echo i), where both are per-echo STAR-QSM reconstructions with the same processing, of the noiseless phase and of a perfectly linear phase (ground-truth field × TE). STAR's own echo dependence cancels, so only the tissue's remains. This needs QSM.rs's `star_file` and `laplacian_unwrap_file` example binaries (`$QSM_FORWARD_QSMRS_BIN`).
- **Calcification** (`meso-3t`, `wm-micro-7t`; `calcification` in `ChisepConfig`): the challenge head's calcification (label 16) is restored as a purely diamagnetic source, χ⁻ = −3.3 ppm, χ⁺ = 0 (Marques et al., 2021, Table 1). Ridani et al.'s table sets it to zero, and the `ridani-*` presets keep it that way. In the signal it is solid diamagnetic spheres in static dephasing (no water inside; Yablonskiy & Haacke, 1994), on top of whatever tissue model the voxel has, and it is refocused by the spin echo. It is part of `*_Chimap-neg.nii` and `*_Chimap.nii` (so of the field), and is also written alone as `*_desc-calcification_Chimap-neg.nii`.
- **Per-echo χ(TE)** (`chimap_echoes`; on for `meso-3t`, `wm-micro-7t` and the `spheres-3t-*` presets): `*_Chimap-echoes.nii` as defined for the spheres above, with the mesoscopic model's own intra-voxel phase. The mono-exponential presets have a linear phase, so their χ(TE) is χ at every echo and no file is written.
- The look-up tables are downloaded on first use from [qsmxt/qsm-forward-mesoscopic-luts](https://huggingface.co/datasets/qsmxt/qsm-forward-mesoscopic-luts) (pinned, SHA-256 checked) into `~/.cache/qsm-forward`. To use a local copy, set `$QSM_FORWARD_MESO_LUT_DIR` to the directory holding them.
- Each phantom writes `*_chisep.json` next to its derivatives: the configuration and the relaxivity it imposes.

### Degraded derived inputs

A χ-separation method normally reads inputs a QSM pipeline derived from the noisy signal, not the ground truth. `qsm-forward degrade BIDS --levels L1 L2 L3` (or `--degrade L1 L2 L3` with `chi-sep --preset`, or a preset's `degrade_levels`) writes, next to the ground truth, inputs with the error traits of real QSM pipelines added term by term (`qsm_forward.degrade`):

| Level | Local field | χ | R2′ |
|---|---|---|---|
| L0 | ground truth | ground truth | as shipped |
| L1 | + field-fit noise from the dataset's SNR, shaped to the measured field-step noise spectrum | + the same noise through a regularised inverse | fitted from the noisy GRE and spin echo |
| L2 | + the sub-voxel frequency of the signal model; low-\|k\| loss of background removal | magic-cone attenuation, low-\|k\| loss and smoothing of the ground truth | as L1 |
| L3 | + residual smooth background | + residual background, boundary error, mean reference; mask eroded | as L1 |

Per-echo χ (`*_Chimap-echoes`) gets each echo's own noise and, at L2+, the same transfer as χ, applied to the phantom's own χ(TE) when it has one (else χ repeated). L3 adds a smooth per-echo drift (one spatial pattern, a signed amplitude per echo set by B0·TE) calibrated so that the echo dependence matches the median of real per-echo QSMxT pipelines.

Each level is written as `*_desc-degraded<L>_{fieldmap-local,Chimap,Chimap-echoes,R2prime,mask}.nii` with `*_desc-degraded<L>_degradation.json` (every parameter, the seed, the version). All levels share one noise seed. Each parameter is the median over six QSMxT pipelines (iLSQR, TKD, NLTV, MEDI, TFI, iR2QSM) run on the `meso-3t` phantom; its range across them is in the sidecar (`CalibrationSpread`) and `qsm_forward.degrade.CALIBRATION_SPREAD`. `--set PARAM=VALUE` overrides any of them. The LUT signal models also write `*_desc-subvoxel_fieldmap.nii`: the frequency an ideal field fit measures beyond the dipole field.

The Python `generate_bids(...)` example below shows the lower-level API (a single Dr kernel, no orientation dependence); the `chi-sep` subcommand wraps `generate_dr_maps_ridani` to build the source- and orientation-dependent relaxivity described later.

```python
import qsm_forward
import numpy as np

if __name__ == "__main__":
    tissue_params = qsm_forward.TissueParams(root_dir="~/data")

    recon_params = qsm_forward.ReconParams(
        voxel_size=np.array([1.0, 1.0, 1.0]),
        session="1p0",
        peak_snr=100,
        random_seed=42,
    )

    qsm_forward.generate_bids(
        tissue_params=tissue_params,
        recon_params=recon_params,
        bids_dir="bids",
        chisep_signal=True,     # chi-sep-aware magnitude (R2 + Dr*|chi|) instead of R2*
        save_chi_pos=True,      # paramagnetic susceptibility (chi+)
        save_chi_neg=True,      # diamagnetic susceptibility (chi-)
        save_r2prime=True,      # R2' derived from chi+/chi- via the Dr kernel
        save_r2=True,           # R2 map
        save_dr_pos=True,       # paramagnetic relaxivity (Dr+)
    )
```

The same run from the command line:

```
qsm-forward head ~/data bids --session 1p0 --voxel-size 1 1 1 --peak-snr 100 \
    --chisep-signal --save-chi-pos --save-chi-neg --save-r2prime --save-r2 --save-dr-pos
```

The chi-separation maps are written under `derivatives/qsm-forward/` alongside the standard magnitude/phase MEGRE series:

```
bids/
├── sub-1
│   └── ses-1p0
│       └── anat
│           ├── sub-1_ses-1p0_echo-1_part-mag_MEGRE.nii    (+ .json)
│           ├── sub-1_ses-1p0_echo-1_part-phase_MEGRE.nii  (+ .json)
│           ├── ...
│           ├── sub-1_ses-1p0_echo-4_part-mag_MEGRE.nii    (+ .json)
│           └── sub-1_ses-1p0_echo-4_part-phase_MEGRE.nii  (+ .json)
└── derivatives
    └── qsm-forward
        └── sub-1
            └── ses-1p0
                └── anat
                    ├── sub-1_ses-1p0_Chimap.nii       # total chi
                    ├── sub-1_ses-1p0_Chimap-pos.nii   # paramagnetic chi+
                    ├── sub-1_ses-1p0_Chimap-neg.nii   # diamagnetic |chi-|
                    ├── sub-1_ses-1p0_R2prime.nii      # R2' from chi+/chi-
                    ├── sub-1_ses-1p0_R2map.nii        # R2
                    ├── sub-1_ses-1p0_Dr-pos.nii       # paramagnetic relaxivity Dr+
                    ├── sub-1_ses-1p0_dseg.nii
                    └── sub-1_ses-1p0_mask.nii
```

Representative axial slices of the ground-truth chi-separation maps: total susceptibility, the paramagnetic χ⁺ (bright in iron-rich deep grey-matter nuclei), the diamagnetic |χ⁻| (following white-matter/myelin structure), and the derived R2′:

![chi-separation maps](images/chisep_maps.png)

The corresponding chi-sep-aware MEGRE magnitude (first and last echo) and last-echo phase:

![chi-separation signal](images/chisep_signal.png)

Related options include `save_chi_pos`/`save_chi_neg`/`save_r2prime`/`save_r2`/`save_t2`/`save_dr_pos`/`save_dr_neg`, `anisotropy=True` for white-matter susceptibility anisotropy, `chisep_multicompartment=True` for a multi-compartment GRE magnitude (signal-domain source separation, e.g. DECOMPOSE), `dr`/`dr_neg` to control the susceptibility→R2′ relaxivity kernel, and `save_se=True` to also simulate a spin-echo (R2-weighted) acquisition.

## How the chi-separation model works

Susceptibility source separation splits the net susceptibility χ into a paramagnetic component χ⁺ (e.g. iron) and a diamagnetic component χ⁻ (e.g. myelin, calcium). The head phantom ships a single total-χ map, R2\*, R1, M0 and a tissue segmentation, but no source-separated maps and no R2′; qsm-forward derives them so that everything traces back to the phantom's ground-truth susceptibility rather than its R2\*.

**χ⁺/χ⁻ split.** When explicit χ⁺/χ⁻ maps are not supplied, total χ is split into paramagnetic (χ⁺ ≥ 0) and diamagnetic (χ⁻ ≤ 0) components using per-tissue reference values and the segmentation (per the attribution note above). These are the ground-truth source maps written by `save_chi_pos`/`save_chi_neg`.

**Relaxation: R2, R2\*, and R2′.** The gradient-echo magnitude decays at R2\* = R2 + R2′. R2 is the irreversible rate (spin–spin interactions, diffusion); R2′ is the reversible rate from static field inhomogeneity around susceptibility sources, and is the susceptibility-driven channel that source separation draws on. qsm-forward simulates the two **independently**: R2 comes from per-tissue literature T2 values (the phantom's R2\* map only lends realistic intra-tissue texture), while

```
R2′ = Dr · ( |χ⁺| + |χ⁻| ),    Dr = 137 Hz/ppm
```

A **single kernel** is shared by both source types: in the static-dephasing regime (Yablonskiy & Haacke, 1994) the reversible relaxation depends on the *magnitude* of the field perturbation, not its sign, so equal-strength paramagnetic and diamagnetic sources dephase spins equally. Dr = 137 Hz/ppm is the value measured by Shin et al. (2021) and is the standard χ-separation setting (`dr`).

Modelling R2 independently (rather than tying it to R2′ by a fixed ratio, R2\* ≈ κ·R2′ with κ ≈ 1.9; Dimov et al., 2022) keeps the two from being collinear, so recovering R2′ = R2\* − R2 stays a realistic problem and R2 carries its own tissue information. A split kernel (Dr⁺ ≠ Dr⁻) is biophysically defensible but not recoverable from a single χ and R2′ map, so it is left as an explicit opt-in for sensitivity studies (`dr_neg` / `--dr-neg`).

**Source- and orientation-dependent relaxivity (`chi-sep` subcommand).** The Ridani et al. (2026) phantom replaces the single kernel above with distinct paramagnetic and diamagnetic relaxivities from the static-dephasing geometry — spheres for iron, parallel cylinders for myelin — so R2′ becomes

```
R2′ = Dr⁺·|χ⁺| + Dr⁻(θ)·|χ⁻|,     Dr⁻(θ) ∝ sin²θ
```

where θ is the angle between the white-matter fibre (from the diffusion V1 eigenvector) and B0. `generate_dr_maps_ridani` builds these maps with two magnitude conventions, selected by `--dr-model`: **scaled** uses the theoretical static-dephasing values, Dr⁺ = 107.84·B0 and Dr⁻ = 133.77·sin²θ·B0 Hz/ppm, which grow with field; **fixed** (default) rescales both so Dr⁺ equals the empirical Dr = 137 Hz/ppm (Shin et al., 2021), field-independent. `--isotropic` drops the θ dependence and uses a constant white-matter Dr⁻. Field strength is handled throughout (`--B0`): at 3 T the R1 map and relaxivities are scaled to that field.

**White-matter anisotropy (`anisotropy` / not `--isotropic`).** Myelin is magnetically anisotropic, so in white matter χ⁻ itself depends on the fibre angle, χ⁻ = Δχ·cos²θ + χ₀ per tract (Δχ the susceptibility anisotropy, χ₀ the isotropic part), with a seeded R1-weighted texture (η ~ N(−0.04, 0.05), per the reference). Because a single-orientation acquisition cannot observe θ, white-matter χ⁻ is the hardest map to recover — which is exactly the error this phantom is built to quantify.

**Chi-sep-aware signal (`chisep_signal`).** This replaces the plain R2\* magnitude decay with the source-separation model, so the magnitude carries R2′ from the source magnitudes rather than a lumped R2\*:

```
S(TE) = M0 · exp( −(R2 + Dr·|χ⁺| + Dr·|χ⁻|) · TE )
```

**Multi-compartment magnitude (`chisep_multicompartment`).** Field-domain methods only need R2′ and the field, but signal-domain separators (e.g. DECOMPOSE; Chen et al., 2021) fit the multi-echo complex signal per voxel, where a mono-exponential decay carries no information to separate — and, more importantly, a scalar θ that only modulates R2′ leaves the fibre orientation unrecoverable from a single-orientation acquisition. With this flag, white matter is modelled as three water pools (myelin, axonal, extra-axonal) with orientation-dependent frequency offsets from the hollow-cylinder model (Wharton & Bowtell, 2012); the pools beat against each other, giving a non-mono-exponential magnitude whose *shape* encodes both θ and the myelin-water fraction, so a method can recover them from the GRE signal alone. Outside white matter the magnitude uses the paramagnetic/diamagnetic static-dephasing beat. The white-matter R2′ is decomposed so the mechanistic pool dephasing supplies the diamagnetic part (rather than being double-counted with the imposed Dr⁻ term), keeping the effective R2\* — and therefore the field-domain inputs — consistent with the non-multicompartment case; only the decay shape is enriched. A matched spin echo shares the same pool cores. Implies `chisep_signal`, requires a fibre-angle map, and defaults to off.

**Matched spin echo (`save_se`).** Optionally simulate a multi-echo spin-echo acquisition whose magnitude decays with R2 alone (the 180° pulse refocuses static dephasing), letting a method recover R2′ = R2\* − R2 itself as it would from real data (Stoll, 2025) instead of reading the shipped R2′ map directly.

## References

If you use qsm-forward, please cite this repository and the head phantom (Marques et al., 2021); for chi-separation features, please also cite the chi-separation phantom port (Ridani et al., 2026) and the source-separation references below as appropriate.

- **This software.** Stewart A., et al. *qsm-forward: A QSM forward model for simulating BIDS-compliant magnitude and phase MRI.* https://github.com/astewartau/qsm-forward
- **Head phantom.** Marques J.P., Meineke J., Milovic C., et al. *QSM reconstruction challenge 2.0: A realistic in silico head phantom for MRI data simulation and evaluation of susceptibility mapping procedures.* Magnetic Resonance in Medicine 2021;86(1):526–542. doi:[10.1002/mrm.28716](https://doi.org/10.1002/mrm.28716). Data: doi:[10.34973/m20r-jt17](https://doi.org/10.34973/m20r-jt17).
- **Chi-separation phantom (port basis).** Ridani D., De Leener B., Alonso-Ortiz E. *A realistic in-silico brain phantom for quantifying susceptibility anisotropy-induced error in susceptibility separation.* Magnetic Resonance in Medicine 2026. doi:[10.1002/mrm.70468](https://doi.org/10.1002/mrm.70468).
- **Chi-separation model & Dr.** Shin H.G., Lee J., Yun Y.H., et al. *χ-separation: Magnetic susceptibility source separation toward iron and myelin mapping in the brain.* NeuroImage 2021;240:118371. doi:[10.1016/j.neuroimage.2021.118371](https://doi.org/10.1016/j.neuroimage.2021.118371).
- **Static-dephasing regime (single-kernel rationale).** Yablonskiy D.A., Haacke E.M. *Theory of NMR signal behavior in magnetically inhomogeneous tissues: the static dephasing regime.* Magnetic Resonance in Medicine 1994;32(6):749–763. doi:[10.1002/mrm.1910320610](https://doi.org/10.1002/mrm.1910320610).
- **Multi-compartment / signal-domain separation (DECOMPOSE).** Chen J., et al. *Decompose quantitative susceptibility mapping (QSM) to sub-voxel diamagnetic and paramagnetic components based on gradient-echo MRI data.* NeuroImage 2021. doi:[10.1016/j.neuroimage.2021.118735](https://doi.org/10.1016/j.neuroimage.2021.118735).
- **Hollow-cylinder white-matter signal (`chisep_multicompartment`).** Wharton S., Bowtell R. *Fiber orientation-dependent white matter contrast in gradient echo MRI.* PNAS 2012;109(45):18559–18564. doi:[10.1073/pnas.1211075109](https://doi.org/10.1073/pnas.1211075109).
- **χ-sepnet relaxivity (`linear-3t-dr114`).** Kim M., et al. *χ-sepnet: Deep neural network for magnetic susceptibility source separation.* Human Brain Mapping 2025;46(4):e70136. doi:[10.1002/hbm.70136](https://doi.org/10.1002/hbm.70136).
- **κ (R2\*/R2′) relaxometric constant.** Dimov A.V., Gillen K.M., Nguyen T.D., et al. *Magnetic susceptibility source separation solely from gradient echo data: histological validation.* Tomography 2022;8(3):1544–1551. doi:[10.3390/tomography8030127](https://doi.org/10.3390/tomography8030127).
- **Spin-echo forward model (`save_se`).** Stoll P. *Development of a Deep Learning Framework for Iron and Myelin Mapping from Quantitative Susceptibility Maps.* MSc thesis, ETH Zurich, 2025.

