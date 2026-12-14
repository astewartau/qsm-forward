# QSM challenge datasets

`qsm-forward-challenge` makes QSM tasks with answers you can check. Each task is a simulated
multi-echo gradient-echo scan (magnitude and phase NIfTI files with BIDS sidecars, like a real
scan). Its susceptibility (χ) truth comes from a real head, with some regions deliberately changed.
For example, the left globus pallidus can be made 0.06 ppm higher than the right, or a nucleus can
be given a random value. Literature values and left-right symmetry cannot give these answers. The
solver has to reconstruct a QSM map from the data and measure it.

The answers go in a separate folder, so you can hand over the task folder on its own.

## 1. Install

You need Python 3.10 or later and about 8 GB of free memory.

```bash
python -m venv qsmf
source qsmf/bin/activate
pip install "git+https://github.com/astewartau/qsm-forward"
qsm-forward-challenge --help
```

## 2. Download the source data (Shi et al. 2022)

The χ truth comes from the Shi et al. 2022 multi-orientation dataset: 8 healthy adults at 3 T,
1 mm, 6 echoes, each with a COSMOS map and a χ atlas of deep grey matter nuclei. Download it
yourself from OSF. These data are not shipped with qsm-forward.

Each subject needs:

| What | OSF project | File(s) | Size |
|---|---|---|---|
| Raw data, head orientation 1 | [y6rc3](https://osf.io/y6rc3/) | `subjectN/1.mat` | about 280 MB |
| Processed maps | [yfms7](https://osf.io/yfms7/) | `train_data/SubjectN/` (subjects 1-5) or `test_data/SubjectN/` (6-8): `cosmos1.nii.gz`, `mask1.nii.gz`, `atlas_modified_1.nii.gz` | about 40 MB |

Only orientation 1 (`1.mat`) is needed. It is the only orientation that matches the COSMOS map
without registration.

The easiest way is to let qsm-forward fetch one subject:

```bash
qsm-forward-challenge download-shi 1 --out shi        # about 330 MB
```

This writes `shi/raw/subject1/1.mat` and `shi/processed/Subject1/` (the three files above, without
the `train_data`/`test_data` level), and prints the two paths to use. Every example here uses this
layout. If you download by hand, put the files in the same places. The raw file and the processed
folder must be the same subject: `subject2/1.mat` with `Subject1` is refused.

The data are public on OSF and may be reused; cite Shi Y, Feng R, Li Z, Zhuang J, Zhang Y, Wei H.
Towards in vivo ground truth susceptibility for single-orientation deep learning QSM: A
multi-orientation gradient-echo MRI dataset. *NeuroImage* 261:119522, 2022
(doi:10.1016/j.neuroimage.2022.119522). The OSF projects carry no licence field; the article is
published under CC BY-NC-ND 4.0, so use the data and tasks made from them for non-commercial,
academic work.

## 3. Make a task

```bash
qsm-forward-challenge values -o my-values.yaml        # the default edits; see section 4 to change them
qsm-forward-challenge make \
    --shi-raw shi/raw/subject1/1.mat \
    --shi-processed shi/processed/Subject1 \
    --values my-values.yaml --out tasks/s1
```

Without `--values`, `make` simulates the head with no edits. If `tasks/s1` already holds an earlier
run, files this run does not write stay (with a warning); add `--overwrite` to remove them first.

This writes:

```
tasks/s1/
  task/        give this to the solver
    dataset_description.json
    sub-01/anat/sub-01_echo-{1..6}_part-{mag,phase}_MEGRE.nii.gz (+ .json sidecars)
    derivatives/regions/...   only with --with-labels: the region label map (+ .tsv of names)
  answers/     keep this
    answer_key.csv, answer_key.json   true region means and left-right differences
    chi.nii.gz, mask.nii.gz, regions.nii.gz, regions.tsv, local_field.nii.gz
    values_used.yaml                  the edits applied, after random draws
    generation.json                   every setting, the seed and file checksums
```

A run takes about 5 minutes and uses about 3.5 GB of memory (measured on one Shi subject with 2 CPU
threads). The same inputs, values file and `--seed` always give byte-identical task files and answers.
Without `--seed`, a random 128-bit seed is drawn and written to `answers/generation.json` only.
**Keep seeds secret:** a short seed (such as 7) can be found by matching the noise in the air of the
task images against the generator, and the edits follow from it.

By default, the simulation matches the source scan and the qsm-qc phantoms: 3 T, B0 along the
z axis, the six Shi echo times (7.7-38.2 ms) and 1 mm voxels. It simulates on a 0.67 mm grid and
reduces to 1 mm in k-space, so the data are not simulated on the truth's own grid. Noise is
calibrated on that subject's real data. To change these settings, use `--TEs` (s), `--B0` (T),
`--voxel-size` (mm), `--noise-sigma` (0 for no noise) or `--upsample`.

By default the task folder holds only what a scanner gives: magnitude, phase and sidecars. Add
`--with-labels` to include the region label map, so every solver measures the same regions and the
grade tests only the QSM. Grading a χ map (`grade --chi-map`) works either way.

Edited regions also get the R2* change their χ change implies, since iron raises both: ΔR2* = slope ×
Δχ, with the slope fitted on the source subject across the atlas regions' means (Theil-Sen; 88-127
s⁻¹/ppm on the 8 Shi subjects at 3 T, r 0.88-0.96) and scaled linearly to the simulated field
strength. The slope and fit are written to the answers. This is an approximation: the real relation
differs between nuclei (myelin, calcium), with field strength and with orientation.
`--no-r2star-coupling` keeps the source R2*.

## 4. Edit the region values

Write the default values file and edit it:

```bash
qsm-forward-challenge values -o my-values.yaml
```

It has one line per region, with left and right listed separately. The regions are the 30 nuclei
of the Shi χ atlas: putamen, caudate, accumbens, ventral pallidum, globus pallidus, substantia
nigra, red nucleus, subthalamic nucleus, habenula, thalamic nuclei, pulvinar and dentate.

```yaml
regions:
  GP_L:   {action: keep, reference_ppm: 0.1254, range_ppm: [0.1057, 0.1426]}  # globus pallidus, left
```

Set `action` (and `value`) to one of these:

| action | effect |
|---|---|
| `keep` | the subject's own χ (default) |
| `set` | the region's mean becomes `value` (ppm) |
| `offset` | `value` (ppm) is added to every voxel of the region |
| `scale` | the region's χ is multiplied by `value` |
| `reference` | the region's mean becomes `reference_ppm` |

`value` can be a number or a random draw from the run's seed: `{uniform: [lo, hi]}` or
`{normal: [mean, sd]}`. Add `sign: random` to flip the drawn value's sign half the time. For
example, `{uniform: [0.03, 0.08], sign: random}` is a change of 0.03-0.08 ppm, up or down. With random values, each seed gives a different task, and the drawn values
are recorded in `answers/values_used.yaml`.

Edits keep the region's own texture: `set` and `offset` shift every voxel by the same amount. The
change blends into the unlabelled tissue around the region over about 1.5 mm (`--halo-mm`).
Neighbouring atlas regions are not changed.

A file can list only the regions it changes on top of the default file. For example,
`qsm-forward-challenge values --example shi-example-asymmetry` prints this file:

```yaml
base: shi-default
regions:
  GP_L:  {action: offset, value: 0.06}                      # left pallidum +0.06 ppm (right kept)
  CN_R:  {action: offset, value: {uniform: [0.03, 0.06], sign: random}}  # right caudate: 0.03-0.06 ppm up or down
  RN_L:  {action: offset, value: {uniform: [0.04, 0.08], sign: random}}  # left red nucleus: 0.04-0.08 ppm up or down
```

**Reference values.** `reference_ppm` is the region's mean χ over the 8 Shi subjects' COSMOS
maps, with 0 set to the median over the brain mask. `range_ppm` is the range over the 8 subjects.
Literature values depend on the reference region (CSF, white matter or whole brain), age and
method. If you prefer literature values, replace these numbers and use `action: reference`.

## 5. Ask the solver

Give the solver the task folder and a prompt such as:

> This folder is a BIDS dataset of a multi-echo gradient-echo scan of one head
> (`sub-01/anat`, magnitude and phase per echo, echo times in the JSON sidecars). Compute a
> quantitative susceptibility map in ppm on the input grid and save it as `chi.nii.gz`.

Grade the map with `grade --chi-map` (section "Hidden-truth cases"). With `--with-labels` you can
also ask for the mean susceptibility of every region in
`derivatives/regions/sub-01/anat/sub-01_desc-regions_dseg.nii.gz` (names in the `.tsv`) as a CSV
with columns `region,chi_ppm`, graded as below.

## 6. Grade

```bash
qsm-forward-challenge grade tasks/s1/answers submission.csv
```

`submission.csv` has the columns `region,chi_ppm` (one row per region, with names as in the
`.tsv`). The grade does not depend on the χ reference:

- **Left-right differences** (`GP_L − GP_R`, …): each passes if its error is within
  `--tolerance` (default 0.015 ppm) plus `--relative-tolerance` (default 0.40) times the true
  difference. These are the same defaults as `grade --chi-map`, calibrated on QSMxT runs (see the
  hidden-truth section); the flags apply to both. The relative part allows for the 10-35 % contrast loss of typical QSM pipelines. The edited ones are the ones that matter. A solver that assumes symmetry or copies
  literature values gets them wrong. `edited contrasts passed: 1/1` is the headline. A contrast
  with a missing or non-numeric side fails, and `coverage` reports the fraction of regions given.
- **Region means after removing the overall offset**: the mean over the graded regions is
  subtracted from both the submission and the truth, then MAE, RMSE and Pearson r are reported.
  This rewards getting the differences between nuclei right, not the choice of reference.

`--json` prints everything, including per-region errors. The true region means are the mean of the
partial-volume truth over the region's voxels on the task grid.

For robust results:
- make several tasks from different subjects and seeds;
- use random values for the edits, so no fixed pattern repeats;
- include edits of either sign and on either side;
- make every edit at least about 0.04 ppm, as an `offset` with `sign: random` rather than a `set`
  to a random value. A `set` value can land close to the other side's value, and a solver that
  assumes left = right then passes that contrast by luck.

**Example** (Shi subject 1, the asymmetry example file, seed 7, graded with the earlier defaults of
0.01 ppm + 35 %):

| Submission | Edited contrasts passed | All contrasts | Offset-free MAE | r |
|---|---|---|---|---|
| QSMxT defaults, BET mask (iLSQR), region means of its χ map | 3/3 | 14/15 (subthalamic nucleus, 118 voxels, off by 0.013 ppm) | 0.013 ppm | 0.98 |
| The default file's `reference_ppm` values (a literature-style guess) | 0/3 | 12/15 | | |

## Hidden-truth cases (random edits, map grading)

`qsm-forward-challenge case` makes a task whose edits are all drawn from a seed, for benchmarks with many cases:

```bash
qsm-forward-challenge download-shi 1 --out shi        # about 330 MB from OSF
qsm-forward-challenge case --shi-raw shi/raw/subject1/1.mat --shi-processed shi/processed/Subject1 --out cases/c001
qsm-forward-challenge grade cases/c001/answers --chi-map solver_chi.nii.gz
```

`case` refuses an `--out` folder that already holds a case; add `--overwrite` to replace it. The
notebook [`notebooks/03-hidden-truth-case.ipynb`](../notebooks/03-hidden-truth-case.ipynb) runs these
steps from Python, reconstructs the task with QSMxT and grades it.

The `standard` preset shifts one side of 6 of the 11 larger nuclei by 0.04-0.10 ppm, up or down, and adds 4
small ellipsoids (radius 2.5-4 mm, 0.15-0.40 ppm above or below the tissue around them) in deep white matter, at
least 15 mm from the brain edge and 6 mm from the nuclei. Both signs of spot get the same R2* increase (iron and
calcium both raise R2*), so the magnitude shows where a spot is but not its sign; the edited nuclei get the
fitted R2* coupling above. Other presets: `regions`, `intact` (no edits; with the same seed, the unedited twin
with the same noise). The task has no label map unless `--with-labels` is given. From Python:
`qsm_forward.cases.make_case(out, seed=None, augmentations=..., shi_raw=..., shi_processed=...)`.

**Keep the seed secret.** A short seed can be recovered by matching the noise in the air of the task images,
and the edits follow from it. Without `--seed`, a random 128-bit seed is used and written to the answers only.
`case` and `make` print only progress and the two output folders; the edits, focal sources and seed are
in the answer folder (`values_used.yaml`, `generation.json`), so a saved run log is safe to share with a solver.

`grade --chi-map` measures the regions in the solver's χ map with the answer labels and checks, without
depending on the χ reference: each edited left-right difference (within 0.015 ppm + 40 % of the true
difference; `--tolerance` and `--relative-tolerance` change this), each spot's contrast against the tissue 1-3 mm around it (right sign, 0.6-1.4 times the true
value) and the slope of the demeaned region means against the truth (0.6-1.25, which catches maps on the
wrong scale). A missing region fails. QSMxT 12.0.0 with iLSQR, RTS, TV, MEDI or NeXtQSM (defaults
otherwise; 21 runs on 5 cases from Shi subjects 1, 3 and 6) passed every check: edited left-right errors up to
0.044 ppm, focal ratios 0.70-1.08, slopes 0.74-0.96. The slope band also agrees with QSM-CI's deep grey matter
linearity on its own simulated head (47 of 50 dipole inversions within |1 − slope| ≤ 0.4). The public COSMOS
map, the reference values and maps on the wrong scale or sign passed at most 3 of 9-11 checks. MEDI in
QSMxT needs evenly spaced echoes, which the Shi protocol does not have: use `--TEs` with even spacing to
make cases MEDI can run on.

## What could still let a solver cheat

| Risk | What the generator does | What is left |
|---|---|---|
| Sidecars or file names reveal the simulation or the edits | Sidecars keep only `EchoTime`, `MagneticFieldStrength`, `EchoNumber`, `RepetitionTime`, `FlipAngle` and `ImageType`. Files have neutral BIDS names (`sub-01`). The dataset name is "QSM task". Nothing names qsm-forward, the source subject or the values. | NIfTI headers are plain (1 mm, centred affine) |
| Literature values, or assuming left = right | Grading uses differences, edited contrasts are deliberately asymmetric, and random draws per seed make the values unknowable in advance | A solver that guesses symmetry still passes the unedited contrasts, so grade the edited ones |
| A fixed edit pattern learnt across tasks | `{uniform: …}` values change with the seed | Vary the regions edited across tasks |
| The run log | `case` and `make` print progress and the output folders only, never the edits, signs or seed | |
| The seed | The default seed is a random 128 bits, written to the answers only | A short seed you choose can be found from the noise in the task images; keep it secret |
| The source data are public: a solver could recognise the Shi subject (the task magnitude matches the public raw magnitude closely), download its COSMOS map and read off the unedited values | Edited regions differ from the public map by a seed-dependent amount, so the public map fails the graded checks | A solver with internet access, this simulator and the public data could simulate the unedited head and fit the ~30 region offsets to the phase difference, a small linear fit that needs no QSM. **Run solvers without internet access**, and keep the answers out of their reach |
| Magnitude or R2* gives away χ changes | Edited nuclei get the R2* change their χ change implies, with a slope fitted on the subject | The fitted slope is one number for all nuclei, so an expert comparing R2* and χ nucleus by nucleus could notice small inconsistencies |
| The region label file reveals the edited regions | Not in the task by default; with `--with-labels` it lists every region, edited or not | — |

## Limits of the simulation

The truth is a COSMOS map, which has no white-matter anisotropy, so the data contain no
anisotropic phase. The head outside the brain is modelled from the magnitude: soft tissue, air
and bone, with no fat. The noise is white. Real noise is spatially correlated. Reconstructions
of these data tend to be slightly smoother than those of real scans. For the details, see
`qsm_forward/phantoms.py`.

## Other inputs

Any χ map with its multi-echo magnitude, brain mask and label map works:

```bash
qsm-forward-challenge make --chi chi.nii.gz --magnitude mag4d.nii.gz --mask mask.nii.gz \
    --regions labels.nii.gz --region-names names.tsv --source-TEs 0.004 0.012 0.020 0.028 \
    --source-B0 3 --source-TR 0.035 --source-flip-angle 15 --values values.yaml --seed 1 --out task1
```

`names.tsv` has the columns `index`, `name` and `description`. Name bilateral regions with `_L`
and `_R` so left-right differences are graded. B0 is assumed to lie along the image's third axis.
