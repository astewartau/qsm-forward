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

The `standard` preset shifts one side of 6 structures by 0.05-0.10 ppm, up or down, and adds 6
small ellipsoids (radius 2.5-4 mm, 0.15-0.40 ppm above or below the tissue around them) in deep white matter, at
least 15 mm from the brain edge and 6 mm from the labelled regions: 12 hidden features. The structures come from
the larger nuclei of the Shi atlas (putamen, caudate, accumbens, pallidum, substantia nigra, red nucleus, four
thalamic nuclei, dentate) or, with SynthSeg labels, caudate, putamen, pallidum, thalamus, accumbens,
hippocampus, amygdala and ventral diencephalon. No two edited regions touch in the label map (no voxel among
the 26 neighbours of another's): an edit next to another one is reconstructed with part of its neighbour's
change. Of 200 random draws from the seed, the first with the most edits (up to 6) is used. SynthSeg labels
leave few gaps between deep grey structures, so on a SynthSeg head only a few sets of 6 fit (2-12 on three
MIRROR heads); the sides and values are still random. When fewer than 6 fit, extra spots keep the total at
12, so the direction test below has enough features.

The edit size follows from what the grading needs: the edit must set the direction of the left-right
difference against the head's own asymmetry, and what is left must show through a reconstruction's error
and contrast loss. Its smallest value is |a| + e / k, with a = 0.0092 ppm (95th percentile of the left-right
difference of unedited regions on warped heads), e = 0.0149 ppm (95th percentile of QSMxT iLSQR and RTS
errors on those differences; 17 runs on 7 Shi and MIRROR cases) and k = 0.39 (5th percentile of the deep grey
matter slope over 4,127 full QSM-CI pipelines): 0.047, rounded up to 0.05 ppm.

Both signs of spot get the same R2* increase (iron and calcium both raise R2*), so the magnitude shows where a
spot is but not its sign; the edited nuclei get the fitted R2* coupling above. Other presets: `regions`, `intact`
(no edits; with the same seed, the unedited twin with the same noise). `--noise-seed N` draws the noise from its
own seed (the same case with new noise: a noise replicate) and `--noise-sigma 0` makes the noiseless twin. The
task has no label map unless `--with-labels` is given. From Python:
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

`grade` also reports, as information (not part of pass/fail), what a tiered grading would use: for each
hidden feature (edited left-right difference or spot contrast) whether the measured sign matches the true one,
k of n with the one-sided binomial p of k or more by chance, and E, the NRMSE of the hidden features
(sqrt(Σ(measured − true)² / Σ true²); 0 is perfect, 1 is a map without the features), pooled and for edits
and spots separately. A feature the answer does not give counts as measured 0 with the wrong sign.

## Warped heads (on by default for cases)

Eight public heads are few: after some cases a solver could know each head's anatomy and region
values, or recognise the subject and download its COSMOS map. So `case` does not simulate the Shi
subject itself. For every seed it makes a new head from it (`qsm_forward.heads`), then applies the
edits to that head:

1. **Warp.** A random affine (rotation up to ±6° about each axis, scale 0.92-1.08 and shear up to
   ±0.03 per axis) and a smooth elastic displacement (control points every 24 mm, SD 0-2.5 mm) move
   every map of the subject together: magnitude echoes, R2*, brain mask, tissue classes, atlas
   regions and COSMOS χ. Draws that fold the anatomy (Jacobian below 0.5) or push the brain to the
   edge of the field of view are drawn again.
2. **Tissue values.** Each tissue class (white matter, cortex, CSF, cerebellar white and grey
   matter, brainstem, hippocampus and amygdala, ventral diencephalon, thalamus, accumbens, caudate,
   putamen, pallidum, red nucleus, substantia nigra and subthalamic nucleus, dentate) gets a new
   mean χ: its offset from white matter in the subject's COSMOS map, times a global contrast factor
   (0.7-1.4), a factor per group (grey matter 0.5-2.0, deep grey nuclei 0.5-1.8 plus 0.8-1.25 per
   nucleus, CSF 0.5-1.5) and a jitter per class (0.85-1.18), plus a shift of about 0.002 ppm.
   Class edges are blended over half a voxel (partial volume).
3. **Texture** inside each class, one of two:
   - `--texture marques` (default): χ follows the head's own R2*, χ = χ_class + b_class (R2* −
     median R2*_class), the model of the QSM challenge 2.0 head phantom (Marques et al. 2021). b
     was fitted per class on the 8 Shi subjects (below). Near the sinuses and ear canals R2* is
     raised by the field gradient across the voxel rather than by tissue, so the R2* term is turned
     down there (see the trust weight below).
   - `--texture chi`: the subject's own COSMOS texture (COSMOS minus its blended class means, warped
     with the head), with vessels (residuals above 4 robust SDs outside the nuclei) scaled
     separately (0.5-1.5) from the rest (0.7-1.3).
4. **R2*.** The deep grey nuclei whose χ changed get ΔR2* = slope × Δχ in the magnitude, with the
   slope of R2* against χ across the subject's nuclei.

Every draw (warp, class values, texture factors and coefficients) is in `answers/head.json`, and
none of it is printed. The unedited twin (`--augmentations intact`, same seed) has the same head.
`--no-warp` simulates the subject's own head and COSMOS χ, as before; on a head without a χ map
(a BIDS or NIfTI source) it keeps the head's anatomy and redraws the values and texture, and
`grading_spec.json` records `warped: false, values_redrawn: true`. To look at heads without
simulating them:

```bash
qsm-forward-challenge head --shi-raw shi/raw/subject1/1.mat --shi-processed shi/processed/Subject1 \
    --seed 1 --out heads/s1-1          # chi, mask, classes, regions, r2star, trust (NIfTI) + head.json
```

The notebook [`notebooks/04-warped-heads.ipynb`](../notebooks/04-warped-heads.ipynb) makes heads
with both textures and shows them next to the subject.

### Tissue classes: labels

The classes come from a label map. The Shi download has none apart from the χ atlas nuclei, so
without `--labels` white matter, cortex and CSF are split from the GRE itself (`heads.gre_classes`:
CSF is dark on the first echo or has R2* under 6 s⁻¹; the rest is split by brightness and R2*).
Against SynthSeg this gets 92-95 % of white matter, 57-65 % of cortex and 60-84 % of CSF voxels
right on the 8 subjects. A SynthSeg map of the first echo is better: run it once per subject
(`mri_synthseg --i echo1.nii.gz --o synthseg.nii.gz`, FreeSurfer 7.3 or later; resample the output
to the Shi grid) and give it with `--labels synthseg.nii.gz`. The Shi atlas nuclei are laid on top.
Other label maps work with `--label-mapping map.yaml`, a file of `label: class` lines (class names
as above: `wm`, `cortex`, `csf`, `cb_wm`, `cb_gm`, `brainstem`, `hippo_amyg`, `ventral_dc`,
`thalamus`, `accumbens`, `caudate`, `putamen`, `pallidum`, `red_nucleus`, `sn_stn`, `dentate`;
`null` leaves a label out).

### The R2* trust weight

A field gradient G across a voxel of width Δ makes the signal fall as sinc(φ/2), φ = 2π γ̄ B0 G Δ
TE (Yablonskiy 1998), which a mono-exponential fit reads as extra R2*. The gradient is measured
from the subject's own phase (the difference of the first two echoes, so no unwrapping), the extra
R2* at the last echo is estimated per axis, and the R2* term of the texture falls from full weight
at no bias to zero at 4 s⁻¹ (at 3 T; scaled with B0). On the Shi subjects this turns the R2* term
down in 6-8 % of the brain, near the sinuses, ear canals and the base of the brain.

### Texture coefficients

Fitted on the 8 Shi subjects (`heads.fit_source_texture`, pooled with `heads.pool_texture_fits`;
shipped as `qsm_forward/head_data/texture-model-shi-3T.json`): within each class, COSMOS χ against
R2* from the subject's own magnitude, Huber regression, on voxels at least 1 mm inside the class
where the trust weight is at least 0.9. The table gives the median over subjects (the range in
brackets) and the median fit quality.

| Class | b (ppm per s⁻¹) | Range over subjects | Median r | Median R² | Offset from WM (ppm): median (range) |
|---|---|---|---|---|---|
| white matter | 0.0015 | 0.0007 to 0.0020 | 0.23 | 0.05 | 0 |
| cortex | 0.0013 | 0.0010 to 0.0016 | 0.32 | 0.10 | +0.005 (+0.003 to +0.010) |
| CSF | 0.0006 | -0.0001 to 0.0010 | 0.22 | 0.05 | +0.019 (+0.013 to +0.028) |
| cerebellar white matter | 0.0015 | 0.0006 to 0.0024 | 0.34 | 0.11 | -0.006 (-0.007 to -0.002) |
| cerebellar grey matter | 0.0009 | 0.0005 to 0.0014 | 0.27 | 0.07 | -0.006 (-0.008 to -0.002) |
| brainstem | -0.0001 | -0.0003 to 0.0003 | 0.04 | 0.00 | -0.013 (-0.016 to -0.011) |
| hippocampus, amygdala | 0.0012 | 0.0006 to 0.0020 | 0.29 | 0.09 | -0.003 (-0.005 to +0.002) |
| ventral diencephalon | 0.0018 | 0.0006 to 0.0028 | 0.34 | 0.11 | -0.007 (-0.011 to -0.003) |
| thalamus | 0.0019 | 0.0011 to 0.0044 | 0.31 | 0.09 | +0.005 (-0.002 to +0.008) |
| caudate | 0.0015 | -0.0002 to 0.0024 | 0.46 | 0.20 | +0.038 (+0.033 to +0.054) |
| putamen | 0.0023 | 0.0015 to 0.0033 | 0.43 | 0.18 | +0.042 (+0.027 to +0.054) |
| pallidum | 0.0035 | 0.0025 to 0.0051 | 0.63 | 0.39 | +0.126 (+0.108 to +0.146) |
| red nucleus | 0.0004 | -0.0003 to 0.0017 | 0.20 | 0.02 | +0.073 (+0.045 to +0.084) |
| substantia nigra, subthalamic nucleus | 0.0038 | 0.0007 to 0.0064 | 0.54 | 0.28 | +0.112 (+0.100 to +0.133) |
| dentate | 0.0042 | 0.0033 to 0.0051 | 0.57 | 0.33 | +0.076 (+0.043 to +0.100) |
| brain without a class | 0.0011 | 0.0008 to 0.0013 | 0.49 | 0.24 | +0.010 (+0.008 to +0.012) |

The coefficients refer to 3 T; at another field b is divided by B0/3 T, since R2* grows about
linearly with B0 and χ does not. The class offsets are used as centres when a source head has no χ map.

R2* explains a modest part of the within-class χ variation (R² 0.05-0.4): COSMOS also holds
noise, vessels that are not in the R2* map, and texture R2* does not see. The red nucleus and
brainstem fits are flat. The slope of R2* against χ across the nuclei (used for the ΔR2* above when
the subject has no χ map) is 136 s⁻¹ per ppm at 3 T (118-155 over the subjects).

The same functions fit a model on any other data with χ and R2* (and R1, which adds an R1 term):

```python
from qsm_forward import heads
fits = [heads.fit_source_texture(heads.load_nifti_head(...)) for ...]
model = heads.pool_texture_fits(fits, "my-model")      # then generate_head(..., texture_model=model)
```

### Other source heads

Any multi-echo GRE head can be a source, with or without a χ map. From the command line, a BIDS
multi-echo GRE (`*_echo-N_part-{mag,phase}_MEGRE` with sidecars) and a label map on its grid:

```bash
qsmxt segment bids/sub-01/anat/sub-01_echo-1_part-mag_MEGRE.nii.gz -o synthseg.nii.gz   # SynthSeg
qsm-forward-challenge case --bids bids --bids-subject 01 --labels synthseg.nii.gz --out cases/c001
```

(`--bids-session`, `--bids-acq`, `--bids-run` pick one run; `--magnitude`, `--phase` and
`--source-TEs` take NIfTI files instead.) From Python:

```python
from qsm_forward import cases, heads
src = heads.load_nifti_head("mag4d.nii.gz", TEs=[0.0045, 0.0105, 0.0165, 0.0225, 0.0285], B0=3,
                            labels="synthseg.nii.gz", phase="phase4d.nii.gz")
# or heads.load_bids_head("bids", "01", "synthseg.nii.gz")
cases.make_case("cases/c001", source_head=src)              # marques texture; edits on SynthSeg regions
```

| Input | Needed? | What it is used for |
|---|---|---|
| multi-echo magnitude (≥ 2 echoes) and echo times, B0 | required | R2* for the texture, the head model outside the brain, M0 |
| label map + mapping (SynthSeg built in) | required (Shi: optional, falls back to `gre_classes`) | tissue classes; with SynthSeg also the regions cases edit and grade (caudate, putamen, pallidum, thalamus, accumbens, hippocampus, amygdala, ventral diencephalon; left and right) |
| brain mask | optional (default: the outline of the label map) | where the truth is defined. A mask larger than the label map leaves unlabelled voxels (16-21 % of an HD-BET mask on MIRROR heads), which get no anatomical χ |
| multi-echo phase, or an unwrapped total field map (ppm) | strongly advised | the trust weight; without it the R2* raised near the sinuses becomes χ texture there. Scanner integer phase is scaled to radians automatically |
| R1 map (s⁻¹) | optional | an R1 term, when the texture model has R1 coefficients (fit one with `fit_source_texture` on data with χ, R2* and R1; the shipped model has none) |
| χ map (ppm) | optional | class offsets from the head itself (without it: the Shi medians), `--texture chi`, and fitting texture coefficients |
| region map with names | optional | regions to edit and grade, other than the SynthSeg ones |

Example: the MIRROR multi-echo GRE scans (OpenNeuro ds008825, CC0; 25 heads, 3 T, 5 echoes, 1 mm)
have magnitude and phase but no χ map. Run SynthSeg on the first echo (on the GRE grid) and use
`case --bids`. Cases from these heads use the `marques` texture and the Shi class offsets as
centres; `--texture chi` needs a χ map.

### Caveats

- **The `marques` texture has a style.** All heads made this way share one generator, one set of
  coefficients and one blending. In a QSM quality-control pilot (qsm-qc, 30 Nov 2026), a model
  trained on truths built with the challenge 2.0 recipe on 25 GRE heads learned that recipe: it
  did much better on the challenge 2.0 head and no better on real COSMOS heads from another lab.
  A benchmark of only `marques` heads tests a narrow kind of texture. Include `--texture chi` cases
  (in vivo texture), and some `--no-warp` cases.
- **White matter R2* depends on fibre orientation to B0;** χ much less so in COSMOS, which averages
  orientations. The linear model carries that orientation pattern from R2* into χ, and the fit
  cannot separate it.
- The head keeps the subject's field of view and voxel grid; the warp moves it within the grid.
  Anatomy outside the brain (skull, sinuses) is warped from the subject's magnitude, so the
  background field comes from a warped real head.
- `gre_classes` without a label map is coarse (cortex and white matter mix where their R2* and
  brightness overlap). The class values then blend across the true boundaries.
- Veins in `marques` heads are as visible as R2* makes them: they are weaker than in COSMOS, where
  they stand out more.

The tolerances of `grade` were checked again on warped heads: three cases (Shi subjects 1 and 6 with
the `marques` texture, subject 3 with `chi`), each reconstructed with QSMxT 12.0.0 iLSQR and RTS
(defaults otherwise), plus the iLSQR run of notebook 03. All 7 runs passed all 11 checks: slopes
0.75-0.91, focal ratios 0.85-1.03, edited left-right errors up to 0.036 ppm, at most 87 % of the
allowed error. The tolerances are unchanged.

## What could still let a solver cheat

| Risk | What the generator does | What is left |
|---|---|---|
| Sidecars or file names reveal the simulation or the edits | Sidecars keep only `EchoTime`, `MagneticFieldStrength`, `EchoNumber`, `RepetitionTime`, `FlipAngle` and `ImageType`. Files have neutral BIDS names (`sub-01`). The dataset name is "QSM task". Nothing names qsm-forward, the source subject or the values. | NIfTI headers are plain (1 mm, centred affine) |
| Literature values, or assuming left = right | Grading uses differences, edited contrasts are deliberately asymmetric, and random draws per seed make the values unknowable in advance | A solver that guesses symmetry still passes the unedited contrasts, so grade the edited ones |
| A fixed edit pattern learnt across tasks | `{uniform: …}` values change with the seed | Vary the regions edited across tasks |
| The run log | `case` and `make` print progress and the output folders only, never the edits, signs or seed | |
| The seed | The default seed is a random 128 bits, written to the answers only | A short seed you choose can be found from the noise in the task images; keep it secret |
| The source data are public: a solver could recognise the Shi subject, download its COSMOS map and read off the unedited values | Cases are built on warped heads (default): new geometry, class values and texture per seed, so the public maps neither align with the task nor give its values. With `--no-warp`, the task magnitude matches the public raw magnitude closely; edited regions still differ from the public map by a seed-dependent amount | With `--no-warp`, a solver with internet access, this simulator and the public data could simulate the unedited head and fit the region offsets to the phase difference. Warped heads make that a registration and many-parameter problem, not a small linear fit. **Run solvers without internet access**, and keep the answers out of their reach |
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
