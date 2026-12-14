"""Unit checks, output-folder handling, friendly errors, help text and the 3 T head maps."""
import argparse
import glob
import json
import os

import nibabel as nib
import numpy as np
import pytest

import qsm_forward
from qsm_forward import cases, challenge, main as cli
from qsm_forward.checks import InputError, check_acquisition, recording_files


# ---------------------------------------------------------------------------------------------
# unit and range checks

@pytest.mark.parametrize("kw, words", [
    (dict(TEs=[4, 12, 20]), "milliseconds"),
    (dict(TEs=[0.02, 0.01]), "increase"),
    (dict(TEs=[0.01, 0.01]), "increase"),
    (dict(TEs=[-0.004, 0.01]), "positive"),
    (dict(TR=35), "milliseconds"),
    (dict(TEs=[0.004, 0.04], TR=0.03), "shorter than the last echo"),
    (dict(B0=3000), "Did you mean 3 T"),
    (dict(B0=25), "tesla"),
    (dict(B0=0), "positive"),
    (dict(voxel_size=[1, 1, 20]), "mm"),
    (dict(voxel_size=[1, 0, 1]), "positive"),
    (dict(flip_angle=270), "degrees"),
    (dict(B0_dir=[0, 0, 0]), "not all zero"),
    (dict(peak_snr=0), "peak SNR"),
])
def test_check_acquisition_rejects(kw, words):
    with pytest.raises(InputError, match=words):
        check_acquisition(**kw)


def test_check_acquisition_accepts_normal_protocols():
    check_acquisition(TEs=[0.004, 0.012, 0.02, 0.028], TR=0.05, B0=7, voxel_size=[1, 1, 1], flip_angle=15,
                      B0_dir=[0, 0, 2], peak_snr=np.inf)
    check_acquisition(TEs=0.02, B0=11.7, voxel_size=[0.5, 0.5, 3])        # one echo, 2D multi-slice
    assert issubclass(InputError, ValueError)                              # old except ValueError still works


def test_cli_wrong_units_exit_cleanly(tmp_path, capsys):
    out = tmp_path / "bids"
    assert cli.main(["simple", str(out), "--TEs", "4", "12", "20"]) == 2
    err = capsys.readouterr().err
    assert "milliseconds" in err and "0.004, 0.012, 0.02" in err and "Traceback" not in err
    assert not out.exists()                                                 # checked before anything is written
    assert cli.main(["simple", str(out), "--B0", "3000"]) == 2
    assert challenge.main(["case", "--shi-raw", "x.mat", "--shi-processed", "y", "--out", str(tmp_path / "c"),
                           "--TEs", "4", "12"]) == 2
    assert "milliseconds" in capsys.readouterr().err


def test_generate_bids_checks_python_inputs(tmp_path):
    tp = qsm_forward.TissueParams(chi=np.zeros((8, 8, 8), np.float32))
    with pytest.raises(InputError, match="milliseconds"):
        qsm_forward.generate_bids(tp, qsm_forward.ReconParams(TEs=np.array([4.0, 12.0])), str(tmp_path / "b"))


# ---------------------------------------------------------------------------------------------
# reruns into an existing folder

def _simple(out, *extra):
    return cli.main(["simple", str(out), "--resolution", "24", "24", "24", "--random-seed", "1", *extra])


def test_rerun_warns_and_overwrite_removes_old_echoes(tmp_path, capsys):
    out = tmp_path / "bids"
    assert _simple(out) == 0
    assert _simple(out, "--subject", "2") == 0               # another subject in the same folder
    assert len(glob.glob(str(out / "sub-1" / "anat" / "*echo-4*"))) == 4
    capsys.readouterr()
    assert _simple(out, "--TEs", "0.004") == 0                # rerun, one echo, no --overwrite
    log = capsys.readouterr().out
    assert "WARNING" in log and "--overwrite" in log
    assert glob.glob(str(out / "sub-1" / "anat" / "*echo-4*"))           # old echoes kept (previous behaviour)
    assert _simple(out, "--TEs", "0.004", "--overwrite") == 0
    files = sorted(os.listdir(out / "sub-1" / "anat"))
    assert not [f for f in files if "echo-" in f]
    assert glob.glob(str(out / "derivatives" / "qsm-forward" / "sub-1" / "anat" / "sub-1_Chimap.nii"))
    assert len(glob.glob(str(out / "sub-2" / "anat" / "*echo-4*"))) == 4  # other subjects untouched
    assert "Wrote" in capsys.readouterr().out


def test_recording_files_keeps_other_runs_apart(tmp_path):
    anat = tmp_path / "sub-1" / "anat"
    anat.mkdir(parents=True)
    for f in ("sub-1_echo-1_part-mag_MEGRE.nii", "sub-1_run-2_echo-1_part-mag_MEGRE.nii",
              "sub-1_acq-x_echo-1_part-mag_MEGRE.nii"):
        (anat / f).write_text("")
    (tmp_path / "sub-10" / "anat").mkdir(parents=True)
    (tmp_path / "sub-10" / "anat" / "sub-10_echo-1_part-mag_MEGRE.nii").write_text("")
    names = lambda **k: [os.path.basename(f) for f in recording_files(str(tmp_path), "1", **k)]
    assert names() == ["sub-1_echo-1_part-mag_MEGRE.nii"]
    assert names(run="2") == ["sub-1_run-2_echo-1_part-mag_MEGRE.nii"]
    assert names(acq="x") == ["sub-1_acq-x_echo-1_part-mag_MEGRE.nii"]
    (anat / "sub-1_T1w.nii").write_text("")
    assert names(suffix="T1w") == ["sub-1_T1w.nii"]               # a T1w and a MEGRE are different recordings
    assert names(suffix="MEGRE") == ["sub-1_echo-1_part-mag_MEGRE.nii"]


def test_shim_field_key_spelled_right_and_old_key_kept(tmp_path):
    out = tmp_path / "bids"
    assert _simple(out, "--TEs", "0.004", "0.012") == 0
    side = json.load(open(glob.glob(str(out / "sub-1" / "anat" / "*echo-1_part-mag*.json"))[0]))
    assert side["ShimField"] is True and side["ShimmField"] is True


# ---------------------------------------------------------------------------------------------
# the 2019 head phantom at 3 T: CLI and Python

def _fake_head(root, n=16):
    aff = np.eye(4)
    rng = np.random.default_rng(0)
    seg = np.zeros((n, n, n), np.int16)
    seg[3:-3, 3:-3, 3:-3] = 2
    files = {"chimodel/ChiModelMIX.nii": rng.normal(0, 0.02, seg.shape).astype(np.float32) * (seg > 0),
             "maps/M0.nii.gz": np.full(seg.shape, 1.0, np.float32) * (seg > 0),
             "maps/R1.nii.gz": np.full(seg.shape, 1.0, np.float32),
             "maps/R2star.nii.gz": np.full(seg.shape, 40.0, np.float32),
             "masks/BrainMask.nii.gz": (seg > 0).astype(np.uint8),
             "masks/SegmentedModel.nii.gz": seg}
    for rel, a in files.items():
        os.makedirs(os.path.join(root, os.path.dirname(rel)), exist_ok=True)
        nib.save(nib.Nifti1Image(a, aff), os.path.join(root, rel))
    return str(root)


def test_python_head_at_3t_warns_about_7t_maps(tmp_path, capsys):
    data = _fake_head(tmp_path / "data")
    rp = lambda: qsm_forward.ReconParams(B0=3, TEs=np.array([0.004, 0.012]), random_seed=1)
    qsm_forward.generate_bids(qsm_forward.TissueParams(data), rp(), str(tmp_path / "a"))
    out = capsys.readouterr().out
    assert "WARNING: the head phantom's R1 and R2* maps are 7 T" in out and "maps_B0=7" in out
    qsm_forward.generate_bids(qsm_forward.TissueParams(data, maps_B0=7), rp(), str(tmp_path / "b"))
    out = capsys.readouterr().out
    assert "Scaling R1 and R2* maps from 7T to 3T" in out and "WARNING" not in out
    # the CLI sets maps_B0=7 itself, so the CLI head equals the Python head with maps_B0=7
    assert cli.main(["head", data, str(tmp_path / "c"), "--B0", "3", "--TEs", "0.004", "0.012",
                     "--random-seed", "1"]) == 0
    assert "Scaling R1 and R2* maps" in capsys.readouterr().out
    mag = lambda d: np.asarray(nib.load(glob.glob(str(tmp_path / d / "sub-1" / "anat" / "*echo-2_part-mag*.nii"))[0]).dataobj)
    assert np.allclose(mag("b"), mag("c")) and not np.allclose(mag("a"), mag("b"))
    # at 7 T, or with maps from elsewhere, nothing to warn about
    qsm_forward.generate_bids(qsm_forward.TissueParams(data), qsm_forward.ReconParams(B0=7, random_seed=1),
                              str(tmp_path / "d"))
    assert "WARNING" not in capsys.readouterr().out


def test_missing_head_data_is_one_line(tmp_path, capsys):
    assert cli.main(["head", str(tmp_path / "nope"), str(tmp_path / "out")]) == 2
    err = capsys.readouterr().err
    assert "does not exist" in err and "10.34973/m20r-jt17" in err and "Traceback" not in err
    (tmp_path / "partial").mkdir()
    assert cli.main(["head", str(tmp_path / "partial"), str(tmp_path / "out")]) == 2
    assert "ChiModelMIX" in capsys.readouterr().err
    with pytest.raises(InputError, match="head phantom folder"):
        qsm_forward.TissueParams(str(tmp_path / "partial"))


def test_degrade_needs_a_chisep_phantom(tmp_path, capsys):
    out = tmp_path / "bids"
    assert _simple(out, "--TEs", "0.004") == 0
    capsys.readouterr()
    assert cli.main(["degrade", str(out)]) == 2
    assert "degrade needs a chi-sep phantom" in capsys.readouterr().err


# ---------------------------------------------------------------------------------------------
# Shi subjects, answers, presets

def _fake_shi(root, raw_subject, proc_subject):
    raw = root / "raw" / f"subject{raw_subject}" / "1.mat"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text("")
    proc = root / "processed" / f"Subject{proc_subject}"
    proc.mkdir(parents=True, exist_ok=True)
    for f in ("cosmos1.nii.gz", "mask1.nii.gz", "atlas_modified_1.nii.gz"):
        (proc / f).write_text("")
    return str(raw), str(proc)


def test_mismatched_shi_subjects_are_rejected(tmp_path, capsys):
    raw, proc = _fake_shi(tmp_path, 1, 2)
    with pytest.raises(InputError, match="subject 1 .* subject 2"):
        challenge.load_shi_subject(raw, proc)
    challenge.check_shi_paths(*_fake_shi(tmp_path / "ok", 3, 3))
    assert challenge.main(["case", "--shi-raw", raw, "--shi-processed", proc, "--out", str(tmp_path / "c")]) == 2
    assert "same subject" in capsys.readouterr().err
    with pytest.raises(InputError, match="download-shi"):
        challenge.check_shi_paths(str(tmp_path / "missing.mat"), proc)
    with pytest.raises(InputError, match="cosmos1"):
        challenge.check_shi_paths(raw, str(tmp_path))


def test_unknown_preset_and_missing_answers_are_one_line(tmp_path, capsys):
    assert challenge.main(["case", "--shi-raw", "x.mat", "--shi-processed", "y", "--out", str(tmp_path / "c"),
                           "--augmentations", "strong"]) == 2
    err = capsys.readouterr().err
    assert "neither a preset" in err and "standard" in err
    assert challenge.main(["grade", str(tmp_path), "--chi-map", "map.nii.gz"]) == 2
    assert "not an answer folder" in capsys.readouterr().err
    assert challenge.main(["grade", str(tmp_path)]) == 2
    assert "give a submission CSV or --chi-map" in capsys.readouterr().err


def test_one_set_of_default_tolerances():
    import inspect
    sig = inspect.signature(challenge.grade).parameters
    assert sig["tolerance_ppm"].default == cases.DEFAULT_TOLERANCES["contrast_abs_ppm"] == 0.015
    assert sig["relative_tolerance"].default == cases.DEFAULT_TOLERANCES["contrast_rel"] == 0.40
    g = challenge._parser().parse_args(["grade", "answers", "--chi-map", "m.nii"])
    assert (g.tolerance, g.relative_tolerance) == (0.015, 0.40)


# ---------------------------------------------------------------------------------------------
# help, version, package

def _subparsers(ap):
    yield ap
    for a in ap._actions:
        if isinstance(a, argparse._SubParsersAction):
            for p in a.choices.values():
                yield p


@pytest.mark.parametrize("ap", [cli.build_parser(), challenge._parser()], ids=["qsm-forward", "qsm-forward-challenge"])
def test_every_flag_has_help_and_shows_its_default(ap):
    for p in _subparsers(ap):
        fmt = p._get_formatter()
        for a in p._actions:
            if isinstance(a, (argparse._HelpAction, argparse._VersionAction, argparse._SubParsersAction)):
                continue
            assert a.help, f"{p.prog} {a.option_strings or a.dest}: no help"
            if a.option_strings and a.default not in (None, False, argparse.SUPPRESS):
                shown = fmt._get_help_string(a) % {"default": a.default}
                assert "default" in shown.lower(), f"{p.prog} {a.option_strings}: default not shown"


@pytest.mark.parametrize("entry", [cli.main, challenge.main])
def test_version(entry, capsys):
    with pytest.raises(SystemExit) as e:
        entry(["--version"])
    assert e.value.code == 0 and "qsm-forward" in capsys.readouterr().out


def test_cases_module_is_imported_with_the_package():
    import subprocess
    import sys
    code = "import qsm_forward; assert qsm_forward.cases.make_case and 'Where to start' in qsm_forward.__doc__"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_notebooks_are_valid_python():
    """Each notebook parses and every code cell compiles (IPython magics aside)."""
    root = os.path.join(os.path.dirname(__file__), "..", "notebooks")
    names = sorted(f for f in os.listdir(root) if f.endswith(".ipynb"))
    assert len(names) >= 3
    for name in names:
        nb = json.load(open(os.path.join(root, name)))
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                src = "".join(cell["source"])
                src = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("%"))
                compile(src, name, "exec")
