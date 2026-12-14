"""Physics checks of the classic simulation path (qsm_forward.qsm_forward): the dipole kernel against
the analytic field of a sphere, B0 direction handling, resizing under rotated affines, the noise
level across echoes, array inputs and 7 T -> 3 T relaxation scaling. Small grids; fast."""
import json
import os
import tempfile

import nibabel as nib
import numpy as np
import pytest

import qsm_forward
from qsm_forward.qsm_forward import _generate_3d_dipole_kernel, adjust_affine_for_B0_direction, resize


def _sphere(shape, vox, radius_mm, chi=1.0):
    g = np.meshgrid(*[(np.arange(n) - (n - 1) / 2) * v for n, v in zip(shape, vox)], indexing="ij")
    return np.where(g[0] ** 2 + g[1] ** 2 + g[2] ** 2 <= radius_mm ** 2, chi, 0.0), g


def _analytic(g, b, radius_mm, chi=1.0):
    """Field (ppm) of a uniform sphere outside it: chi/3 (R/r)^3 (3 cos^2 theta - 1)."""
    b = np.asarray(b, float) / np.linalg.norm(b)
    r = np.sqrt(sum(x ** 2 for x in g))
    cos = sum(x * bi for x, bi in zip(g, b)) / np.maximum(r, 1e-9)
    return chi / 3.0 * (radius_mm / np.maximum(r, 1e-9)) ** 3 * (3 * cos ** 2 - 1), r


@pytest.mark.parametrize("vox", [(1.0, 1.0, 1.0), (1.0, 2.0, 1.0), (2.0, 1.0, 1.0), (1.0, 1.0, 2.0)])
@pytest.mark.parametrize("b0", [(0, 0, 1), (0, 1, 1), (1, 0, 0)])
def test_dipole_field_matches_analytic_sphere(vox, b0):
    """Outside a sphere the simulated field matches the analytic dipole field, on isotropic and
    anisotropic grids (catches a kernel that pairs k with the wrong axis's voxel size) and for
    tilted B0."""
    fov = 64.0
    shape = tuple(int(fov / v) for v in vox)
    R = 6.0
    chi, g = _sphere(shape, vox, R)
    field = qsm_forward.generate_field(chi, voxel_size=vox, B0_dir=b0)
    want, r = _analytic(g, b0, R)
    shell = (r > 2.0 * R) & (r < 3.0 * R)          # well outside the sphere, well inside the box
    err = field[shell] - want[shell]
    # 1-8 % is the staircase sphere; the kernel with axes 0 and 1 swapped was 76-86 % off
    assert np.sqrt(np.mean(err ** 2)) < 0.10 * np.sqrt(np.mean(want[shell] ** 2))


def test_b0_dir_is_a_direction():
    """[0, 0, 2] and [0, 0, 1] give the same field; ReconParams stores a unit vector."""
    chi, _ = _sphere((24, 24, 24), (1, 1, 1), 4.0)
    a = qsm_forward.generate_field(chi, B0_dir=[0, 0, 1])
    b = qsm_forward.generate_field(chi, B0_dir=[0, 0, 2])
    assert np.allclose(a, b, atol=1e-9)
    assert np.linalg.norm(qsm_forward.ReconParams(B0_dir=np.array([0, 2, 2])).B0_dir) == pytest.approx(1.0)
    D = _generate_3d_dipole_kernel((8, 8, 8), (1, 1, 1), [0, 0, 5])
    assert D.max() <= 1 / 3 + 1e-9 and D.min() >= -2 / 3 - 1e-9


def _rot_x(deg):
    t = np.deg2rad(deg)
    return np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])


def test_resize_follows_kspace_crop_under_rotated_affine():
    """With a rotated affine, the resized map's voxel i is the old voxel i x factor, as for the
    k-space-cropped signal, and the zooms are the requested ones."""
    shape = (40, 40, 40)
    data = np.zeros(shape, np.float32)
    data[18:23, 10:15, 26:31] = 1.0                 # blob centred at (20, 12, 28)
    A = np.eye(4)
    A[:3, :3] = _rot_x(20)
    A[:3, 3] = [-20, 5, 3]
    out = resize(nib.Nifti1Image(data, A), [2.0, 2.0, 2.0])
    assert out.header.get_zooms()[:3] == pytest.approx((2.0, 2.0, 2.0), abs=1e-4)
    o = out.get_fdata()
    c = np.array([np.sum(o * idx) / o.sum() for idx in np.indices(o.shape)])
    # signal path: crop_kspace puts old voxel 2i at new voxel i (blob 20,12,28 -> 9.75,5.75,13.75
    # for the box blob's centre of mass)
    sig = qsm_forward.qsm_forward.crop_kspace(data.astype(np.complex64), (20, 20, 20))
    s = np.abs(sig)
    cs = np.array([np.sum(s * idx) / s.sum() for idx in np.indices(s.shape)])
    assert np.allclose(c, cs, atol=0.35)
    # a permuted affine (axes swapped) is rescaled too
    P = np.zeros((4, 4))
    P[0, 1] = P[1, 0] = P[2, 2] = P[3, 3] = 1.0
    assert resize(nib.Nifti1Image(data, P), [2.0, 2.0, 2.0]).shape == (20, 20, 20)


@pytest.mark.parametrize("vox", [(1.0, 1.0, 1.0), (1.0, 1.0, 2.0), (0.8, 1.2, 2.0)])
@pytest.mark.parametrize("oblique_deg", [0.0, 15.0])
@pytest.mark.parametrize("b0", [(0, 0, 1), (0, 0.34, 0.94), (0.3, -0.2, 0.93)])
def test_written_affine_implies_the_b0_used(vox, oblique_deg, b0):
    """A reader that takes B0 as world z and converts it into the array's axes with the written
    affine's rotation finds the B0 direction the field was simulated with; voxel sizes are kept and
    the centre of the field of view stays where it was."""
    shape = (30, 32, 28)
    A = np.eye(4)
    A[:3, :3] = _rot_x(oblique_deg) @ np.diag(vox)
    A[:3, 3] = [-15, -16, -14]
    out = adjust_affine_for_B0_direction(A, b0, shape=shape)
    M = out[:3, :3]
    zooms = np.linalg.norm(M, axis=0)
    assert zooms == pytest.approx(vox, abs=1e-9)
    R = M / zooms
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-9)              # no shear
    implied = R.T @ np.array([0.0, 0.0, 1.0])                       # world z in the array's axes
    assert implied == pytest.approx(np.asarray(b0) / np.linalg.norm(b0), abs=1e-6)
    c = (np.array(shape) - 1) / 2
    assert out[:3, :3] @ c + out[:3, 3] == pytest.approx(A[:3, :3] @ c + A[:3, 3], abs=1e-6)


def test_generate_bids_does_not_rotate_the_tissue_twice():
    tp = qsm_forward.TissueParams(chi=np.zeros((8, 8, 8), np.float32))
    tp.set_affine(adjust_affine_for_B0_direction(tp.source_affine, [0, 1, 1], shape=(8, 8, 8)))
    again = adjust_affine_for_B0_direction(tp.source_affine, [0, 1, 1], shape=(8, 8, 8))
    assert np.allclose(again, tp.nii_affine)
    assert np.allclose(tp.source_affine, np.eye(4))


def test_tissue_params_accepts_arrays():
    chi = np.zeros((6, 6, 6), np.float32)
    chi[2:4, 2:4, 2:4] = 0.1
    M0 = np.full(chi.shape, 0.8)
    R2s = np.full(chi.shape, 30.0)
    mask = np.ones(chi.shape)
    tp = qsm_forward.TissueParams(chi=chi, M0=M0, R1=np.ones(chi.shape), R2star=R2s, mask=mask, seg=mask)
    assert np.allclose(tp.M0.get_fdata(), 0.8) and np.allclose(tp.R2star.get_fdata(), 30.0)
    assert np.allclose(tp.mask.get_fdata(), 1.0)
    assert tp.mask.get_fdata().shape == chi.shape
    default_mask = qsm_forward.TissueParams(chi=chi).mask.get_fdata()
    assert default_mask.shape == chi.shape and default_mask.sum() == 8


def _simulate(tmp, peak_snr=np.inf, seed=None, B0=7, maps_B0=None, TEs=(4e-3, 20e-3, 40e-3)):
    chi = qsm_forward.generate_susceptibility_phantom(
        resolution=[32, 32, 32], background=0, large_cylinder_val=0.005,
        small_cylinder_radii=[3, 3], small_cylinder_vals=[0.1, 0.2])
    mask = (chi != 0).astype(float)
    tp = qsm_forward.TissueParams(chi=chi, mask=mask, M0=mask, R1=mask, R2star=mask * 40.0, seg=mask,
                                  maps_B0=maps_B0)
    rp = qsm_forward.ReconParams(TEs=np.array(TEs), B0=B0, peak_snr=peak_snr, random_seed=seed,
                                 generate_shim_field=False, generate_phase_offset=False)
    qsm_forward.generate_bids(tp, rp, tmp)
    anat = os.path.join(tmp, "sub-1", "anat")
    out = []
    for i in range(1, len(TEs) + 1):
        m = nib.load(os.path.join(anat, f"sub-1_echo-{i}_part-mag_MEGRE.nii")).get_fdata()
        p = nib.load(os.path.join(anat, f"sub-1_echo-{i}_part-phase_MEGRE.nii")).get_fdata()
        out.append(m * np.exp(1j * p))
    side = json.load(open(os.path.join(anat, "sub-1_echo-1_part-mag_MEGRE.json")))
    return out, mask, side


def test_noise_is_the_same_at_every_echo_and_needs_no_seed():
    with tempfile.TemporaryDirectory() as d:
        sig, mask, side = _simulate(d, peak_snr=20, seed=0)
    bg = mask == 0
    sds = [np.std(s[bg].real) for s in sig]
    assert max(sds) / min(sds) < 1.1                 # constant across TE 4-40 ms
    assert side["NoiseSD"] == pytest.approx(sds[0], rel=0.1)
    with tempfile.TemporaryDirectory() as d:
        sig, mask, _ = _simulate(d, peak_snr=20, seed=None)
    assert np.std(sig[0][mask == 0].real) > 0         # finite PeakSNR adds noise without a seed
    with tempfile.TemporaryDirectory() as d:
        sig, mask, side = _simulate(d)
    assert np.abs(sig[0][mask == 0]).max() == 0 and side["NoiseSD"] == 0.0


def test_7t_maps_are_scaled_for_3t():
    """maps_B0=7 at B0=3 halves R2* (Map_creation_3T.m); maps_B0=None uses them as given."""
    TEs = (4e-3, 24e-3)

    def r2s(maps_B0):
        with tempfile.TemporaryDirectory() as d:
            sig, mask, _ = _simulate(d, B0=3, maps_B0=maps_B0, TEs=TEs)
        inner = mask > 0
        return float(np.median(np.log(np.abs(sig[0][inner]) / np.abs(sig[1][inner])) / (TEs[1] - TEs[0])))

    assert r2s(None) == pytest.approx(40.0, rel=0.05)
    assert r2s(7) == pytest.approx(20.0, rel=0.05)
