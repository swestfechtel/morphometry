"""The exposed CCD / projected-offset landmarks reproduce the measured values and sit in world space.

``get_ccd_landmarks`` and ``get_femoral_offset_projected_landmarks`` return the landmarks that
``calculate_ccd`` and ``calculate_femoral_offset_projected`` measure from, as a ``HipLandmarks``.
These tests pin three things on the NaKo sample, called as ``scripts/process_nako.py`` calls the
measurements (per image half, ``knee_image=None``, ``isotropic=True``):

* the getter's value is *exactly* the ``calculate_*`` value (the measurement was moved, not changed);
* the physical points are in a consistent world frame: the angle / distance recomputed from them
  matches the value (to 1e-3, since the value is computed in index space and in float32 for the CCD);
* a right image half's physical points lie in the parent's right half, i.e. the mirror used for the
  CCD's right side and the right half's affine were both honoured.

``get_anteversion_head_line_landmarks`` is pinned the same way on the whole (two-sided) hip, plus
its x-axis fallback when one side's landmarks are missing; so are
``get_acetabular_anteversion_landmarks`` and ``get_center_edge_landmarks`` (both whole-hip, called as
``scripts/process_nako_large.py`` calls the measurements).
"""
import numpy as np
import pytest
import nibabel as nib
import SimpleITK as sitk

from morphometry.image_io import Segmentation, split_image_left_right
from morphometry.measurements import (calculate_acetabular_anteversion, calculate_anteversion_head_line,
                                      calculate_ccd, calculate_center_edge_angle,
                                      calculate_femoral_offset_projected,
                                      get_acetabular_anteversion_landmarks,
                                      get_anteversion_head_line_landmarks, get_ccd_landmarks,
                                      get_center_edge_landmarks,
                                      get_femoral_offset_projected_landmarks)

pytestmark = pytest.mark.needs_nako


def angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    """Unsigned angle between two vectors in degrees.

    :param u: First vector.
    :param v: Second vector.
    :return: The angle in [0, 180].
    """
    cos = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def _half(seg, side):
    """The image half of ``seg`` for ``side``.

    :param seg: A both-sides segmentation.
    :param side: 'left' or 'right' (image side).
    :return: The half as a ``Segmentation`` with correct geometry.
    """
    return split_image_left_right(seg)[0 if side == 'left' else 1]


@pytest.mark.parametrize('side', ['left', 'right'])
def test_ccd_landmarks_reproduce_value(nako_sample, side):
    """The CCD landmarks give the measured CCD exactly, and the same angle in world mm."""
    half = _half(nako_sample, side)
    lm = get_ccd_landmarks(half, side, 1, isotropic=True)
    assert lm.values[side] == calculate_ccd(half, None, side, 1, isotropic=True)[0]  # exact
    assert lm.scalars['ccd_projected'] == calculate_ccd(half, None, side, 1, isotropic=True)[1]
    assert set(lm.points_index) == {'head_center', 'neck_center', 'shaft_low', 'shaft_high'}
    assert set(lm.points_physical) == set(lm.points_index)
    p = lm.points_physical
    a = angle_deg(p['neck_center'] - p['head_center'], p['shaft_high'] - p['shaft_low'])
    assert abs(max(a, 180 - a) - lm.values[side]) < 1e-3  # frame check


@pytest.mark.parametrize('side', ['left', 'right'])
def test_offset_landmarks_reproduce_value(nako_sample, side):
    """The offset landmarks give the measured offset exactly, and the same distance in world mm.

    The offset is measured in the coronal (index x-z) plane, so the physical check removes each
    vector's component along the physical direction of index axis y before taking the distance from
    the head centre to the shaft line.
    """
    half = _half(nako_sample, side)
    lm = get_femoral_offset_projected_landmarks(half, side, 1, isotropic=True, ct=False)
    assert lm.values[side] == calculate_femoral_offset_projected(half, None, side, 1, True, False)
    assert set(lm.points_index) == {'head_center', 'shaft_low', 'shaft_high'}
    assert set(lm.points_physical) == set(lm.points_index)

    y_dir = np.asarray(half.affine)[:3, 1]
    y_dir = y_dir / np.linalg.norm(y_dir)

    def coronal(v):
        """Remove the component of ``v`` along the physical direction of index axis y.

        :param v: A world-space vector.
        :return: ``v`` projected onto the plane orthogonal to ``y_dir``.
        """
        return v - np.dot(v, y_dir) * y_dir

    p = lm.points_physical
    shaft = coronal(p['shaft_high'] - p['shaft_low'])
    to_head = coronal(p['head_center'] - p['shaft_low'])
    distance = np.linalg.norm(to_head - np.dot(to_head, shaft) / np.dot(shaft, shaft) * shaft)
    assert abs(distance - lm.values[side]) < 1e-3


def test_right_landmarks_lie_in_right_half(nako_sample):
    """Every physical landmark maps back into its own image half of the parent volume."""
    left, right = split_image_left_right(nako_sample)
    boundary = left.shape[0]
    for side, half in (('left', left), ('right', right)):
        for lm in (get_ccd_landmarks(half, side, 1, isotropic=True),
                   get_femoral_offset_projected_landmarks(half, side, 1, isotropic=True)):
            for name, point in lm.points_physical.items():
                x = nako_sample.transform_physical_point_to_index(point)[0]
                if side == 'right':
                    assert x >= boundary, (side, name, x)
                else:
                    assert x < boundary, (side, name, x)

    # the whole-hip getters; their keys carry the side as a prefix
    for whole in (get_anteversion_head_line_landmarks(nako_sample, 1, isotropic=True),
                  get_acetabular_anteversion_landmarks(nako_sample, 1, 3, isotropic=True),
                  get_center_edge_landmarks(nako_sample, 1, 3, isotropic=True, project=True)):
        assert whole.points_physical
        for name, point in whole.points_physical.items():
            x = nako_sample.transform_physical_point_to_index(point)[0]
            if name.startswith('right_'):
                assert x >= boundary, (name, x)
            else:
                assert name.startswith('left_'), name
                assert x < boundary, (name, x)


_HEAD_LINE_KEYS = {'left_head_center', 'left_neck_base', 'right_head_center', 'right_neck_base'}


def test_head_line_landmarks_reproduce_value(nako_sample):
    """The head-line landmarks give the measured antetorsion exactly, and the same angles in world mm.

    The angle is composed in the axial (index x-y) plane, so the physical check removes every
    vector's component along the physical direction of index axis z, then compares the unsigned
    angle between the inter-head line and each neck axis (folded to the acute angle, since both are
    undirected lines) with ``abs(value)``.
    """
    lm = get_anteversion_head_line_landmarks(nako_sample, 1, isotropic=True)
    expected = calculate_anteversion_head_line(nako_sample, 1, isotropic=True)
    assert (lm.values['left'], lm.values['right'], lm.scalars['reference']) == expected  # exact
    assert lm.scalars['reference'] == 'head_line'
    assert set(lm.points_index) == _HEAD_LINE_KEYS
    assert set(lm.points_physical) == _HEAD_LINE_KEYS

    z_dir = np.asarray(nako_sample.affine)[:3, 2]
    z_dir = z_dir / np.linalg.norm(z_dir)

    def axial(v):
        """Remove the component of ``v`` along the physical direction of index axis z.

        :param v: A world-space vector.
        :return: ``v`` projected onto the plane orthogonal to ``z_dir``.
        """
        return v - np.dot(v, z_dir) * z_dir

    p = lm.points_physical
    head_line = axial(p['left_head_center'] - p['right_head_center'])
    for side in ('left', 'right'):
        neck = axial(p[f'{side}_head_center'] - p[f'{side}_neck_base'])
        a = angle_deg(head_line, neck)
        assert abs(min(a, 180 - a) - abs(lm.values[side])) < 1e-3, side


def _with_right_half_zeroed(seg):
    """A copy of ``seg`` whose image-right half (``array[half:]``) is background.

    :param seg: A nibabel-backed both-sides segmentation.
    :return: A new ``Segmentation`` with the same affine and header and the right half set to 0.
    """
    array = np.array(seg.array)
    array[array.shape[0] // 2:] = 0
    return Segmentation.from_nibabel(nib.Nifti1Image(array, seg.affine, seg.header))


def test_head_line_fallback_reference(nako_sample):
    """With no right femur the getter falls back to the x-axis and omits the right landmarks."""
    seg = _with_right_half_zeroed(nako_sample)
    lm = get_anteversion_head_line_landmarks(seg, 1, isotropic=True)
    assert lm.scalars['reference'] == 'x_axis'
    assert np.isnan(lm.values['right'])
    assert np.isfinite(lm.values['left'])
    assert set(lm.points_index) == {'left_head_center', 'left_neck_base'}
    assert set(lm.points_physical) == set(lm.points_index)
    left, right, reference = calculate_anteversion_head_line(seg, 1, isotropic=True)
    assert (lm.values['left'], lm.scalars['reference']) == (left, reference)
    assert np.isnan(right)


_RAS_TO_LPS = np.diag([-1.0, -1.0, 1.0])


def _as_sitk(half):
    """A SimpleITK-backed copy of a nibabel-backed half with the same array and the same geometry.

    ``GetImageFromArray`` keeps ``array`` as it is, so the index-space landmark searches see exactly
    the voxels the nibabel half has; the origin and direction are the nibabel affine's, converted from
    RAS to SimpleITK's LPS world. A continuous index ``i`` therefore maps to
    ``_RAS_TO_LPS @ (nibabel physical point of i)``.

    :param half: A nibabel-backed ``Segmentation``.
    :return: The SimpleITK-backed ``Segmentation``.
    """
    affine = np.asarray(half.affine, dtype=float)
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    image = sitk.GetImageFromArray(np.ascontiguousarray(half.array))
    image.SetSpacing(tuple(spacing))
    image.SetDirection(tuple((_RAS_TO_LPS @ affine[:3, :3] / spacing).ravel()))
    image.SetOrigin(tuple(_RAS_TO_LPS @ affine[:3, 3]))
    return Segmentation.from_sitk(image)


def test_landmark_getters_accept_simpleitk_images(nako_sample):
    """The getters convert sub-voxel landmarks on a SimpleITK-backed image as on a nibabel one.

    ``Image.transform_index_to_physical_point`` raises ``TypeError`` for a float index on the
    SimpleITK backend, which the getters must not inherit (``calculate_ccd`` and
    ``calculate_femoral_offset_projected`` returned values on SimpleITK images before the getters
    existed). Only the image-left half is compared: the right-side CCD mirrors along SimpleITK's
    index x, which is a different array axis from nibabel's, so the two backends are not expected to
    search the same mirrored volume there.
    """
    left = split_image_left_right(nako_sample)[0]
    left_sitk = _as_sitk(left)
    pairs = ((get_ccd_landmarks(left, 'left', 1, isotropic=True),
              get_ccd_landmarks(left_sitk, 'left', 1, isotropic=True)),
             (get_femoral_offset_projected_landmarks(left, 'left', 1, isotropic=True),
              get_femoral_offset_projected_landmarks(left_sitk, 'left', 1, isotropic=True)))
    for nib_lm, sitk_lm in pairs:
        assert sitk_lm.values == nib_lm.values
        for name, point in nib_lm.points_index.items():
            # The SimpleITK route reaches index space through a physical round trip, so the points
            # agree to an ulp, not bitwise (a 7e-15 voxel difference was seen, run-dependent).
            np.testing.assert_allclose(sitk_lm.points_index[name], point, rtol=0, atol=1e-9)
            np.testing.assert_allclose(sitk_lm.points_physical[name], _RAS_TO_LPS @ nib_lm.points_physical[name],
                                       atol=1e-6)


def _without_axis(seg, axis):
    """A function removing from a world vector its component along the physical direction of an index axis.

    :param seg: The image whose affine gives the direction.
    :param axis: The index axis (0, 1 or 2).
    :return: The projection function ``v -> v - (v . d) d`` with ``d`` the unit direction of ``axis``.
    """
    direction = np.asarray(seg.affine)[:3, axis]
    direction = direction / np.linalg.norm(direction)
    return lambda v: v - np.dot(v, direction) * direction


_AAV_KEYS = {f'{s}_{k}' for s in ('left', 'right') for k in ('head_center', 'rim_posterior', 'rim_anterior')}


def test_acetabular_anteversion_landmarks_reproduce_value(nako_sample):
    """The AAV landmarks give the measured version exactly, and the same angles in world mm.

    The version is the angle between the rim line (p1 - p2) and the normal of the inter-head line in
    the axial (index x-y) plane, folded to [0, 90]; the physical check removes every vector's
    component along index z and recomputes it, with the normal taken in the axial plane.
    """
    lm = get_acetabular_anteversion_landmarks(nako_sample, 1, 3, isotropic=True)
    expected = calculate_acetabular_anteversion(nako_sample, 1, 3, isotropic=True)
    assert (lm.values['left'], lm.values['right']) == expected  # exact
    assert set(lm.points_index) == _AAV_KEYS
    assert set(lm.points_physical) == _AAV_KEYS
    for side in ('left', 'right'):
        for rim in ('rim_posterior', 'rim_anterior'):
            assert lm.points_index[f'{side}_{rim}'][2] == lm.scalars['slice_index']

    axial = _without_axis(nako_sample, 2)
    z_dir = np.asarray(nako_sample.affine)[:3, 2]
    p = lm.points_physical
    normal = np.cross(z_dir, axial(p['left_head_center'] - p['right_head_center']))
    for side in ('left', 'right'):
        rim = axial(p[f'{side}_rim_posterior'] - p[f'{side}_rim_anterior'])
        a = angle_deg(rim, normal)
        assert abs(min(a, 180 - a) - lm.values[side]) < 1e-3, side


_CE_KEYS = {f'{s}_{k}' for s in ('left', 'right')
            for k in ('head_center', 'lateral_edge', 'reference_tip', 'band_top')}


@pytest.mark.parametrize('project', [True, False])
def test_center_edge_landmarks_reproduce_value(nako_sample, project):
    """The CE landmarks give the measured angle exactly; with ``project`` the same angles in world mm.

    The projected CE (the NaKo production call) is measured in the coronal (index x-z) plane, so the
    physical check removes each vector's component along index y. Without ``project`` the index-frame
    value is the full 3-D angle, which the index points reproduce.
    """
    lm = get_center_edge_landmarks(nako_sample, 1, 3, isotropic=True, project=project)
    expected = calculate_center_edge_angle(nako_sample, 1, 3, isotropic=True, project=project)
    assert (lm.values['left'], lm.values['right']) == expected  # exact
    assert set(lm.points_index) == _CE_KEYS
    assert set(lm.points_physical) == _CE_KEYS
    for side in ('left', 'right'):
        assert lm.scalars[f'{side}_head_radius'] > 0
        q = lm.points_index
        assert q[f'{side}_band_top'][0] == q[f'{side}_lateral_edge'][0]
        if project:
            assert q[f'{side}_lateral_edge'][1] == 0

    if project:
        coronal = _without_axis(nako_sample, 1)
        p = lm.points_physical
        for side in ('left', 'right'):
            head = p[f'{side}_head_center']
            a = angle_deg(coronal(p[f'{side}_reference_tip'] - head), coronal(p[f'{side}_lateral_edge'] - head))
            assert abs(a - lm.values[side]) < 1e-3, side
            # display rule: the projected points sit in the coronal plane through the head centre
            for name in ('lateral_edge', 'reference_tip', 'band_top'):
                y = nako_sample.transform_physical_point_to_index(p[f'{side}_{name}'])[1]
                assert abs(y - lm.points_index[f'{side}_head_center'][1]) < 1e-6, (side, name)
    else:
        q = lm.points_index
        for side in ('left', 'right'):
            # the unprojected value uses the head centre the points carry
            head = q[f'{side}_head_center']
            a = angle_deg(q[f'{side}_reference_tip'] - head, q[f'{side}_lateral_edge'] - head)
            assert abs(a - lm.values[side]) < 1e-6, side
