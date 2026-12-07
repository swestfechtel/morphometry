"""Hip measurement functions.

Public measurements (CCD, alpha angle, anteversion, acetabular version/depth,
center-edge angle, femoral-head/acetabulum distances, cartilage thickness,
femoral offset). Landmark/reference helpers they rely on stay in
``morphometry.hip`` and are imported here.

"left"/"right" refers to the image side, not the patient side.
"""
import logging
from dataclasses import dataclass

import numpy as np
import pyvista as pv
import pandas as pd

from morphometry.utils import sphere_fit, get_contour_points, calculate_angle_between_vectors, \
    calculate_min_distance_between_point_clouds, get_vector_through_point_perpendicular_to_line, \
    get_minimum_distance_between_line_and_point, num_connected_components, \
    extract_connected_components_2d, circumference_points, intersect_ndarrays, \
    sort_points_clockwise, sort_points_by_x, fit_circle_to_points
from morphometry.image_io import (Image, Segmentation, mask_and_spacing, mirror_image_left_right,
                                  reflect_image_left_right, split_image_left_right)
from morphometry.bresenham import bresenhamline
from morphometry import constants as C
from morphometry import geometry as G
from morphometry.hip import (get_femoral_head_center, get_femoral_head_center_ct,
    get_femoral_neck_center, get_femoral_neck_center_ct, get_femoral_shaft_axis,
    get_femoral_shaft_axis_ct, get_femoral_neck_transition, get_p1, get_p2,
    get_acetabular_surface, get_cartilage_inner_and_outer_surface_points)
from morphometry.femur import get_proximal_reference_line
from morphometry.measurements.femur import _proximal_angle

from scipy.ndimage import center_of_mass, label, map_coordinates
from scipy.spatial import KDTree
from typing import Sequence, Tuple, Optional
from skimage.measure import find_contours
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from matplotlib import pyplot as plt

# Module logger for non-fatal measurement diagnostics (see the ray-attrition warning in
# ``_subchondral_distance_ray_tracing``). ``logging`` rather than ``warnings.warn`` on
# purpose: the stdlib warning filter dedups by (message, category, module, lineno), so in
# a cohort sweep only the first affected subject would be reported and every later one
# silently swallowed. A logger emits every occurrence and is visible with no handler
# configured, via Python's lastResort handler, which prints WARNING and above to stderr.
# Note this does NOT reach ``api/logs/``: ``api/logging_config.py`` attaches its handlers
# to the ``'api'`` logger, and this module is a sibling under root rather than a child of
# it. An application that wants these records in its own log should attach a handler to
# ``logging.getLogger('morphometry')``; a library must not configure logging itself.
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HipLandmarks:
    """
    The landmarks a hip measurement is computed from, together with the value they give.

    Returned by the ``get_*_landmarks`` functions of this module (``get_ccd_landmarks``,
    ``get_femoral_offset_projected_landmarks``, ``get_anteversion_head_line_landmarks``,
    ``get_acetabular_anteversion_landmarks``, ``get_center_edge_landmarks``), which hold the landmark search of the matching
    ``calculate_*`` measurement; the measurement reads its value from here, so the value and the
    landmarks can never disagree. The container is generic: each getter documents which point and
    scalar keys it fills.

    Frame rule. ``points_index`` holds every landmark as a float ``(3,)`` index point **in the frame
    the value is computed in**. For a right image half that is measured as the mirror of a left one
    (the CCD) this is the *mirrored* half's index frame, not the half that was passed in.
    ``points_physical`` holds the same keys converted to world millimetres with the ``Image`` whose
    index frame the point is in (the affine for a nibabel image, i.e. RAS mm; the continuous-index
    transform for a SimpleITK image, i.e. LPS mm). Because ``mirror_image_left_right`` keeps every voxel's physical
    position, a mirrored-frame landmark converted with the mirrored image lands where the anatomy is.
    Use ``points_physical`` for display and for anything combining landmarks of different halves.

    :param values: Image side (``'left'`` / ``'right'``) -> the measured value. A getter measuring
        one side fills only that side. NaN marks a side whose measurement failed, for consumers that
        merge several getters' results.
    :param points_index: Landmark name -> float ``(3,)`` index point, in the value's frame (see above).
    :param points_physical: Landmark name -> float ``(3,)`` world point in mm, same keys as
        ``points_index``.
    :param scalars: Further named numbers or strings that come with the measurement (e.g. a radius,
        a secondary angle).
    """
    values: dict[str, float]
    points_index: dict[str, np.ndarray]
    points_physical: dict[str, np.ndarray]
    scalars: dict[str, float | str]


def calculate_ccd(hip_image: Image, knee_image: Image = None, side: str = 'left', segmentation_label: int = 1, isotropic: bool = False, x_ratio: float = 1., debug: bool = False, plot: plt.Axes | pv.Plotter | bool = False) -> Tuple[float, float] | Tuple[float, float, plt.Figure]:
    """
    Calculate the CCD angle from the femoral head center, femoral neck axis and femoral shaft axis.
    :param hip_image: A segmentation mask of the proximal femur.
    :param knee_image: A segmentation mask of the knee.
    :param side: Side of the image (not patient!), either 'left' or 'right'.
    :param segmentation_label: The label of the femur in the segmentation mask.
    :param isotropic: Whether the image has isotropic voxels.
    :param x_ratio: Slice-axis scale factor passed on to the head-centre and neck-centre
        landmarks. **The CCD is the one measurement this value materially decides**, through
        ``hip.get_femoral_neck_center``'s shell sampling -- moving it from the pipelines'
        ``spacing_z / 2 * spacing_x`` to the true slice aspect changes the CCD by a median 4-5.5
        degrees (max 19) on the Augsburg reader study and makes it worse, both against the readers
        and in reader-free left/right agreement. It is an empirical conditioning parameter, not a
        unit conversion; backlog task #6, ``docs/ccd_x_ratio.md``.
    :param debug: Whether to display debug messages.
    :param plot: Whether to plot the results.
    :return: The actual and projected CCD angle.

    A right image half is measured as the left-right mirror of a left one: the landmark searches run
    on the mirrored images with the left-side conventions, so the two sides are mirror-equivariant by
    construction. Without it, measuring a half directly and measuring its mirror disagreed by a
    median 0.16-0.23 degrees (p90 0.4-0.5, max 0.7) over 50 Augsburg hips, and 0.21-0.32 degrees
    (max 1.0) over 60 NaKo hips on the isotropic ``knee_image=None`` path. The cause is the femoral
    *neck* centre, not the head centre (mirror-exact to 0.05 voxels) and not the shaft axis: the neck
    shell is sampled from a ``pv.SolidSphere`` tessellation cut by a half-space in x and clustered,
    which is not symmetric about the head centre, and its centroid moved by a median 0.14 voxels
    (median 0.156 degrees of CCD, the whole effect). The shaft-axis endpoints are unrounded slice
    centroids (see ``get_femoral_shaft_axis``), so they are mirror-consistent as well.

    The searches are index-space, so a mirror is enough here, and unlike a reflection it keeps every
    voxel's physical position. That matters because the shaft vector spans the hip and the knee
    image: a reflection mirrors each about its own array centre, and those are two different world
    planes whenever the two series' index-to-world x maps differ -- which they generally do, since
    the hip and the knee are separately acquired, so equal array widths are not sufficient. Measured
    on the Augsburg cases, reflecting the two about their own centres costs a median 1.22 degrees
    (5.7 on PA000031), i.e. five times the defect being fixed. Keeping the physical positions also
    means the ``plot`` overlays are unaffected: they are drawn in physical space, where the mirrored
    leg sits exactly where the leg sits.

    The overlay *colour* is a separate matter, and is kept right by confining the mirroring to
    ``search_side`` rather than by the choice of mirror over reflection: the overlays colour by the
    reported ``side``, which the NaKo scripts rely on to tell the legs apart when they draw both into
    one plotter, so the mirroring must not be reached by recursing with ``side='left'``. A reflection
    would have kept the colours equally right under this structure, and a mirror would have lost them
    under a recursive one.
    """
    assert side in ['left', 'right'], 'Side must be either "left" or "right"'

    if knee_image is None:
        # The hip-only path (NaKo): the landmark search and the value live in ``get_ccd_landmarks``,
        # so the value reported here and the landmarks it exposes are one computation.
        landmarks = get_ccd_landmarks(hip_image, side, segmentation_label, isotropic, x_ratio)
        ccd, ccd_projected = landmarks.values[side], landmarks.scalars['ccd_projected']
        femoral_head_center = landmarks.points_index['head_center']
        femoral_neck_center = landmarks.points_index['neck_center']
        shaft_axis_low = landmarks.points_index['shaft_low']
        shaft_axis_high = landmarks.points_index['shaft_high']
        if plot:
            if side == 'right':
                # the index points are in the mirrored half's frame; the overlays below convert them
                # with the image of that frame (the mirror keeps every voxel's physical position)
                hip_image = mirror_image_left_right(hip_image)
            hip_mask = hip_image.array
    else:
        if side == 'right':  # measure the mirror of a left half with the left-side code (see below)
            hip_image = mirror_image_left_right(hip_image)
            knee_image = mirror_image_left_right(knee_image)

        hip_mask = hip_image.array
        knee_mask = knee_image.array
        _, femoral_head_center, femoral_neck_center, shaft_axis_low, shaft_axis_high = _ccd_landmark_search(
            hip_image, knee_mask, segmentation_label, isotropic, x_ratio)

        femoral_head_center_orig = femoral_head_center.copy()
        femoral_neck_center_orig = femoral_neck_center.copy()
        shaft_axis_low_orig, shaft_axis_high_orig = shaft_axis_low.copy(), shaft_axis_high.copy()

        femoral_head_center = hip_image.transform_index_to_physical_point(femoral_head_center)  # transform to physical coordinates
        femoral_neck_center = hip_image.transform_index_to_physical_point(femoral_neck_center)
        shaft_axis_low = knee_image.transform_index_to_physical_point(shaft_axis_low)
        shaft_axis_high = hip_image.transform_index_to_physical_point(shaft_axis_high)

        ccd, ccd_projected = _ccd_angles(femoral_head_center, femoral_neck_center, shaft_axis_low, shaft_axis_high)

    if debug:
        print(f'Femoral head center: {femoral_head_center}, femoral neck center: {femoral_neck_center}, femoral shaft axis: {(shaft_axis_low, shaft_axis_high)}')

    if plot:
        if knee_image is not None:
            """
            # plot.imshow(hip_mask[:, int(femoral_head_center_orig[1]), :].T)
            comb = np.concatenate((hip_mask, knee_mask), axis=2)
            plt.imshow(comb[:, int(femoral_head_center_orig[1]), :].T)
            plot.plot([femoral_head_center_orig[0], femoral_neck_center_orig[0]], [femoral_head_center_orig[2], femoral_neck_center_orig[2]],
                    'r-')
            plot.plot([shaft_axis_high_orig[0], shaft_axis_low_orig[0]], [shaft_axis_high_orig[2] + hip_mask.shape[2], shaft_axis_low_orig[2] + hip_mask.shape[2]], 'g-')
            """

            proximal_femur_coords = np.argwhere(hip_mask == segmentation_label).astype(object)
            distal_femur_coords = np.argwhere(knee_mask == segmentation_label).astype(object)

            # print(proximal_femur_coords[0], hip_image.transform_index_to_physical_point(proximal_femur_coords[0]))

            # proximal_femur_coords = np.vectorize(hip_image.transform_index_to_physical_point)(proximal_femur_coords)
            # distal_femur_coords = np.vectorize(knee_image.transform_index_to_physical_point)(distal_femur_coords)
            for i, coord in enumerate(proximal_femur_coords):
                proximal_femur_coords[i] = hip_image.transform_index_to_physical_point(coord)

            for i, coord in enumerate(distal_femur_coords):
                distal_femur_coords[i] = knee_image.transform_index_to_physical_point(coord)

            plot.add_mesh(pv.PolyData(proximal_femur_coords.astype(np.float32)), color=('g' if side == 'left' else 'y'), opacity=.5)
            plot.add_mesh(pv.PolyData(distal_femur_coords.astype(np.float32)), color='b', opacity=.5)

        else:
            """
            plot.imshow(hip_mask[:, int(femoral_head_center[1]), :].T)
            plot.plot([shaft_axis_high[0], shaft_axis_low[0]], [shaft_axis_high[2], shaft_axis_low[2]], 'g-')
            plot.plot([femoral_head_center[0], femoral_neck_center[0]], [femoral_head_center[2], femoral_neck_center[2]],
                    'r-')

            plot.set_aspect(x_ratio)
            """
            femur_coords = np.argwhere(hip_mask == segmentation_label).astype(np.float32)
            for i, coord in enumerate(femur_coords):
                femur_coords[i] = hip_image.transform_index_to_physical_point(coord)

            plot.add_mesh(pv.PolyData(femur_coords), color=('g' if side == 'left' else 'y'), opacity=.1)

        if knee_image is None:
            # the landmarks are still voxel indices of the hip mask; with a knee image they were
            # already converted above (shaft_axis_low through the knee image, since it lies in
            # the knee mask) and must not be transformed a second time
            femoral_head_center = hip_image.transform_index_to_physical_point(femoral_head_center)
            femoral_neck_center = hip_image.transform_index_to_physical_point(femoral_neck_center)
            shaft_axis_low = hip_image.transform_index_to_physical_point(shaft_axis_low)
            shaft_axis_high = hip_image.transform_index_to_physical_point(shaft_axis_high)

        # the neck vector in the same (physical) space as the points it is drawn from
        neck_vector_physical = femoral_neck_center - femoral_head_center
        plot.add_lines(np.array([femoral_head_center, femoral_neck_center + 2 * neck_vector_physical]), color='r')
        plot.add_lines(np.array([shaft_axis_high, shaft_axis_low]), color='r')

    return ccd, ccd_projected

def _index_to_physical(image: Image, index: np.ndarray) -> np.ndarray:
    """
    Convert a continuous (float) index point to a world point, for either image backend.

    ``Image.transform_index_to_physical_point`` takes a float index on the nibabel backend, but on the
    SimpleITK backend it calls ``TransformIndexToPhysicalPoint``, which only accepts integer indices
    and raises ``TypeError`` for the sub-voxel landmarks the ``get_*_landmarks`` functions return. This
    helper uses the continuous-index transform there instead. It is local to the landmark getters on
    purpose: changing ``Image`` itself could move measurements that go through it.
    :param image: The image whose index frame ``index`` is in.
    :param index: A ``(3,)`` index point (may be fractional).
    :return: The world point as a new float ``(3,)`` array (RAS mm for nibabel, LPS mm for SimpleITK).
    """
    if image.type == 'nibabel':
        return np.array(image.transform_index_to_physical_point(index), dtype=float)
    return np.array(image.image.TransformContinuousIndexToPhysicalPoint(tuple(map(float, index))), dtype=float)


def _physical_to_index(image: Image, point: np.ndarray) -> np.ndarray:
    """
    Convert a world point to a continuous (float) index point, for either image backend.

    The inverse of ``_index_to_physical``: on the SimpleITK backend
    ``Image.transform_physical_point_to_index`` rounds to an integer index, so the continuous-index
    transform is used there instead.
    :param image: The image whose index frame is wanted.
    :param point: A ``(3,)`` world point in that image's physical frame.
    :return: The index point as a new float ``(3,)`` array, not rounded.
    """
    if image.type == 'nibabel':
        return np.array(image.transform_physical_point_to_index(point), dtype=float)
    return np.array(image.image.TransformPhysicalPointToContinuousIndex(tuple(map(float, point))), dtype=float)


def _ccd_landmark_search(hip_image: Image, knee_mask: Optional[np.ndarray], segmentation_label: int,
                         isotropic: bool, x_ratio: float) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Run the CCD landmark searches on an image half that is already in the left-side frame.

    Shared by ``get_ccd_landmarks`` (hip only) and the knee path of ``calculate_ccd``. The caller is
    responsible for mirroring a right half first (``mirror_image_left_right``): the searches here are
    always run with ``side='left'``.
    :param hip_image: The proximal-femur segmentation, in the left-side (possibly mirrored) frame.
    :param knee_mask: The knee mask in the same frame, or ``None`` to take the shaft axis from the hip
        mask alone.
    :param segmentation_label: The label of the femur in the segmentation mask.
    :param isotropic: Whether the image has isotropic voxels.
    :param x_ratio: Slice-axis scale factor for the head- and neck-centre searches (see ``calculate_ccd``).
    :return: ``(r, head_center, neck_center, shaft_low, shaft_high)``: the head radius in in-plane
        voxels and the four landmarks as index points of ``hip_image`` (``shaft_low`` is an index of
        the knee mask when one is given).
    """
    search_side = 'left'  # the landmark searches only ever see a left half
    hip_mask = hip_image.array
    r, femoral_head_center = get_femoral_head_center(hip_mask, side=search_side, segmentation_label=segmentation_label, x_ratio=x_ratio, isotropic=isotropic, spacing=hip_image.spacing)
    _, femoral_neck_center = get_femoral_neck_center(hip_mask, (r, femoral_head_center), side=search_side, segmentation_label=segmentation_label, x_ratio=x_ratio)
    shaft_axis_low, shaft_axis_high = get_femoral_shaft_axis(hip_mask, knee_mask, femur_label=segmentation_label,
                                                             isotropic=isotropic)
    return r, femoral_head_center, femoral_neck_center, shaft_axis_low, shaft_axis_high


def _ccd_angles(femoral_head_center: np.ndarray, femoral_neck_center: np.ndarray, shaft_axis_low: np.ndarray,
                shaft_axis_high: np.ndarray) -> Tuple[float, float]:
    """
    The 3-D and the coronally projected CCD angle from the four CCD landmarks.

    The arithmetic is the one ``calculate_ccd`` has always used (float32 vectors, folded to the
    obtuse angle); keep it bit-identical, the NaKo CCD rows depend on it.
    :param femoral_head_center: Femoral head centre (index or physical point; all four in one frame).
    :param femoral_neck_center: Distal endpoint of the femoral neck axis.
    :param shaft_axis_low: Distal point of the femoral shaft axis.
    :param shaft_axis_high: Proximal point of the femoral shaft axis.
    :return: ``(ccd, ccd_projected)`` in degrees, both in [90, 180]. The projection zeroes the second
        (index y / anterior-posterior) component of every point.
    """
    # Calculate the angle between the femoral neck axis and the femoral shaft axis
    neck_vector = femoral_neck_center - femoral_head_center
    shaft_vector = shaft_axis_high - shaft_axis_low

    ccd = calculate_angle_between_vectors(neck_vector.astype('float32'), shaft_vector.astype('float32'))
    ccd = 180 - ccd if ccd < 90 else ccd

    # also calculate the projected ccd
    femoral_neck_center_projected = np.array([femoral_neck_center[0], 0, femoral_neck_center[2]])
    femoral_head_center_projected = np.array([femoral_head_center[0], 0, femoral_head_center[2]])
    shaft_axis_high_projected = np.array([shaft_axis_high[0], 0, shaft_axis_high[2]])
    shaft_axis_low_projected = np.array([shaft_axis_low[0], 0, shaft_axis_low[2]])

    neck_vector_projected = femoral_neck_center_projected - femoral_head_center_projected
    shaft_vector_projected = shaft_axis_high_projected - shaft_axis_low_projected
    ccd_projected = calculate_angle_between_vectors(neck_vector_projected.astype('float32'), shaft_vector_projected.astype('float32'))

    ccd_projected = 180 - ccd_projected if ccd_projected < 90 else ccd_projected
    return ccd, ccd_projected


def get_ccd_landmarks(hip_image: Image, side: str = 'left', segmentation_label: int = 1,
                      isotropic: bool = False, x_ratio: float = 1.) -> HipLandmarks:
    """
    The landmarks of the hip-only CCD angle (``calculate_ccd`` with ``knee_image=None``) and its value.

    ``calculate_ccd`` reads its hip-only value from here, so ``values[side]`` is bit-identical to
    ``calculate_ccd(hip_image, None, side, ...)[0]``. There is no knee path: with a knee image the
    shaft axis spans two series and ``calculate_ccd`` keeps its own code for that.

    A right image half is measured as the mirror of a left one (``mirror_image_left_right``), as in
    ``calculate_ccd``. Its ``points_index`` are therefore indices of the **mirrored** half, and its
    ``points_physical`` are those indices converted with the mirrored image, which keeps every
    voxel's physical position, so they are the true world points of the anatomy (see
    ``HipLandmarks``). For a left half both refer to ``hip_image`` itself.
    :param hip_image: A segmentation mask of the proximal femur (one image half, LPI).
    :param side: Side of the image (not patient!), either 'left' or 'right'.
    :param segmentation_label: The label of the femur in the segmentation mask.
    :param isotropic: Whether the image has isotropic voxels.
    :param x_ratio: Slice-axis scale factor for the head- and neck-centre searches (see ``calculate_ccd``).
    :return: A ``HipLandmarks`` with ``values[side]`` = the 3-D CCD in degrees; points
        ``head_center``, ``neck_center`` (distal end of the neck axis), ``shaft_low`` and
        ``shaft_high`` (the shaft-axis endpoints); scalars ``head_radius`` (in-plane voxels) and
        ``ccd_projected`` (degrees).
    """
    assert side in ['left', 'right'], 'Side must be either "left" or "right"'
    frame_image = mirror_image_left_right(hip_image) if side == 'right' else hip_image
    r, head, neck, low, high = _ccd_landmark_search(frame_image, None, segmentation_label, isotropic, x_ratio)
    ccd, ccd_projected = _ccd_angles(head, neck, low, high)

    points_index = {name: np.array(point, dtype=float) for name, point in
                    (('head_center', head), ('neck_center', neck), ('shaft_low', low), ('shaft_high', high))}
    points_physical = {name: _index_to_physical(frame_image, point) for name, point in points_index.items()}
    return HipLandmarks(values={side: ccd}, points_index=points_index, points_physical=points_physical,
                        scalars={'head_radius': float(r), 'ccd_projected': ccd_projected})


def calculate_ccd_ct(femur_image: Segmentation, side: str = 'left', segmentation_label: int = 1, plot: bool | pv.Plotter = False) -> Tuple[float, float]:
    """
    Calculate the CCD angle from a whole-leg CT segmentation mask using PCA for the femoral shaft axis.
    :param femur_image: A segmentation mask of the whole leg.
    :param side: The side of the image (not patient!), either 'left' or 'right'.
    :param segmentation_label: The label of the femur in the segmentation mask.
    :param plot: Whether to plot the results (on a right image half, of the reflected leg -- see below).
    :return: The actual and projected CCD angle.

    As in :func:`calculate_ccd`, a right image half is measured through the left-side code, which
    makes the two sides mirror-equivariant by construction. Here it must be a *reflection*, not a
    mirror: the CT landmark code reads physical directions (which physical x is lateral, via
    ``get_femoral_head_center_ct`` and the neck half-space), so it needs the mirror-twin leg, not a
    relabelled one. A reflection is an isometry, so the angle it returns is the leg's own angle; only
    the ``plot`` overlays land at the mirrored physical position (still coloured by the reported
    ``side``).

    Without this, measuring a half directly and measuring its mirror disagreed by a median
    0.85-1.02 degrees (p90 1.6, max 3.1) over the 46 NMDID verification-sample legs, i.e. larger
    than on the MRI path. The reported right-side CCD rose by a median 0.80 degrees (range -0.88 to
    +3.14), so the CT right side had been reading systematically low.
    """
    assert side in ['left', 'right'], 'Side must be either "left" or "right"'

    if side == 'right':  # measure the reflection of a left leg with the left-side code (see below)
        femur_image = reflect_image_left_right(femur_image)
    search_side = 'left'  # the landmark searches only ever see a left leg

    r, femoral_head_center = get_femoral_head_center_ct(femur_image, segmentation_label, search_side)
    femoral_neck_points, femoral_neck_center = get_femoral_neck_center_ct(femur_image, (r, femoral_head_center), segmentation_label, search_side)
    shaft_axis_low, shaft_axis_high = get_femoral_shaft_axis_ct(femur_image, segmentation_label=segmentation_label)

    neck_vector = femoral_neck_center - femoral_head_center
    shaft_vector = shaft_axis_high - shaft_axis_low

    ccd = calculate_angle_between_vectors(neck_vector.astype('float32'), shaft_vector.astype('float32'))
    ccd = 180 - ccd if ccd < 90 else ccd

    femoral_neck_center_projected = np.array([femoral_neck_center[0], 0, femoral_neck_center[2]])
    femoral_head_center_projected = np.array([femoral_head_center[0], 0, femoral_head_center[2]])
    shaft_axis_high_projected = np.array([shaft_axis_high[0], 0, shaft_axis_high[2]])
    shaft_axis_low_projected = np.array([shaft_axis_low[0], 0, shaft_axis_low[2]])

    neck_vector_projected = femoral_neck_center_projected - femoral_head_center_projected
    shaft_vector_projected = shaft_axis_high_projected - shaft_axis_low_projected
    ccd_projected = calculate_angle_between_vectors(neck_vector_projected.astype('float32'),
                                                    shaft_vector_projected.astype('float32'))

    ccd_projected = 180 - ccd_projected if ccd_projected < 90 else ccd_projected

    if plot:
        point_cloud = np.argwhere(femur_image.array == segmentation_label).astype(np.float32)
        point_cloud = np.array([femur_image.transform_index_to_physical_point(x) for x in point_cloud])

        plot.add_mesh(pv.PolyData(point_cloud.astype(np.float32)), color=('g' if side == 'left' else 'y'), opacity=.1)
        plot.add_mesh(pv.PolyData(femoral_neck_points.astype(np.float32)), color='r')
        plot.add_mesh(pv.Sphere(r, femoral_head_center), color='c', opacity=.3)
        plot.add_lines(np.array([femoral_head_center, femoral_neck_center + 2 * neck_vector]), color='r')
        plot.add_lines(np.array([shaft_axis_high, shaft_axis_low]), color='r')
        plot.enable_eye_dome_lighting()

    return ccd, ccd_projected

def calculate_anteversion(segmentation_mask: Image, side: str = 'left', segmentation_label: int = 1, isotropic: bool = False, x_ratio: Optional[float] = None, plot: Tuple[plt.Axes, plt.Axes] | bool = False) -> float:
    """
    Calculate the femoral neck anteversion (signed proximal neck angle).

    This is the proximal half of the femoral torsion: the acute angle between the
    femoral neck axis (Murphy reference line) and the medial-lateral axis, signed
    negative when the neck end is anterior to the femoral head centre. It uses the same
    reference line as :func:`morphometry.measurements.femur.calculate_femoral_torsion`, but not its
    angle composition: the torsion is a signed, rotation-invariant angle between the neck axis and
    the posterior condylar line, whereas this is the folded neck angle against the image x-axis.
    :param segmentation_mask: An Image of the proximal-femur segmentation mask.
    :param side: Side of the image (not patient!), either 'left' or 'right'.
    :param segmentation_label: The label of the femur in the segmentation mask.
    :param isotropic: Whether the image has isotropic voxels.
    :param x_ratio: Slice-thickness correction (slice spacing in in-plane voxels). ``None`` derives it
        from the image, ``spacing_z / spacing_x``. It used to be hard-coded to 1, which is wrong on
        anisotropic data; the value is inert on the data measured so far, because since the head
        centre became a consensus fit in millimetres, ``x_ratio`` only bounds the femoral-head slab
        walk, and that bound does not bite on the Augsburg (10 mm) or NaKo (isotropic) hips.
    :param plot: A pair of matplotlib Axes to draw the reference line on, or False.
    :raises ValueError: If the image's in-plane voxel spacing is anisotropic. The neck angle is a
        pure axial-plane *index* angle (``_proximal_angle`` after the z coordinates are aligned),
        so unequal in-plane voxel edges shear it -- and, unlike the two-line torsion angles, a
        single-line angle against the image x-axis takes that shear with no cancellation at all.
        See :func:`morphometry.geometry.validate_in_plane_isotropy`; every dataset this has run
        on (NaKo 1.0 mm isotropic, Augsburg 1.09375 mm square) satisfies it.
    :return: The anteversion angle in degrees.
    """
    # TODO revise: the anteversion convention here is provisional.
    G.validate_side(side)
    G.validate_in_plane_isotropy(segmentation_mask.spacing, 'anteversion hip image')

    spacing = np.abs(np.asarray(segmentation_mask.spacing, dtype=float))
    if x_ratio is None:
        x_ratio = float(spacing[2] / spacing[0])

    hip_start, hip_end = get_proximal_reference_line(
        segmentation_mask, side=side, method='murphy', segmentation_label=segmentation_label,
        isotropic=isotropic, x_ratio=x_ratio)[:2]
    fhc_layer = hip_start[2]
    hip_start[2] = hip_end[2]  # align axial coordinate

    angle = _proximal_angle(hip_start, hip_end, side)
    if hip_end[1] - hip_start[1] < 0:  # neck end anterior to head centre -> negative
        angle = -angle

    if plot is not False:
        plot[0].imshow(segmentation_mask.array[:, :, int(hip_start[2])].T, cmap='gray')
        tmp = segmentation_mask.array[:, :, int(round(fhc_layer))].copy().T
        tmp = np.where(tmp == 0, np.nan, tmp)
        plot[0].imshow(tmp, alpha=.5)
        plot[0].plot([hip_start[0], hip_end[0]], [hip_start[1], hip_end[1]], 'r-')
        plot[0].set_aspect('equal')

        plot[1].imshow(segmentation_mask.array[:, int(round(hip_end[1]))].T)
        plot[1].plot([hip_start[0], hip_end[0]], [fhc_layer, hip_end[2]], 'r')
        # plot[1].set_aspect(x_ratio)

    return angle


# Below this axial length (in voxels) the two femoral head centres are treated as coinciding in the
# axial plane, so the inter-head line has no direction and the x-axis fallback is used. It is a
# numerical-degeneracy guard, not a tuned parameter: two real head centres sit ~150-200 voxels apart.
_HEAD_LINE_MIN_AXIAL_LENGTH = 1e-6

# Exceptions a failed Murphy landmark search raises (missing lesser trochanter, empty slices, the
# neck-base distance guard, ...). One side failing must not take the other side with it.
_LANDMARK_ERRORS = (ValueError, RuntimeError, AssertionError, IndexError)


def _head_line_antetorsion(left_head: np.ndarray, left_base: np.ndarray, right_head: np.ndarray,
                           right_base: np.ndarray,
                           reference: Optional[np.ndarray] = None) -> Tuple[float, float]:
    """
    Compose the signed antetorsion of both image halves against a common reference line.

    Per side the angle is :func:`morphometry.geometry.signed_axial_angle` from the reference line to
    the Murphy neck axis (passed as ``head - base``; the fold into (-90, 90] makes its direction
    irrelevant), in the axial (x, y) plane only (every z component is ignored). Positive = antetorsion (neck turned anteriorly), negative = retrotorsion:
    the sign of :func:`calculate_anteversion` and of the femoral torsion. With the reference equal to
    the image x-axis ``[1, 0, 0]`` the left value equals :func:`calculate_anteversion`'s for any neck
    axis whose head centre is medial of its base (the anatomical case).

    The default reference is the inter-head line ``left_head - right_head``; since only directions
    enter, both values are then invariant to an in-plane rotation of the whole pelvis in the scanner,
    which the x-axis reference is not. ``side='right'`` negates x inside ``signed_axial_angle``, so a
    mirrored pelvis gives the two values swapped.
    :param left_head: Left (image-side) femoral head centre, parent-frame voxel index.
    :param left_base: Left Murphy neck base, parent-frame voxel index.
    :param right_head: Right (image-side) femoral head centre, parent-frame voxel index (i.e. the
        right half's own index already shifted by the left half's width on x).
    :param right_base: Right Murphy neck base, parent-frame voxel index.
    :param reference: The reference line vector, or ``None`` for the inter-head line. The x-axis
        fallback passes ``np.array([1., 0., 0.])``. The line is undirected (the fold makes its
        sign irrelevant).
    :return: ``(left, right)`` signed antetorsion angles in degrees, each in (-90, 90].
    """
    if reference is None:
        reference = np.asarray(left_head, dtype=float) - np.asarray(right_head, dtype=float)
    left = G.signed_axial_angle(reference, np.asarray(left_head, dtype=float) - left_base, 'left')
    right = G.signed_axial_angle(reference, np.asarray(right_head, dtype=float) - right_base, 'right')
    return left, right


def get_anteversion_head_line_landmarks(segmentation_mask: Image, segmentation_label: int = 1,
                                        isotropic: bool = False,
                                        x_ratio: Optional[float] = None) -> HipLandmarks:
    """
    The landmarks of the head-line antetorsion (``calculate_anteversion_head_line``) and its values.

    Holds the landmark search, the reference-line choice (inter-head line or the x-axis fallback) and
    the angle composition of :func:`calculate_anteversion_head_line`, which reads its result from
    here, so ``(values['left'], values['right'], scalars['reference'])`` is exactly what it returns.
    See that function for the measurement and the two fallback cases.

    Unlike the per-half getters (``get_ccd_landmarks``), this one takes the whole two-sided hip, so
    its point keys carry the image side as a prefix. Every point is in the **parent** index frame of
    ``segmentation_mask`` (a right-half landmark is the right half's own index shifted by the left
    half's width on x), which is the frame the angles are composed in; ``points_physical`` are the
    same points converted with ``segmentation_mask``. A side whose landmark search failed has value
    ``np.nan`` and no point keys.
    :param segmentation_mask: An Image of the whole (two-sided) hip segmentation mask, in LPI.
    :param segmentation_label: The label of the femur in the segmentation mask.
    :param isotropic: Whether the image has isotropic voxels (NaKo: ``True``).
    :param x_ratio: Slice-thickness correction (slice spacing in in-plane voxels), passed to the
        landmark search. ``None`` derives it from the image, ``spacing_z / spacing_x``.
    :raises ValueError: If the in-plane voxel spacing is anisotropic, or if the landmark search fails
        on both sides.
    :return: A ``HipLandmarks`` with ``values['left']`` / ``values['right']`` = the signed antetorsion
        in degrees of the two **image** halves (``np.nan`` for a failed side); points
        ``left_head_center``, ``left_neck_base``, ``right_head_center``, ``right_neck_base`` (the
        Murphy head centre and neck base per side, parent index frame; a failed side's are absent);
        scalar ``reference``, ``'head_line'`` or ``'x_axis'``.
    """
    G.validate_in_plane_isotropy(segmentation_mask.spacing, 'anteversion (head line) hip image')

    spacing = np.abs(np.asarray(segmentation_mask.spacing, dtype=float))
    if x_ratio is None:
        x_ratio = float(spacing[2] / spacing[0])

    left_image, right_image = split_image_left_right(segmentation_mask)
    offset = np.array([left_image.array.shape[0], 0., 0.])  # right-half index -> parent index

    landmarks = {}  # side -> (head centre, neck base) in the parent index frame
    failures = {}  # side -> the exception that ended its landmark search
    for side, half, shift in (('left', left_image, np.zeros(3)), ('right', right_image, offset)):
        try:
            head, base = get_proximal_reference_line(half, side=side, method='murphy',
                                                     segmentation_label=segmentation_label,
                                                     isotropic=isotropic, x_ratio=x_ratio)[:2]
        except _LANDMARK_ERRORS as exc:
            failures[side] = exc
            continue
        head, base = np.asarray(head, dtype=float) + shift, np.asarray(base, dtype=float) + shift
        if not (np.all(np.isfinite(head)) and np.all(np.isfinite(base))):
            # a NaN landmark would slip through the degeneracy check (NaN < tol is False) and be
            # labelled 'head_line'; treat it as a failed side instead
            failures[side] = ValueError(f'non-finite Murphy landmark (head {head}, base {base})')
            continue
        landmarks[side] = (head, base)

    if not landmarks:
        raise ValueError(f'anteversion (head line): Murphy landmarks failed on both sides '
                         f'(left: {failures["left"]!r}; right: {failures["right"]!r}).')

    x_axis = np.array([1., 0., 0.])
    if failures:
        failed = next(iter(failures))
        logger.warning('anteversion (head line): Murphy landmarks failed on the %s side (%r); '
                       'measuring the other side against the image x-axis.', failed, failures[failed])
        reference_vector, reference = x_axis, 'x_axis'
    else:
        head_line = landmarks['left'][0] - landmarks['right'][0]
        if np.linalg.norm(head_line[:2]) < _HEAD_LINE_MIN_AXIAL_LENGTH:
            logger.warning('anteversion (head line): the two femoral head centres coincide in the '
                           'axial plane; measuring both sides against the image x-axis.')
            reference_vector, reference = x_axis, 'x_axis'
        else:
            reference_vector, reference = head_line, 'head_line'

    # a missing side gets placeholder landmarks whose angle is discarded below
    placeholder = (np.zeros(3), -x_axis)
    left_head, left_base = landmarks.get('left', placeholder)
    right_head, right_base = landmarks.get('right', placeholder)
    left, right = _head_line_antetorsion(left_head, left_base, right_head, right_base,
                                         reference=reference_vector)
    values = {'left': left if 'left' in landmarks else np.nan,
              'right': right if 'right' in landmarks else np.nan}

    points_index = {}
    for side, (head, base) in landmarks.items():
        points_index[f'{side}_head_center'] = np.array(head, dtype=float)
        points_index[f'{side}_neck_base'] = np.array(base, dtype=float)
    points_physical = {name: _index_to_physical(segmentation_mask, point)
                       for name, point in points_index.items()}
    return HipLandmarks(values=values, points_index=points_index, points_physical=points_physical,
                        scalars={'reference': reference})


def calculate_anteversion_head_line(segmentation_mask: Image, segmentation_label: int = 1,
                                    isotropic: bool = False, x_ratio: Optional[float] = None,
                                    plot: plt.Axes | bool = False) -> Tuple[float, float, str]:
    """
    Calculate the femoral antetorsion of both sides against the line through both femoral head centres.

    A variant of :func:`calculate_anteversion` for the NaKo hips. The NaKo reference readers measure
    the Murphy neck axis against the line connecting the left and right femoral head centres;
    :func:`calculate_anteversion` measures the same axis against the image x-axis, so a pelvis
    rotated in the scanner enters its value but not the readers'. Here both halves' Murphy lines
    (head centre and neck base, from :func:`morphometry.femur.get_proximal_reference_line`) are
    mapped into the parent index frame (right half: ``+ left_half.shape[0]`` on x) and composed by
    :func:`_head_line_antetorsion` against ``left_head - right_head``, axial plane only. The head
    centres of the reference line are the same landmarks that start the neck axes.

    **Fallback to the image x-axis.** When the inter-head line cannot be established, every side
    whose own landmarks succeeded is measured against ``[1, 0, 0]`` -- the reference of
    :func:`calculate_anteversion`, whose value it then reproduces -- and ``reference`` is returned as
    ``'x_axis'`` so a fallback value is never silently mixed with head-line values. Two cases:

    * one side's landmark search fails (raises, or returns a non-finite landmark): that side is
      ``np.nan``, the other side uses the x-axis;
    * the two head centres coincide in the axial plane (axial distance below
      ``_HEAD_LINE_MIN_AXIAL_LENGTH`` voxels): both sides use the x-axis.

    Each fallback logs a WARNING naming its reason. Both sides failing raises ``ValueError``.

    A right image half is handled by ``get_proximal_reference_line``'s own reflection (no right-side
    landmark branch here), so a reflected pelvis gives the two values swapped.

    The landmarks and values come from :func:`get_anteversion_head_line_landmarks`; this function
    only adds the plot.
    :param segmentation_mask: An Image of the whole (two-sided) hip segmentation mask, in LPI.
    :param segmentation_label: The label of the femur in the segmentation mask.
    :param isotropic: Whether the image has isotropic voxels (NaKo: ``True``).
    :param x_ratio: Slice-thickness correction (slice spacing in in-plane voxels), passed to the
        landmark search. ``None`` derives it from the image, ``spacing_z / spacing_x``, as
        :func:`calculate_anteversion` does.
    :param plot: A matplotlib Axes, or False. Given an Axes, the axial slice at the mean head-centre
        height is drawn with both neck axes (red) and the reference line (cyan: inter-head line,
        yellow dashed: x-axis fallback).
    :raises ValueError: If the in-plane voxel spacing is anisotropic (the angle is composed from voxel
        indices; see :func:`morphometry.geometry.validate_in_plane_isotropy`), or if the landmark
        search fails on both sides.
    :return: ``(left, right, reference)``: the signed antetorsion in degrees of the left and right
        **image** halves (left = patient right; positive = antetorsion, ``np.nan`` for a side whose
        landmarks failed) and the reference used, ``'head_line'`` or ``'x_axis'``.
    """
    landmarks = get_anteversion_head_line_landmarks(segmentation_mask, segmentation_label=segmentation_label,
                                                    isotropic=isotropic, x_ratio=x_ratio)
    left, right = landmarks.values['left'], landmarks.values['right']
    reference = landmarks.scalars['reference']

    if plot is not False:
        sides = [s for s in ('left', 'right') if f'{s}_head_center' in landmarks.points_index]
        heads = [landmarks.points_index[f'{s}_head_center'] for s in sides]
        layer = int(round(float(np.mean([h[2] for h in heads]))))
        plot.imshow(segmentation_mask.array[:, :, layer].T, cmap='gray')
        for s in sides:
            head, base = landmarks.points_index[f'{s}_head_center'], landmarks.points_index[f'{s}_neck_base']
            plot.plot([base[0], head[0]], [base[1], head[1]], 'r-')
        if reference == 'head_line':
            left_head, right_head = heads
            plot.plot([left_head[0], right_head[0]], [left_head[1], right_head[1]], 'c-')
        else:
            y = float(np.mean([h[1] for h in heads]))
            plot.plot([0, segmentation_mask.array.shape[0] - 1], [y, y], 'y--')
        plot.set_title(f'Antetorsion ({reference}): left {left:.1f}°, right {right:.1f}°')
        plot.set_aspect('equal')

    return left, right, reference

def _reslice_femoral_neck_section(femur: np.ndarray, head_center: np.ndarray, neck_center: np.ndarray,
                                  rotation_angle: float,
                                  plane_rotation: float = 0.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sample the oblique section through the femoral neck axis on a grid anchored to the head centre.

    The alpha angle is read in the plane that contains the femoral neck axis: the mask is turned
    about the coronal axis by ``rotation_angle`` until the neck axis lies in a fixed-z section,
    and the section is then the femoral head and neck in profile. This resamples that section
    **directly**, which is what makes the measurement independent of where the anatomy sits in
    the array.

    What it replaced, and why: the section used to be obtained by rotating the whole volume with
    ``scipy.ndimage.rotate(mask, axes=(0, 2), angle=rotation_angle, reshape=True, order=0)`` and
    slicing the result, with the head and neck landmarks transported through the same rotation by
    painting a 3x3x3 cube, rotating it, re-centroiding and rounding. ``reshape=True`` rotates
    about the **input array's centre** and sizes the output to fit, so both the sampling grid and
    the transported landmarks moved with the array bounds rather than with the anatomy: over the
    120 NaKo sample halves, padding the array by (3, 0, 2) voxels (which leaves every voxel's
    physical position untouched) reproduced the resampled slice exactly on only 2 of 120 and the
    contour on 13 of 120, and moved the end-to-end angle on 120 of 120, by a median 0.75, p90 3.10
    and up to 7.32 degrees. The upstream was already clean -- the head radius and the rotation angle were
    exact on all 120 -- so the whole defect lay in this read-out.

    The grid is anchored to the (float) head centre and sized from the **anatomy's** own extent,
    never from the array's. With ``theta = rotation_angle``, one step along output axis 0 is the
    input-space offset ``u = (cos theta, 0, -sin theta)`` and one step along output axis 1 is
    ``v = (0, 1, 0)``; the unused section normal is ``(sin theta, 0, cos theta)``. That sense (and
    not its opposite) is the one ``scipy.ndimage.rotate(axes=(0, 2))`` applies -- verified by
    reproducing all 53 slices of a ``rotate(..., angle=37.0, reshape=True, order=0)`` of an
    asymmetric phantom bitwise with ``map_coordinates`` on these offsets. Sample ``i, j`` therefore
    reads the input at ``head_center + (i - Ru) * u + (j - Rv) * v``, so translating the array
    translates ``head_center`` by the same shift and every sample lands on the same anatomy at the
    same ``(i, j)``.

    **How strong that invariance is, stated precisely.** It is *bitwise* on everything measured
    (120 of 120 NaKo halves and 100 of 100 Augsburg halves, every probe, 0.000e+00), but it is not
    structurally guaranteed the way task #5's condylar divider was: that one translated an integer
    index, this one translates a float. The head centre is not exactly translation-equivariant
    either -- it moves up to 5.19e-11 voxels beyond the pad -- so the margin is that the closest a
    sampled coordinate comes to an ``order=0`` rounding boundary, over the whole cohort, is
    1.248e-06, about 2.4e4 times that noise. Extrapolated to the 30,407-case NaKo cohort that is
    roughly 1e3 of headroom, not 1e8: probabilistically safe, not provable. One mode would fail
    *globally* rather than one cell at a time: because ``v = (0, 1, 0)``, every sampled y
    coordinate shares ``frac(head_y)``, so a head centre whose y fraction sat within noise of 0.5
    would tie the whole window at once. The cohort minimum of ``|frac(head_y) - 0.5|`` is 0.051
    over 16 halves, so it is not a live concern, but it is the one to watch.

    The one place the sampling deliberately differs from the ``rotate`` call is its boundary mode:
    see the comment at the ``map_coordinates`` call. ``rotate``'s default ``mode='constant'``
    discards the outer half voxel of every axis, which is itself a dependence on where the array
    ends, so this uses ``'grid-constant'``. **That is a stated exception to "preserves the
    pre-change construction", and the only one**: the two sample identically except where the
    anatomy reaches within half a voxel of the array border, which is exactly the band in which
    the shipped construction was wrong. (Measured on a corner phantom: identical on all 22,644
    samples strictly inside the domain, differing at 6 of 8 angles in the border band.) It is why
    the bitwise reproduction above is checked on a phantom whose anatomy does not touch the
    border.

    ``Ru, Rv`` are chosen so that the window covers every femur voxel's projection with a
    one-voxel zero margin all round, which keeps ``utils.get_contour`` (a ``binary_erosion`` with
    the default ``border_value=0``) from reading the window border as contour. One voxel is
    enough: ``order=0`` rounds each input coordinate to the nearest voxel, so a sample that
    returns a mask voxel is within half a voxel of it on every axis and therefore within
    ``0.5 * (|cos theta| + |sin theta|) <= 0.708`` of it along ``u`` and within 0.5 along ``v``.
    The head centre lands on the integer cell ``(Ru, Rv)`` by construction, so every comparison
    the caller makes against it (anterior/posterior split, the lateral restriction, the circle-fit
    band) works in window coordinates unchanged.

    :param femur: A binary 3D mask of the proximal femur (1 inside the bone, 0 outside), in the
        caller's index frame.
    :param head_center: The femoral head centre as a continuous voxel index ``(x, y, z)``.
    :param neck_center: The femoral neck centre as a continuous voxel index ``(x, y, z)``.
    :param rotation_angle: The rotation about the coronal axis, in degrees, that brings the neck
        axis into the section (the unsigned 3D angle between the neck axis and ``-ex``; see
        :func:`calculate_alpha_angle`).
    :return: ``(section, head_cell, neck_cell)`` -- the resampled 2D section indexed as
        ``(rotated x, y)``, the head centre's integer cell ``(Ru, Rv)``, and the neck centre's
        **continuous** cell in the same frame. The neck cell is deliberately not rounded: nothing
        indexes an array with it (it is used only as the direction ``neck_cell - circle_centre``),
        and the repo's rule is that only index coordinates that actually index an array are
        rounded.
    :raises ValueError: If ``femur`` holds no voxel, so the section has no extent to cover.
    """
    theta = np.deg2rad(float(rotation_angle))
    u = np.array([np.cos(theta), 0.0, -np.sin(theta)])
    v = np.array([0.0, 1.0, 0.0])
    # `plane_rotation` turns the section plane about the neck axis -- i.e. about `u`, which the
    # `rotation_angle` above has aligned with the neck -- so it selects the RADIAL POSITION of the
    # plane. At the default 0.0, `v` is exactly `(0, 1, 0)` and every coordinate below is bitwise
    # what the single-position construction produced; this is why the default is a float literal
    # and not an `if`, and why no test of the shipped path needed changing.
    #
    # The published alpha angle is read from a RADIAL SERIES and reported as the maximum over it
    # (the angle is highest antero-superiorly), where this function has always sampled one
    # position. Measured over 20 NaKo cases at 15 deg steps from -60 to +60, the anterior mean runs
    # 30.26 to 45.03 deg and the posterior the other way, and the per-half maximum lifts the
    # anterior mean by ~18 deg -- most of the gap to the published asymptomatic 54.1 +- 5.1. See
    # CLAUDE.md for that measurement and its four caveats.
    #
    # The MECHANISM is here and tested; the REDUCTION is deliberately not. Whether to report the
    # maximum (clinical convention), and over what angular range, is a definitional choice that
    # changes what the returned pair means -- the anterior and posterior angles peak at opposite
    # ends of the sweep, so a per-angle maximum returns two numbers measured in different planes.
    # That is the caller's decision, so this exposes the position and no policy.
    if plane_rotation:
        v = np.cos(plane_rotation) * v + np.sin(plane_rotation) * np.cross(u, v)

    head = np.asarray(head_center, dtype=float)
    neck = np.asarray(neck_center, dtype=float)

    voxels = np.argwhere(femur > 0)
    if voxels.size == 0:
        raise ValueError('alpha angle: the femur mask is empty, so the neck section has no extent.')

    # the anatomy's extent in the section frame, relative to the head centre. Differenced before
    # the projection, not as a difference of two dot products of magnitude ~100-200 voxels: it is
    # algebraically the same and costs nothing, and it keeps the one quantity a rounding boundary
    # could in principle be decided by as clean as the sample coordinates themselves
    offsets = voxels.astype(float) - head[None, :]
    du = offsets @ u
    # `offsets @ v`, not `offsets[:, 1]`: the shortcut was valid only while `v` was exactly
    # `(0, 1, 0)`, and with a non-zero `plane_rotation` it sizes the window along the WRONG
    # direction, so the section reaches the border and the function's own margin assertion fires.
    # At `plane_rotation = 0` the two are identical -- `v` is `(0, 1, 0)` and the dot product
    # selects column 1 -- so the default path is unchanged bitwise. (Found by that assertion, which
    # is why it is an assert and not a comment.)
    dv = offsets @ v

    # one voxel of zero margin on every side; >= 1 cell between the head centre and the border so
    # the head cell is always inside the window even if the centre were to fall outside the bone
    r_u = int(np.ceil(max(1.0, 1.0 - du.min())))
    r_v = int(np.ceil(max(1.0, 1.0 - dv.min())))
    n_u = r_u + int(np.ceil(max(1.0, du.max() + 1.0))) + 1
    n_v = r_v + int(np.ceil(max(1.0, dv.max() + 1.0))) + 1

    i, j = np.meshgrid(np.arange(n_u), np.arange(n_v), indexing='ij')
    coords = (head[None, :]
              + (i.ravel() - r_u)[:, None] * u[None, :]
              + (j.ravel() - r_v)[:, None] * v[None, :])
    # 'grid-constant', not 'constant': scipy's 'constant' returns cval for any coordinate outside
    # [0, n - 1], i.e. it drops the outer half voxel at both ends of every axis, which makes the
    # sample depend on where the array happens to end -- the very defect this function exists to
    # remove. It was reached on real data: on PA000668 image-right (12 slices) the section's plane
    # runs through z = 11.26, so a whole column of the femur read as background until 3 empty
    # slices were appended, which moved the alpha angle by 14.98 degrees. 'grid-constant' treats
    # the domain as [-0.5, n - 0.5], so a sample within half a voxel of a real voxel reads it
    # whether or not the array continues past it.
    section = map_coordinates(femur, coords.T, order=0, mode='grid-constant', cval=0).reshape(i.shape)

    # the margin is load-bearing, so it is checked rather than argued: a mask voxel on the window
    # border would be reported as contour by ``get_contour``'s ``binary_erosion`` (border_value=0)
    # and invent a straight edge for the circle fit. With no margin at all a voxel reaches the
    # border on 37 of the 120 NaKo halves; with this one, on none.
    assert not (section[0].any() or section[-1].any() or section[:, 0].any() or section[:, -1].any()), (
        'alpha angle: the resliced section reaches the window border, so the contour would be '
        'invented by the erosion; the window margin is wrong.')

    head_cell = np.array([r_u, r_v])
    # Both are unit vectors, so each dot product IS the coordinate along that basis vector. The
    # second component was `neck[1] - head[1]` with the comment "v is axis 1 exactly", which held
    # only while `plane_rotation` did not exist; it is identical to `(neck - head) @ v` at the
    # default and wrong for any other radial position, which left the neck cell un-rotated while
    # the section was rotated. The second of two such shortcuts; see `dv` above.
    neck_cell = np.array([r_u + float((neck - head) @ u), r_v + float((neck - head) @ v)])
    return section, head_cell, neck_cell


def calculate_alpha_angle(segmentation_mask: Image | np.ndarray, side: str = 'left', segmentation_label: int = 1, isotropic: bool = False, x_ratio: float = 1, plot: plt.Axes | bool = False, spacing: Optional[Sequence[float]] = None, plane_rotation: float = 0.0) -> Tuple[float, float]:
    """
    Calculate the alpha angle from the femoral head center and the femoral neck transition.

    The femoral head and neck are brought into profile by turning the mask about the coronal axis
    until the femoral neck axis lies in a fixed-z section (see
    :func:`_reslice_femoral_neck_section`, which samples that section directly rather than
    rotating the volume). A circle is then fitted to the head contour of the section and the two
    angles are measured at its centre, from the neck axis to the first contour point lateral of
    the centre that leaves the fitted circle by more than ``tol``, anteriorly and posteriorly.

    **Index-frame invariant as of this change, but still index-space.** The section used to be
    read off a ``scipy.ndimage.rotate(..., reshape=True)`` resampling, which rotates about the
    array's centre, so the measurement depended on where the hip sat in the array: over the 120
    NaKo sample halves it was exact on **0 of 120** under a (3, 0, 2) pad (median 0.75, max 7.32
    degrees), 0 of 120 under a (1, 1, 1) pad and 0 of 120 under a pad at the *high* end, which
    changes no anatomy index at all. It is now exact on 120 of 120 under all three, and on the
    non-isotropic Augsburg path (100 reader-study halves, no production caller) on 0 of 100 before
    against 100 of 100 after.

    **What that invariance does and does not cover, attributed.** A crop to the femur's bounding
    box is exact in the two in-plane axes (120 of 120) but not when it also drops empty *slices*
    (12 of 120, against 1 of 120 before). That residue is **entirely upstream**, and the
    attribution is clean: the four quantities this function hands the reslice (head centre, neck
    centre, rotation angle, head radius) are unchanged on exactly those 12 halves, and on those 12
    the angle is bit-identical, 12 of 12 at 0.000e+00; on the 108 where a landmark moved it is
    exact on none. A z-only crop reproduces the 3-axis crop on every statistic to the digit, so
    the slice axis contributes all of it. The cause is ``get_femoral_head_center``'s slab walk,
    which z-scores the per-slice label counts over the *whole array*: each NaKo half is 264 slices
    with the femur in 90-142 of them, so trimming the 122-174 empty slices moves the mean and sd
    enough to change the walk (head centre median 0.265 / max 1.960 voxels, radius median 0.086 /
    max 0.619, rotation angle median 0.278 / max 1.201 degrees). Padding adds zeros to a vector
    already dominated by them, which is why every pad probe is exact. So the claim here is
    invariance under translation, and exactness *given its landmarks* under any crop -- the slab
    walk is a separate concern, with a blast radius far beyond this measurement. **Do not pool values across this change**: every NaKo half moves, by
    a median 0.93 degrees anteriorly (p90 2.80, max 4.48) and 0.87 posteriorly (p90 2.19, max
    6.63), with no half gaining or losing a value and the cohort means essentially unchanged
    (anterior 31.096 -> 31.145, posterior 34.747 -> 34.744).

    What that does **not** fix is the geometry: the rotation and the whole contour construction are
    carried out on voxel *indices*, which is a rotation of the anatomy only on isotropic voxels.
    Hence the spacing guard below -- on anisotropic data this function now refuses to answer rather
    than returning an invariantly sheared number.

    The rotation is driven by the **unsigned** 3D angle between the neck axis and ``-ex``, not by
    the signed angle of the axis's x-z projection, which is what geometrically brings the axis into
    the section. That is deliberate and preserved: on all 120 NaKo halves the projection angle is
    positive (the neck runs supero-medially, ``axis_x < 0 < axis_z``), the over-rotation the y
    component contributes is a median 0.128 and at most 3.94 degrees, and the neck axis's residual
    out-of-plane component after the rotation is a median 0.049 and at most 1.32 voxels -- i.e. the
    section does contain the axis on real anatomy. Changing it would move every value.

    :param segmentation_mask: A segmentation mask of the proximal femur, as an ``Image`` /
        ``Segmentation`` or as a bare array. Passing the image lets the isotropy precondition be
        checked with no extra argument (see ``spacing``); a bare array keeps the old behaviour.
    :param side: Side of the image (not patient!), either 'left' or 'right'. A right half is
        measured as the reversal of a left one, so the construction below is left-side only.
    :param segmentation_label: The label of the femur in the segmentation mask. Note that it is
        used for the head and neck landmarks only: the section's contour is taken from label 1
        regardless, which is the shipped behaviour and a no-op for every caller in the repo (all
        of them pass 1).
    :param isotropic: Whether the image has isotropic voxels.
    :param x_ratio: Slice-axis scale factor for the head and neck landmarks (see
        ``hip.get_femoral_neck_center``; backlog task #6). Given a bare array this function
        cannot know the real spacing: on anisotropic data the head centre falls back to
        ``(1, 1, x_ratio)`` voxels and can sit ~5 mm (max 14) in z from the spacing fit. Harmless
        in production only because the alpha angle's callers are the isotropic NaKo scripts.
    :param plot: Whether to plot the reference lines. An ``Axes`` draws the overlay on it. On a
        right half the section is reversed back for display, so the hip appears in its original
        orientation.
    :param spacing: Voxel spacing in mm along the three index axes, for the isotropy check. An
        explicit value wins over the spacing of an ``Image`` passed as ``segmentation_mask``;
        ``None`` with a bare array means the spacing is unknown and the check is skipped
        silently, exactly as ``geometry.validate_in_plane_isotropy`` does (see
        :func:`morphometry.geometry.validate_isotropy` for why there is no warning). It is not
        forwarded to the head-centre fit, which keeps taking its geometry from ``x_ratio``.
        Placed last, after ``plot``, to match the three sibling entry points task #10 gave the
        same parameter to for the same reason
        (``measurements.knee.calculate_knee_rotation_angle``,
        ``measurements.tibia.calculate_tibial_torsion`` and ``get_tibial_torsion_landmarks``) --
        which also means a caller passing ``plot`` positionally cannot silently bind an ``Axes``
        to it.
    :return: The anterior and posterior alpha angle, in degrees.
    :raises ValueError: If the spacing is known and not isotropic (the index-space rotation would
        shear the anatomy), or if the femur mask is empty.
    """
    assert side in ['left', 'right'], 'Side must be either "left" or "right"'

    mask, image_spacing = mask_and_spacing(segmentation_mask)
    G.validate_isotropy(image_spacing if spacing is None else spacing, 'alpha angle hip mask')

    mask = np.asarray(mask).copy()
    if side == 'right':  # the construction below is written for a left image half
        mask = mask[::-1]

    r, femoral_head_center = get_femoral_head_center(mask, side='left', segmentation_label=segmentation_label, isotropic=isotropic, x_ratio=x_ratio)
    _, femoral_neck_center = get_femoral_neck_center(mask, (r, femoral_head_center), side='left', segmentation_label=segmentation_label, x_ratio=x_ratio)

    neck_axis = femoral_neck_center - femoral_head_center
    sagittal_axis = np.array([-1, 0, 0])
    # coronal_axis = np.array([0, -1, 0])

    rotation_angle = calculate_angle_between_vectors(neck_axis, sagittal_axis)  # to reconstruct the neck axis plane, the mask must be rotated around the coronal axis such that the neck axis aligns with the sagittal axis

    # This hardcoded the label `1` while the head centre above honours `segmentation_label`,
    # so a caller passing any other label got a contour of label 1 against a centre fitted to
    # its own label. Every caller in the repo passes 1, so this is zero-movement; it was left
    # alone in 8d138af only to keep that commit's attribution clean.
    femur = np.where(mask == segmentation_label, 1, 0)
    # the oblique section through the neck axis, sampled on a grid anchored to the head centre
    section, femoral_head_center_rotated, femoral_neck_center_rotated = _reslice_femoral_neck_section(
        femur, femoral_head_center, femoral_neck_center, rotation_angle, plane_rotation)

    contour_points = get_contour_points(section)

    anterior_contour = contour_points[contour_points[:, 1] < femoral_head_center_rotated[1]]
    posterior_contour = contour_points[contour_points[:, 1] > femoral_head_center_rotated[1]]

    anterior_points_sorted = sort_points_clockwise(anterior_contour, femoral_head_center_rotated[:2])
    posterior_points_sorted = sort_points_clockwise(posterior_contour, femoral_head_center_rotated[:2], counter_clockwise=True)

    anterior_points_sorted = sort_points_by_x(anterior_points_sorted, descending=True)
    posterior_points_sorted = sort_points_by_x(posterior_points_sorted, descending=True)

    tol = 2
    band_points = contour_points[contour_points[:, 0] > (femoral_head_center_rotated[0] - .6 * r)]

    center, radius = fit_circle_to_points(band_points)

    # `None` rather than the former ``np.array([0, 0])`` sentinel: that sentinel is a *cell of the
    # window*, so a failed search silently reported the angle to the window's corner instead of to
    # a contour point -- and the corner moved with this change (the reshaped rotation's array
    # corner before, the anatomy-anchored window's corner now), which would have made a silent
    # wrong answer silently different. A ValueError is caught by the per-measurement handlers of
    # the batch scripts and compute_torsion.py and becomes a NaN row. The search predicate itself
    # is untouched: this changes what happens when it finds nothing, never what it finds.
    anterior_point = None
    posterior_point = None

    for p in anterior_points_sorted:
        d = np.linalg.norm(p - center)
        if (1.2 * radius > d > radius + tol) and (p[0] < center[0]):  # restrict the search space to everything lateral of the center
                                                        # should always be < since the image is flipped for right side
            anterior_point = p
            break

    for p in posterior_points_sorted:
        d = np.linalg.norm(p - center)
        if (1.2 * radius > d > radius + tol) and (p[0] < center[0]):  # restrict the search space to everything lateral of the center
                                                        # should always be < since the image is flipped for right side
            posterior_point = p
            break

    for name, point in (('anterior', anterior_point), ('posterior', posterior_point)):
        if point is None:
            raise ValueError(
                f'alpha angle: no {name} contour point leaves the fitted femoral head circle '
                f'(centre {np.round(center, 2).tolist()}, radius {radius:.2f}) by more than '
                f'{tol} voxels while staying inside {1.2:g} radii of it and lateral of the '
                f'centre. The head-neck junction is not resolved in this section, so there is no '
                f'{name} alpha angle to report.')

    neck_axis_rotated = femoral_neck_center_rotated - center
    anterior_axis = anterior_point - center
    posterior_axis = posterior_point - center

    anterior_angle = calculate_angle_between_vectors(neck_axis_rotated.astype('float32'), anterior_axis.astype('float32'))
    posterior_angle = calculate_angle_between_vectors(neck_axis_rotated.astype('float32'), posterior_axis.astype('float32'))

    if plot:
        if side == 'right':
            section = section[::-1]  # flip back for visualisation
            femoral_head_center_rotated = np.array([section.shape[0], 0]) - femoral_head_center_rotated * np.array([1, -1])  # adjust for flipping
            femoral_neck_center_rotated = np.array([section.shape[0], 0]) - femoral_neck_center_rotated * np.array([1, -1])  # adjust for flipping
            anterior_point = np.array([section.shape[0], 0]) - anterior_point * np.array([1, -1])  # adjust for flipping
            posterior_point = np.array([section.shape[0], 0]) - posterior_point * np.array([1, -1])  # adjust for flipping
            center = np.array([section.shape[0], 0]) - center * np.array([1, -1])  # adjust for flipping
            # the circle-fit band was the one overlay the shipped branch forgot to flip, so it was
            # drawn mirrored against the image on every right half. Plot-only: no value reads it.
            band_points = np.array([section.shape[0], 0]) - band_points * np.array([1, -1])

        plot.imshow(section.T, cmap='gray')
        plot.scatter(band_points[:, 0], band_points[:, 1], s=1, c='y')
        plot.plot([center[0], femoral_neck_center_rotated[0]], [center[1], femoral_neck_center_rotated[1]], 'r-')
        plot.plot([center[0], anterior_point[0]], [center[1], anterior_point[1]], 'g-')
        plot.plot([center[0], posterior_point[0]], [center[1], posterior_point[1]], 'b-')
        plot.add_patch(plt.Circle(femoral_head_center_rotated[:2], r, color='b', fill=False))
        plot.add_patch(plt.Circle(center, radius, color='r', fill=False))
        plot.set_aspect('equal')

    # A plausibility check, not a tuned gate: the alpha angle is the angle at the fitted head
    # centre between the neck axis and the point where the contour leaves the fitted circle, so on
    # valid (isotropic) input it cannot be <= 0 or >= 90 degrees. Returning such a value is worse
    # than raising, because nothing downstream can tell it from a measurement: over a stratified
    # 3000-case NaKo sample **7 of 5980** resolving halves came back outside (0, 90) -- all seven
    # at or above 90 degrees, up to 99.44 -- and those rows entered the cohort table
    # indistinguishable from sound ones. Be precise about the scope: a further **8** halves are
    # *implausible* without being *impossible* (e.g. 84.52 and 79.37 degrees, or an anterior of
    # 0.003 that prints as 0.00), and this check deliberately does NOT catch them, because
    # separating them from real anatomy needs a threshold fitted to a cohort. So the 15 implausible
    # halves recorded in CLAUDE.md split 7 impossible / 8 merely extreme, and only the first group
    # is refused here. `ValueError` specifically, so the batch scripts' and
    # `compute_torsion.py`'s per-measurement handlers record a NaN row rather than aborting the run.
    # NO THRESHOLD IS FITTED HERE: 0 and 90 are properties of the construction, not of a cohort,
    # which is why this is separable from the open question of the measurement's absolute level
    # (~31/35 degrees against a published asymptomatic 54.1 +- 5.1) -- see CLAUDE.md. A
    # head-RADIUS plausibility check would catch a different subset and does need a threshold, so
    # it is deliberately not bundled in.
    for name, angle in (('anterior', anterior_angle), ('posterior', posterior_angle)):
        if not 0.0 < angle < 90.0:
            raise ValueError(f'alpha angle: the {name} angle came out at {angle:.4f} degrees, '
                             f'which the construction cannot produce (it must lie strictly '
                             f'between 0 and 90); the landmarks or the head fit are degenerate.')

    return anterior_angle, posterior_angle


def get_acetabular_anteversion_landmarks(hip_image: Segmentation, femur_label: int = 1, acetabulum_label: int = 3,
                                         isotropic: bool = False, ct: bool = False,
                                         acetabulum_radius_factor: float = 0.) -> HipLandmarks:
    """
    The landmarks of the acetabular anteversion (``calculate_acetabular_anteversion``) and its values.

    Holds the landmark search and the angle composition of :func:`calculate_acetabular_anteversion`,
    which reads its result from here, so ``(values['left'], values['right'])`` is exactly what it
    returns. Per image half the femoral head centre is found, both rims are read on one axial slice
    (``slice_index``, midway between the two head-centre slices) as the posterior (p1) and anterior
    (p2) rim points, and the version is the angle between the rim line ``p1 - p2`` and the
    perpendicular from p1 onto the inter-head line, in the axial (index x-y) plane, folded to
    [0, 90].

    Like the other whole-hip getters (``get_anteversion_head_line_landmarks``) the point keys carry
    the image side as a prefix, but every point here is in its **own half's** index frame (the frame
    of ``split_image_left_right``'s half, i.e. a right-side point is *not* shifted by the left half's
    width), and ``points_physical`` converts each with that half's ``Image``, so both sides land where
    the anatomy is in world mm. The inter-head line the value uses is composed in the parent frame
    (the right head centre shifted by the left half's width on x).

    The ``ct=True`` and ``acetabulum_radius_factor > 0`` paths (whole-leg CT, whole hip bone) run the
    same code as before this getter existed; only the recording of the landmarks was added.
    :param hip_image: A segmentation mask of the whole (two-sided) hip, in LPI.
    :param femur_label: The label of the femur in the segmentation mask.
    :param acetabulum_label: The label of the acetabulum (or, with ``acetabulum_radius_factor``, of
        the whole hip bone) in the segmentation mask.
    :param isotropic: Whether the image has isotropic voxels (NaKo: ``True``).
    :param ct: Whether the image is a CT scan (head centre from ``get_femoral_head_center_ct``).
    :param acetabulum_radius_factor: If > 0, the acetabulum mask is first narrowed to the articular
        surface facing the femoral head, out to this multiple of the head radius (see
        :func:`calculate_acetabular_anteversion`).
    :return: A ``HipLandmarks`` with ``values['left']`` / ``values['right']`` = the acetabular
        anteversion in degrees of the two **image** halves; points (half index frame, float ``(3,)``)
        ``{left,right}_head_center`` (the femoral head centre), ``{left,right}_rim_posterior`` (p1)
        and ``{left,right}_rim_anterior`` (p2), each rim point ``(x, y, slice_index)``; scalar
        ``slice_index``, the axial slice both rims were read on.
    """
    # image-side halves; the right half's geometry is translated so its physical points are correct
    left_image, right_image = split_image_left_right(hip_image)
    left_mask, right_mask = left_image.array, right_image.array

    if ct:
        # the CT femoral head centre and radius come back in physical coordinates
        r_left_mm, left_fhc = get_femoral_head_center_ct(left_image, segmentation_label=femur_label, side='left')
        r_right_mm, right_fhc = get_femoral_head_center_ct(right_image, segmentation_label=femur_label, side='right')

        left_fhc = left_image.transform_physical_point_to_index(left_fhc)
        right_fhc = right_image.transform_physical_point_to_index(right_fhc)
    else:
        r_left_mm, left_fhc = get_femoral_head_center(left_image.array, side='left', segmentation_label=femur_label,
                                              isotropic=isotropic, spacing=left_image.spacing)
        r_right_mm, right_fhc = get_femoral_head_center(right_image.array, side='right', segmentation_label=femur_label,
                                               isotropic=isotropic, spacing=right_image.spacing)
        # the MRI radius is in (isotropic) voxels; the surface extraction works in millimetres
        in_plane = _voxel_spacing(hip_image)[0]
        r_left_mm, r_right_mm = r_left_mm * in_plane, r_right_mm * in_plane

    slice_gap = abs(int(left_fhc[2]) - int(right_fhc[2]))
    correct_slice = min(int(left_fhc[2]), int(right_fhc[2])) + slice_gap // 2

    if acetabulum_radius_factor > 0:
        # a hip-bone label needs narrowing to the acetabulum; label 1 marks the kept voxels
        spacing = _voxel_spacing(hip_image)
        left_acet = _acetabulum_from_hip_bone(np.where(left_mask == acetabulum_label, 1, 0),
                                              left_fhc, r_left_mm, spacing, acetabulum_radius_factor)
        right_acet = _acetabulum_from_hip_bone(np.where(right_mask == acetabulum_label, 1, 0),
                                               right_fhc, r_right_mm, spacing, acetabulum_radius_factor)
        rim_label = 1
    else:
        left_acet, right_acet, rim_label = left_mask, right_mask, acetabulum_label

    p1_left = get_p1(left_acet[:, :, correct_slice], side='left', segmentation_label=rim_label, fhc_y_index=int(left_fhc[1]))
    p2_left = get_p2(left_acet[:, :, correct_slice], side='left', segmentation_label=rim_label, fhc_y_index=int(left_fhc[1]))

    p1_right = get_p1(right_acet[:, :, correct_slice], side='right', segmentation_label=rim_label, fhc_y_index=int(right_fhc[1]))
    p2_right = get_p2(right_acet[:, :, correct_slice], side='right', segmentation_label=rim_label, fhc_y_index=int(right_fhc[1]))

    femur_array = np.where(hip_image.array == femur_label, 1, 0)
    left_femur = femur_array[:femur_array.shape[0] // 2]

    right_fhc_adj = right_fhc.copy()
    right_fhc_adj[0] += left_femur.shape[0]  # adjust the x coordinate of the right femoral head center to account for the splitting into left and right

    u = left_fhc[:2]  # the point of origin of the line
    v = right_fhc_adj[:2] - left_fhc[:2]  # the direction of the line
    p = p1_left  # the point the perpendicular vector goes through
    s_left, _ = get_vector_through_point_perpendicular_to_line(u, v, p)  # s is the vector that goes through p1 and is perpendicular to G (i.e. u + lambda * G)

    u = right_fhc_adj[:2]
    v = left_fhc[:2] - right_fhc_adj[:2]  # the direction of the line
    # p1_right is in the right half's frame while the line is in the parent's; the perpendicular's
    # direction (and hence the folded angle) does not depend on where along x p sits, so this is kept
    p = p1_right
    s_right, _ = get_vector_through_point_perpendicular_to_line(u, v, p)

    # The acetabular rim is a line, not a ray: which of its two directions p1 - p2 and the
    # perpendicular s come out as is incidental, so the angle between them is only defined
    # up to its supplement and has to be folded into [0, 90]. Without this an unlucky pair
    # of signs reports a 7-degree version as 173.
    v1 = (p1_left - p2_left).astype('float32')
    v2 = s_left.copy()
    left_aa = G.fold_to_acute(calculate_angle_between_vectors(v1, v2))

    v1 = (p1_right - p2_right).astype('float32')
    v2 = s_right.copy()
    right_aa = G.fold_to_acute(calculate_angle_between_vectors(v1, v2))

    # record the landmarks (copies, so nothing above is aliased), each in its own half's frame
    points_index = {}
    for side, fhc, p1, p2 in (('left', left_fhc, p1_left, p2_left), ('right', right_fhc, p1_right, p2_right)):
        points_index[f'{side}_head_center'] = np.array(fhc, dtype=float)
        points_index[f'{side}_rim_posterior'] = np.array([p1[0], p1[1], correct_slice], dtype=float)
        points_index[f'{side}_rim_anterior'] = np.array([p2[0], p2[1], correct_slice], dtype=float)
    halves = {'left': left_image, 'right': right_image}
    points_physical = {name: _index_to_physical(halves[name.split('_', 1)[0]], point)
                       for name, point in points_index.items()}
    return HipLandmarks(values={'left': left_aa, 'right': right_aa}, points_index=points_index,
                        points_physical=points_physical, scalars={'slice_index': correct_slice})


def calculate_acetabular_anteversion(hip_image: Segmentation, femur_label: int = 1, acetabulum_label: int = 3, isotropic: bool = False, ct: bool = False, plot: bool | plt.Axes = False, acetabulum_radius_factor: float = 0.) -> Tuple[float, float]:
    """
    Calculate the acetabular anteversion for both sides from a segmentation mask.

    The landmarks and values come from :func:`get_acetabular_anteversion_landmarks`; this function
    only adds the plot. (The plot's right-side perpendicular is drawn from p1 shifted to the parent
    frame onto a projection computed from the unshifted p1; a known drawing quirk, left as it was.)
    :param hip_image: A segmentation mask of the hip.
    :param femur_label: The label of the femur in the segmentation mask.
    :param acetabulum_label: The label of the acetabulum in the segmentation mask.
    :param isotropic: Whether the image has isotropic voxels.
    :param ct: Whether the image is a CT scan.
    :param plot: Whether to plot the results.
    :param acetabulum_radius_factor: If > 0, the acetabulum mask is first restricted to the
    voxels within this multiple of the femoral head radius around the femoral head centre.
    Use it when ``acetabulum_label`` covers the whole hip bone (as in whole-leg CT label maps)
    rather than the acetabulum alone.
    :return: The acetabular anteversion for both sides.
    """
    landmarks = get_acetabular_anteversion_landmarks(hip_image, femur_label=femur_label,
                                                     acetabulum_label=acetabulum_label, isotropic=isotropic,
                                                     ct=ct, acetabulum_radius_factor=acetabulum_radius_factor)
    left_aa, right_aa = landmarks.values['left'], landmarks.values['right']

    if plot is not False:
        q = landmarks.points_index
        correct_slice = landmarks.scalars['slice_index']
        width = hip_image.array.shape[0] // 2  # the left half's width: right-half index -> parent index
        left_fhc = q['left_head_center']
        right_fhc_adj = q['right_head_center'] + np.array([width, 0., 0.])
        p1_left, p2_left = q['left_rim_posterior'][:2], q['left_rim_anterior'][:2]
        p1_right, p2_right = q['right_rim_posterior'][:2], q['right_rim_anterior'][:2]
        _, projection_left = get_vector_through_point_perpendicular_to_line(
            left_fhc[:2], right_fhc_adj[:2] - left_fhc[:2], p1_left)
        _, projection_right = get_vector_through_point_perpendicular_to_line(
            right_fhc_adj[:2], left_fhc[:2] - right_fhc_adj[:2], p1_right)

        plot.imshow(hip_image.array[:, :, correct_slice].T, cmap='gray')
        plot.plot([p1_left[0], p2_left[0]], [p1_left[1], p2_left[1]], 'r-', label='Right Acetabulum Rim')
        plot.plot([p1_right[0] + width, p2_right[0] + width], [p1_right[1], p2_right[1]],
                'b-', label='Left Acetabulum Rim')
        plot.plot([left_fhc[0], right_fhc_adj[0]], [left_fhc[1], right_fhc_adj[1]], 'g-', label='Femoral Head Centers')

        plot.plot([p1_left[0], projection_left[0]], [p1_left[1], projection_left[1]], 'c--',
                label='Right Perpendicular Projection')
        plot.plot([p1_right[0] + width, projection_right[0] + width],
                [p1_right[1], projection_right[1]], 'm--', label='Left Perpendicular Projection')
        plot.set_title(f'Right AA: {left_aa:.2f}°, Left AA: {right_aa:.2f}°')
        plot.set_aspect('equal')
        plot.legend()

    return left_aa, right_aa

def calculate_acetabular_depth(segmentation_mask: np.ndarray, side: str = 'left', femur_label: int = 1, acetabulum_label: int = 3, isotropic: bool = False) -> float:
    """
    Get the minimum distance between the line connecting the anterior and posterior acetabulum rim and the femoral head center.
    :param segmentation_mask: A segmentation mask of the hip.
    :param side: Side of the image (not patient!), either 'left' or 'right'.
    :param femur_label: The label of the femur in the segmentation mask.
    :param acetabulum_label: The label of the acetabulum in the segmentation mask.
    :param isotropic: Whether the image has isotropic voxels.
    :return: The acetabular depth.
    """
    assert side in ['left', 'right'], 'Side must be either "left" or "right"'

    _, fhc = get_femoral_head_center(segmentation_mask, side=side, segmentation_label=femur_label, isotropic=isotropic)

    correct_slice = int(fhc[2])

    p1 = get_p1(segmentation_mask[:, :, correct_slice], side=side, segmentation_label=acetabulum_label, fhc_y_index=int(fhc[1]))
    p2 = get_p2(segmentation_mask[:, :, correct_slice], side=side, segmentation_label=acetabulum_label, fhc_y_index=int(fhc[1]))

    ad = get_minimum_distance_between_line_and_point(p1, p2, fhc[:2])

    return ad

def _voxel_spacing(image: Segmentation) -> np.ndarray:
    """The voxel size in millimetres along each array axis.

    :param image: The image whose geometry to read.
    :return: A length-3 array of millimetres per voxel.
    """
    return np.linalg.norm(np.asarray(image.affine)[:3, :3], axis=0)


def _acetabulum_from_hip_bone(hip_mask: np.ndarray, fhc: np.ndarray, radius: float, spacing: np.ndarray,
                              radius_factor: float) -> np.ndarray:
    """Narrow a whole hip bone mask to the acetabular articular surface.

    Whole-leg CT label maps do not segment the acetabulum separately, so the rim searches
    would otherwise find the iliac wing. See ``get_acetabular_surface`` for the extraction.
    :param hip_mask: A binary 3D mask of the hip bone (single image side).
    :param fhc: The femoral head centre in index coordinates.
    :param radius: The femoral head radius in millimetres.
    :param spacing: The voxel size in millimetres along each axis.
    :param radius_factor: How many head radii outward to look for the articular surface.
    :return: A binary mask of the acetabular articular surface.
    """
    return get_acetabular_surface(hip_mask, fhc, radius, spacing, radius_factor=radius_factor)


def _lateral_acetabular_edge_point(acetabulum_mask: np.ndarray, fhc: np.ndarray, radius: float,
                                   side: str, *, project: bool,
                                   upper_margin_factor: float) -> Tuple[np.ndarray, int]:
    """Find the lateral acetabular edge point of the CE angle, one image side.

    The search band is every slice from ``upper_limit = int(fhc[2] - upper_margin_factor * radius)``
    downward (LPI: increasing slice index is inferior) to the end of the volume: the slices
    superior to ``upper_limit`` are cleared, and the band is **not** bounded below the femoral head
    centre, so the returned point can lie below it. Within the band the most lateral sagittal
    column (smallest x for the left image side, largest for the right) is taken and, within that
    column, its most inferior (largest transversal index) voxel.
    :param acetabulum_mask: A binary 3D mask of the acetabulum (single image side).
    :param fhc: The femoral head centre (index coordinates) for this side.
    :param radius: The femoral head radius for this side, in slices (the unit of the band's cut).
    :param side: Image side, 'left' or 'right'.
    :param project: If True, zero the anterior-posterior coordinate of the result.
    :param upper_margin_factor: Multiple of ``radius`` above the FHC where the search band starts.
    :return: ``(edge, upper_limit)``: the lateral acetabular edge point as a 3D index coordinate,
        and the band's upper slice index (the first slice kept).
    """
    G.validate_side(side)
    tmp = acetabulum_mask.copy()
    upper_limit = int(fhc[2] - upper_margin_factor * radius)
    tmp[:, :, :upper_limit] = 0
    points = np.nonzero(tmp)

    lateral_s = np.min(points[0]) if side == 'left' else np.max(points[0])
    candidates = points[0] == lateral_s
    candidate_coronal = points[1][candidates]
    candidate_transversal = points[2][candidates]
    idx = np.argmax(candidate_transversal)
    edge = np.array([lateral_s, candidate_coronal[idx], candidate_transversal[idx]])
    if project:
        edge[1] = 0
    return edge, upper_limit


def _center_edge_angle_or_nan(d_perp: np.ndarray, edge_vector: np.ndarray, side: str) -> float:
    """Compose one side's centre-edge angle, refusing an edge that is not above the head centre.

    The angle is the unsigned angle between the proximal perpendicular ``d_perp`` to the line through
    both head centres and the head-centre-to-edge vector. ``calculate_angle_between_vectors`` is an
    arccos, so an edge at or below that line -- an uncovered head (dislocation) or an edge search
    that found the wrong bone -- read as 90 degrees or more instead of failing (NMDID dislocations
    112453 R, 131186 R, 148766 R, 151561 L, 151687 L read CE 108-165 degrees). Such an edge has no
    centre-edge angle in the measurement's own sense, so this side returns ``NaN`` (and logs a
    warning) while the other side is still measured. The test is the sign of the dot product, not
    a threshold: ``dot <= 0`` is exactly ``angle >= 90``.
    :param d_perp: The proximal direction perpendicular to the inter-head-centre line (mm-scaled
        on the hip-bone path, index units otherwise -- the same space as ``edge_vector``).
    :param edge_vector: Head centre to lateral acetabular edge, in the same space as ``d_perp``.
    :param side: Image side, used only in the warning.
    :return: The centre-edge angle in degrees, in [0, 90), or ``np.nan`` if the edge is not above
        the head centre.
    """
    if float(np.dot(d_perp, edge_vector)) <= 0.:
        logger.warning('center-edge angle (%s image side): the lateral acetabular edge is not above '
                       'the femoral head centre; returning NaN', side)
        return np.nan
    return calculate_angle_between_vectors(d_perp, edge_vector)


def get_center_edge_landmarks(hip_image: Segmentation, femur_label: int = 1, acetabulum_label: int = 3,
                              isotropic: bool = False, ct: bool = False, project: bool = False,
                              acetabulum_radius_factor: float = 0.) -> HipLandmarks:
    """
    The landmarks of the center-edge angle (``calculate_center_edge_angle``) and its values.

    Holds the landmark search and the angle composition of :func:`calculate_center_edge_angle`, which
    reads its result from here, so ``(values['left'], values['right'])`` is exactly what it returns.
    Per image half: the femoral head centre, the reference direction ``d_perp`` (the superior
    direction with its component along the inter-head line removed) and the lateral acetabular edge
    (:func:`_lateral_acetabular_edge_point`); the CE angle is the angle between ``d_perp`` and
    ``edge - head centre`` (both in millimetres on the hip-bone path, in index units otherwise).

    Every point is in its **own half's** index frame (keys prefixed by the image side; a right-side
    point is not shifted by the left half's width) and ``points_physical`` converts each with that
    half's ``Image`` from ``split_image_left_right``.

    **Projection and display.** With ``project=True`` the value is computed with the
    anterior-posterior (index y) coordinate of the head centres and of the edge set to 0, i.e. in the
    coronal plane. ``points_index`` keeps exactly what the value used for the edge, the reference tip
    and the band top (so their y is 0), except ``head_center``, which is the **unprojected** head
    centre. The edge has no real y: its anterior-posterior position is discarded by the projection.
    For display only, ``points_physical`` replaces the y of ``lateral_edge``, ``reference_tip`` and
    ``band_top`` by that side's head-centre index y before converting, which puts them in the coronal
    plane through that head centre; the angle between the physical vectors from the head centre then
    equals the value (on isotropic voxels). Without ``project`` every point is converted as it is.

    The ``ct=True`` and ``acetabulum_radius_factor > 0`` paths (whole-leg CT, whole hip bone) run the
    same code as before this getter existed; only the recording of the landmarks was added.
    :param hip_image: A segmentation mask of the whole (two-sided) hip, in LPI.
    :param femur_label: The label of the femur in the segmentation mask.
    :param acetabulum_label: The label of the acetabulum (or, with ``acetabulum_radius_factor``, of
        the whole hip bone) in the segmentation mask.
    :param isotropic: Whether the image has isotropic voxels (NaKo: ``True``).
    :param ct: Whether the image is a CT scan (head centre from ``get_femoral_head_center_ct``).
    :param project: Whether to project the landmarks onto the coronal plane before measuring (NaKo
        production: ``True``).
    :param acetabulum_radius_factor: If > 0, the acetabulum mask is first narrowed to the articular
        surface facing the femoral head (see :func:`calculate_center_edge_angle`), and the angle is
        measured in millimetres.
    :return: A ``HipLandmarks`` with ``values['left']`` / ``values['right']`` = the CE angle in
        degrees of the two **image** halves; points (half index frame, float ``(3,)``)
        ``{left,right}_head_center`` (unprojected femoral head centre), ``{left,right}_lateral_edge``
        (the lateral acetabular edge, y = 0 when ``project``), ``{left,right}_reference_tip`` (the
        head centre the value used plus ``d_perp`` in index units, a point 100 mm or 100 index units
        along the reference direction), ``{left,right}_band_top`` (``(edge x, head-centre y, upper
        slice of the edge search band)``); scalars ``{left,right}_head_radius``, the radius the
        band was cut with, in the band's units (slices on the hip-bone path; on the MRI path the
        head-fit radius in voxels; on the CT path without the hip-bone narrowing the index-space
        re-expression of the millimetre radius).
        A side whose lateral edge is not above the femoral head centre (an angle that would read 90
        degrees or more) has value ``np.nan`` since 2026-11-16 (:func:`_center_edge_angle_or_nan`);
        its points are still recorded.
    """
    # image-side halves; the right half's geometry is translated so its physical points are correct
    left_image, right_image = split_image_left_right(hip_image)
    left_mask, right_mask = left_image.array, right_image.array

    if ct:
        r_l, left_fhc = get_femoral_head_center_ct(left_image, segmentation_label=femur_label, side='left')
        r_r, right_fhc = get_femoral_head_center_ct(right_image, segmentation_label=femur_label, side='right')
        r_l_mm, r_r_mm = r_l, r_r  # the CT radius comes back in millimetres; keep it before it is re-expressed

        left_fhc = left_image.transform_physical_point_to_index(left_fhc)
        right_fhc = right_image.transform_physical_point_to_index(right_fhc)

        tmp = left_fhc + np.array([r_l, 0, 0])  # rationale: point on the surface of the femoral head in arbitrary direction
        tmp = hip_image.transform_physical_point_to_index(tmp)  # transform that point to index space
        r_l = np.linalg.norm(left_fhc - tmp)  # recalculate radius in index space

        tmp = right_fhc + np.array([r_r, 0, 0])
        tmp = hip_image.transform_physical_point_to_index(tmp)
        r_r = np.linalg.norm(right_fhc - tmp)
    else:
        r_l, left_fhc = get_femoral_head_center(left_image.array, side='left', segmentation_label=femur_label,
                                              isotropic=isotropic, spacing=left_image.spacing)
        r_r, right_fhc = get_femoral_head_center(right_image.array, side='right', segmentation_label=femur_label,
                                               isotropic=isotropic, spacing=right_image.spacing)
        # the MRI radius is in (isotropic) voxels; the surface extraction works in millimetres
        in_plane = _voxel_spacing(hip_image)[0]
        r_l_mm, r_r_mm = r_l * in_plane, r_r * in_plane

    acetabulum_array = np.where(hip_image.array == acetabulum_label, 1, 0)
    left_acetabulum = acetabulum_array[:acetabulum_array.shape[0] // 2]
    right_acetabulum = acetabulum_array[acetabulum_array.shape[0] // 2:]

    # before any projection: the surface extraction casts rays from the real femoral head
    # centre, and `project` flattens its anterior-posterior coordinate to zero
    if acetabulum_radius_factor > 0:
        spacing = _voxel_spacing(hip_image)
        left_acetabulum = _acetabulum_from_hip_bone(left_acetabulum, left_fhc, r_l_mm, spacing,
                                                    acetabulum_radius_factor)
        right_acetabulum = _acetabulum_from_hip_bone(right_acetabulum, right_fhc, r_r_mm, spacing,
                                                     acetabulum_radius_factor)
        # ``_lateral_acetabular_edge_point`` uses the radius for a slice-wise cut above the
        # femoral head, so it wants the radius in slices. The conversion the CT branch above
        # performs adds a millimetre radius to an index coordinate before re-transforming it,
        # which yields an arbitrary number -- occasionally large enough to cut away the whole
        # acetabular roof, leaving only voxels below the head and an angle past 90 degrees.
        r_l, r_r = r_l_mm / spacing[2], r_r_mm / spacing[2]

    # the unprojected head centres, for display (copies: the projection below edits in place)
    left_head, right_head = np.array(left_fhc, dtype=float), np.array(right_fhc, dtype=float)

    if project:
        left_fhc[1] = 0
        right_fhc[1] = 0

    right_fhc_adj = right_fhc.copy()
    right_fhc_adj[0] += left_mask.shape[0]  # account for the left/right split of the sagittal axis
    G_vec = left_fhc - right_fhc_adj  # vector connecting the left and right femoral head centers

    # The angle must be measured on real distances. This volume's voxels are strongly
    # anisotropic on whole-leg CT (about 0.8 x 0.8 x 3.0 mm), and measuring in index space
    # compresses the superior-inferior leg of the angle by the spacing ratio, inflating a
    # 25-degree angle to about 60. Scaling the axes by the spacing (a positive, per-axis
    # factor, so axis directions are unchanged) puts both legs in millimetres. Applied on
    # the hip-bone path only: the index-space behaviour is what the isotropic MRI masks
    # were calibrated on, and on those the scaling is uniform and changes nothing anyway.
    scale = _voxel_spacing(hip_image) if acetabulum_radius_factor > 0 else np.ones(3)

    d = np.array([0, 0, -1])
    n = (G_vec * scale) / np.linalg.norm(G_vec * scale)
    d_perp = d - np.dot(d, n) * n  # d_perp is perpendicular to G and goes in proximal direction
    d_perp *= 100  # scale the perpendicular vector to a reasonable length
    # d_perp lives in the scaled (millimetre) space; the landmarks are recorded on voxel indices
    d_perp_index = d_perp / scale
    lat_right, upper_right = _lateral_acetabular_edge_point(right_acetabulum, right_fhc, r_r, 'right',
                                                            project=project,
                                                            upper_margin_factor=C.CEA_UPPER_MARGIN_FACTOR)
    s2_right = (lat_right - right_fhc) * scale
    cea_right = _center_edge_angle_or_nan(d_perp, s2_right, 'right')

    lat_left, upper_left = _lateral_acetabular_edge_point(left_acetabulum, left_fhc, r_l, 'left',
                                                          project=project,
                                                          upper_margin_factor=C.CEA_UPPER_MARGIN_FACTOR)
    s2_left = (lat_left - left_fhc) * scale
    cea_left = _center_edge_angle_or_nan(d_perp, s2_left, 'left')

    # record the landmarks (copies), each in its own half's frame
    points_index, scalars = {}, {}
    for side, head, fhc, lat, upper, radius in (('left', left_head, left_fhc, lat_left, upper_left, r_l),
                                                ('right', right_head, right_fhc, lat_right, upper_right, r_r)):
        points_index[f'{side}_head_center'] = head
        points_index[f'{side}_lateral_edge'] = np.array(lat, dtype=float)
        points_index[f'{side}_reference_tip'] = np.array(fhc, dtype=float) + d_perp_index
        points_index[f'{side}_band_top'] = np.array([lat[0], fhc[1], upper], dtype=float)
        scalars[f'{side}_head_radius'] = float(radius)

    halves = {'left': left_image, 'right': right_image}
    points_physical = {}
    for name, point in points_index.items():
        side = name.split('_', 1)[0]
        display = np.array(point, dtype=float)
        if project and not name.endswith('_head_center'):
            # display only: into the coronal plane through this side's (unprojected) head centre
            display[1] = points_index[f'{side}_head_center'][1]
        points_physical[name] = _index_to_physical(halves[side], display)
    return HipLandmarks(values={'left': cea_left, 'right': cea_right}, points_index=points_index,
                        points_physical=points_physical, scalars=scalars)


def calculate_center_edge_angle(hip_image: Segmentation, femur_label: int = 1, acetabulum_label: int = 3, isotropic: bool = False, ct: bool = False, project: bool = False, plot: bool | plt.Axes = False, image_path: str = None, acetabulum_radius_factor: float = 0.) -> Tuple[float, float]:
    """
    Calculate the center edge angle for both sides from a segmentation mask.

    The landmarks and values come from :func:`get_center_edge_landmarks`; this function only adds the
    plot.
    :param hip_image: A segmentation mask of the hip.
    :param femur_label: The label of the femur in the segmentation mask.
    :param acetabulum_label: The label of the acetabulum in the segmentation mask.
    :param isotropic: Whether the image has isotropic voxels.
    :param ct: Whether the image is a CT scan.
    :param project: Whether to project all landmarks onto a 2D plane before calculating the angle.
    :param plot: Whether to plot the results.
    :param image_path: File path to the original image for plotting.
    :param acetabulum_radius_factor: If > 0, the acetabulum mask is first restricted to the
    voxels within this multiple of the femoral head radius around the femoral head centre.
    Use it when ``acetabulum_label`` covers the whole hip bone (as in whole-leg CT label maps)
    rather than the acetabulum alone, otherwise the iliac wing is picked as the lateral edge.
    :return: The center edge angle for both sides. A side whose lateral edge is not above the
        femoral head centre (an angle that would read 90 degrees or more) is ``np.nan`` since
        2026-11-16; see :func:`_center_edge_angle_or_nan`.
    """
    landmarks = get_center_edge_landmarks(hip_image, femur_label=femur_label, acetabulum_label=acetabulum_label,
                                          isotropic=isotropic, ct=ct, project=project,
                                          acetabulum_radius_factor=acetabulum_radius_factor)
    cea_left, cea_right = landmarks.values['left'], landmarks.values['right']

    if plot is not False:
        q = landmarks.points_index
        width = hip_image.array.shape[0] // 2  # the left half's width: right-half index -> parent index
        shift = np.array([width, 0., 0.])
        # the coronal slice through the mean (unprojected) head-centre y, as before the getter existed
        coronal_slice = int((q['right_head_center'][1] + q['left_head_center'][1]) // 2)
        # only x and z are drawn, which the projection does not touch
        left_fhc, right_fhc_adj = q['left_head_center'], q['right_head_center'] + shift
        s_left, s_right = q['left_reference_tip'], q['right_reference_tip'] + shift
        lat_left, lat_right = q['left_lateral_edge'], q['right_lateral_edge']

        if image_path:
            image = Image('nibabel')
            image.read_image(image_path)
            image.transform_coordinate_system()
            plot.imshow(image.array[:, coronal_slice].T, cmap='gray')
            plot.imshow(np.where(hip_image.array > 0, hip_image.array, np.nan)[:, coronal_slice].T, alpha=.5)
        else:
            plot.imshow(hip_image.array[:, coronal_slice].T, cmap='gray')

        plot.plot([left_fhc[0], right_fhc_adj[0]], [left_fhc[2], right_fhc_adj[2]], 'r-', label='G')

        plot.plot([left_fhc[0], s_left[0]], [left_fhc[2], s_left[2]], 'g--', label='Perpendicular Vector (right)')
        plot.plot([right_fhc_adj[0], s_right[0]], [right_fhc_adj[2], s_right[2]], 'b--', label='Perpendicular Vector (left)')

        plot.plot([left_fhc[0], lat_left[0]], [left_fhc[2], lat_left[2]], 'c-', label='Lateral Edge Point (right)')
        plot.plot([right_fhc_adj[0], lat_right[0] + width], [right_fhc_adj[2], lat_right[2]], 'y-', label='Lateral Edge Point (left)')
        plot.set_title(f'Right CEA: {cea_left:.2f}°, Left CEA: {cea_right:.2f}°')
        plot.set_aspect('equal')
        plot.legend()

    return cea_left, cea_right

def calculate_min_distance_between_femoral_head_and_acetabulum(segmentation_mask: np.ndarray, side: str = 'left', femur_label: int = 1, acetabulum_label: int = 3, isotropic: bool = False) -> float:
    """
    Get the minimum distance between the femoral head and the acetabulum.
    :param segmentation_mask: A segmentation mask for the hip.
    :param side: Side of the image (not patient!), either 'left' or 'right'.
    :param femur_label: The label of the femur in the segmentation mask.
    :param acetabulum_label: The label of the acetabulum in the segmentation mask.
    :param isotropic: Whether the image has isotropic voxels.
    :return: The minimum distance between the femoral head and the acetabulum.
    """
    assert side in ['left', 'right'], 'Side must be either "left" or "right"'

    r, c = get_femoral_head_center(segmentation_mask, side=side, segmentation_label=femur_label, isotropic=isotropic)
    femur_mask = np.where(segmentation_mask == femur_label, 1, 0)
    point_cloud = np.argwhere(femur_mask)
    solid_sphere = pv.SolidSphere(inner_radius=0, outer_radius=1.05 * r, center=c)

    # Get the points that are distal to the femoral head center
    points_i_want = np.array(solid_sphere.points)
    points_i_want = points_i_want[points_i_want[:, 2] > c[2]]

    # Build a KDTree for the point cloud and the points we want
    pc_tree = KDTree(point_cloud)
    sphere_tree = KDTree(points_i_want)

    pairs = pc_tree.query_ball_tree(sphere_tree, 2)
    femoral_head_points = list()
    for pair in pairs:
        if len(pair) > 0:
            for index in pair:
                femoral_head_points.append(sphere_tree.data[index])

    femoral_head_points = np.array(femoral_head_points)
    acetabulum_points = np.argwhere(np.where(segmentation_mask == acetabulum_label, 1, 0))

    return calculate_min_distance_between_point_clouds(femoral_head_points, acetabulum_points)

def _physical_distances_from_point(image: Image, voxels: np.ndarray, ref_index: np.ndarray) -> np.ndarray:
    """
    Euclidean physical (mm) distance from each voxel index to a reference index.

    Distances are measured in physical space so they are correct under anisotropic
    voxel spacing. For nibabel images the index->physical map is the affine's linear
    block, so the whole set is transformed in one vectorised matrix product (the
    translation cancels in a difference); other backends fall back to per-voxel
    ``transform_index_to_physical_point``.
    :param image: The Image/Segmentation providing the index<->physical transform.
    :param voxels: An (N, 3) array of integer voxel indices to measure.
    :param ref_index: The reference point in index (voxel) coordinates.
    :return: An (N,) array of physical distances (mm) from each voxel to ``ref_index``.
    """
    voxels = np.asarray(voxels, dtype=float)
    ref_index = np.asarray(ref_index, dtype=float)
    if getattr(image, 'type', None) == 'nibabel':
        linear = np.asarray(image.affine)[:3, :3]          # index-delta -> physical-delta
        offsets_phys = (voxels - ref_index) @ linear.T
        return np.linalg.norm(offsets_phys, axis=1)
    ref_phys = np.asarray(image.transform_index_to_physical_point(ref_index), dtype=float)
    voxels_phys = np.array([image.transform_index_to_physical_point(v) for v in voxels])
    return np.linalg.norm(voxels_phys - ref_phys, axis=1)


def _superior_direction() -> np.ndarray:
    """
    The unit physical-space vector pointing superiorly, as a world-space constant.

    Both world spaces this package supports put Superior on physical ``+z``: nibabel
    images are in **RAS+** (the NIfTI sform/qform are defined in RAS+) and
    SimpleITK/DICOM images are in **LPS**, and the two conventions differ only in the
    x and y signs. The superior direction is therefore ``[0, 0, 1]`` under either
    backend, independent of how the voxel array happens to be indexed.

    This is deliberately *not* derived from the image affine. Stepping along index
    axis 2 would only be correct once ``transform_coordinate_system(('L', 'P', 'I'))``
    has been called — an unverifiable precondition that silently returns an anterior
    vector on as-stored data and an inverted one on an LPS/RAS image. Obliquity makes
    the affine-derived version worse rather than better: ``nib.orientations`` only
    permutes and flips axes and never resamples, so under a gantry-tilted affine index
    axis 2 is merely the axis *nearest* inferior and is off true inferior by the full
    tilt angle, while world ``+z`` remains the anatomical vertical the measurement
    wants. Being a unit constant, it is also unaffected by voxel spacing.
    :return: A (3,) unit vector in physical (mm) space pointing superiorly.
    """
    return np.array([0.0, 0.0, 1.0])


def _sample_cone_directions(axis: np.ndarray, n_rays: int, cone_angle: float) -> np.ndarray:
    """
    Sample unit direction vectors evenly within a cone around a central axis.

    A spherical-Fibonacci cap is used so that the directions are distributed with
    even solid-angle density (a naive polar/azimuth grid would cluster samples
    near the axis). The cap is generated around the canonical +z axis (uniform in
    cos(theta) over the cap, golden-angle azimuth) and then rotated onto ``axis``
    via a Rodrigues rotation, with the (anti)parallel cases handled explicitly.
    :param axis: The 3D direction the cone is centered on (need not be unit length).
    :param n_rays: The number of directions to sample.
    :param cone_angle: The half-angle of the cone in degrees.
    :return: An (n_rays, 3) array of unit direction vectors in the same space as ``axis``.
    """
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)

    cos_min = np.cos(np.radians(cone_angle))
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))

    i = np.arange(n_rays)
    z = 1.0 - (i + 0.5) / n_rays * (1.0 - cos_min)  # uniform in cos(theta) over the cap
    r = np.sqrt(np.clip(1.0 - z * z, 0.0, None))
    phi = i * golden_angle
    local = np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)  # directions around +z

    # rotate the +z axis onto `axis` (Rodrigues); handle the (anti)parallel cases
    z_axis = np.array([0.0, 0.0, 1.0])
    v = np.cross(z_axis, axis)
    s = np.linalg.norm(v)
    c = float(np.dot(z_axis, axis))
    if s < 1e-8:
        rot = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])  # 180 deg about x for antiparallel
    else:
        vx = np.array([[0.0, -v[2], v[1]],
                       [v[2], 0.0, -v[0]],
                       [-v[1], v[0], 0.0]])
        rot = np.eye(3) + vx + vx @ vx * ((1.0 - c) / (s * s))

    return local @ rot.T

def _subchondral_distance_ray_tracing(image: Image, fhc_index: np.ndarray, fhc_radius_index: float,
                                      femur_mask: np.ndarray, acetabulum_mask: np.ndarray,
                                      n_rays: int = 200, cone_angle: float = 45.0,
                                      ray_length_factor: float = 3.0,
                                      acetabulum_radius_factor: float | None = 1.5,
                                      cone_axis: str = 'superior',
                                      min_ray_fraction: float = 0.7,
                                      plot: bool | plt.Axes | pv.Plotter = False) -> Tuple[float, float, float, float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Measure the subchondral femoral-head-to-acetabulum distance by ray tracing.

    A fan of rays is cast from the femoral head center (FHC) within an angular cone
    pointed at the acetabulum. For each ray, the voxel where it exits the femoral
    head (the first femur 1->0 transition going outward, i.e. the femoral head
    contour) and the first acetabulum voxel hit beyond that are recorded; the
    per-ray value is the Euclidean distance between those two points in physical
    (mm) space. All cone/direction geometry is done in physical space so the result
    is correct under anisotropic voxel spacing; only ray endpoints are converted to
    index space for the Bresenham walk.

    The ``acetabulum_mask`` is typically a whole-pelvis label (the MRI acetabulum
    label / the CT hip-bone label both include the iliac wing), so its raw centroid
    sits far superiorly in the ilium and tilts the cone axis, over-sampling the
    acetabular roof. ``acetabulum_radius_factor`` restricts the mask to the
    peri-acetabular region — voxels within that many femoral-head radii of the FHC —
    before the centroid and hit search, dropping the wing so the cone centres on the
    bone that actually cups the head. Pass ``None`` to disable and use the full mask.

    ``cone_axis`` selects how the cone is aimed. The default ``'superior'`` axis points
    the cone straight up (see :func:`_superior_direction`), so it samples the same
    anatomical target in every subject — the weight-bearing acetabular dome, which is
    where a joint-space measurement is clinically meaningful — and does so independently
    of the labelling scheme. The alternative ``'acetabulum'`` axis (FHC ->
    peri-acetabular centroid) follows the individual acetabulum, but that centroid
    depends on how much ischium / pubis / ilium the label happens to include and on
    ``acetabulum_radius_factor``, so the axis — and hence which part of the lunate
    surface is sampled — varies between subjects and between the MRI and CT labelling
    schemes. Worse, on sample NaKo data that centroid axis is dragged roughly 40-55
    degrees medially by the ischium / pubis (mean ~46 degrees off superior over 8 cases,
    both hips), which with the default 45 degree cone half-angle sprays about half its
    rays into the **acetabular fossa** — the non-articular depression where the femoral
    head contacts no bone. Those fossa rays travel much further before hitting bone, so
    they inflate the reported mean by ~1.5 mm and roughly triple its spread. Near the
    axis, where both modes sample true lunate surface, they agree (3.65-3.77 mm vs
    3.78-3.94 mm over the innermost 0-20 degrees). ``'acetabulum'`` is kept as an opt-in
    for reproducing pre-existing results; it should not be used for new work.

    The peri-acetabular crop is applied in both modes, since it also restricts the
    acetabulum hit search and not only the axis. A fixed axis means rays are no longer
    aimed at the label by construction, so in ``'superior'`` mode a meaningful fraction
    of them clear the lateral acetabular rim and are dropped for want of an acetabulum
    hit (see ``:param cone_axis:``).
    :param image: The Image/Segmentation providing index<->physical transforms.
    :param fhc_index: The femoral head center in index (voxel) coordinates.
    :param fhc_radius_index: The femoral head radius in index (voxel) units.
    :param femur_mask: A binary (0/1) mask of the femur, same grid as ``image``.
    :param acetabulum_mask: A binary (0/1) mask of the acetabulum (or hip bone for CT).
    :param n_rays: The number of rays to cast within the cone.
    :param cone_angle: The half-angle of the cone in degrees.
    :param ray_length_factor: Ray length as a multiple of the femoral head radius (mm).
    :param acetabulum_radius_factor: Keep only acetabulum voxels within this many
        femoral-head radii of the FHC (physical distance); ``None`` uses the full mask.
    :param cone_axis: Which direction the ray cone is centred on. ``'superior'`` (default)
        aims it along world ``+z``, a fixed, standardised axis that samples the
        weight-bearing acetabular dome in every subject; because it does not aim at the
        label, the number of surviving rays can fall well below ``n_rays`` (3.5-18.5% lost
        on healthy NaKo samples, all at the lateral acetabular rim), and heavy loss is
        reported through ``min_ray_fraction``. ``'acetabulum'`` is the legacy behaviour:
        it aims the cone from the FHC at the peri-acetabular centroid, an axis ~46 degrees
        medial of superior on sample NaKo data, which sends roughly half the rays into the
        non-articular acetabular fossa and so inflates the mean by ~1.5 mm and triples its
        spread. Use it only to reproduce results captured before the default changed. Any
        other value raises ``ValueError``.
    :param min_ray_fraction: Warning threshold on the surviving-ray fraction, applied only
        in ``'superior'`` mode. If fewer than this fraction of ``n_rays`` reach the
        acetabulum, a WARNING is logged on this module's logger naming the count and the
        likely cause. It never raises on the measurement and never changes the result; pass
        0 to disable the warning. Must be in [0, 1]; anything else raises ``ValueError``.
        The 0.7 default sits below the worst healthy sample measured (3.5-18.5% loss over
        8 NaKo cases x both hips, i.e. survival down to 81.5%) with headroom, so it should
        stay quiet on a normal cohort while still firing on a genuinely deficient
        acetabulum.
    :param plot: A matplotlib Axes / PyVista Plotter to overlay the rays on, or False.
    :return: A tuple ``(mean, std, min, max, distances, exit_points, hit_points)`` where
        the distances are in mm and the exit/hit point arrays are (K, 3) physical coordinates
        for the K surviving rays.
    """
    if cone_axis not in ('acetabulum', 'superior'):
        raise ValueError(f"Unknown cone_axis {cone_axis!r}; valid options are 'acetabulum' and 'superior'")
    if not 0.0 <= min_ray_fraction <= 1.0:
        raise ValueError(f'min_ray_fraction must be in [0, 1] (0 disables the warning), got {min_ray_fraction!r}')

    fhc_index = np.asarray(fhc_index, dtype=float)
    shape = np.array(femur_mask.shape)

    # physical-space FHC and femoral head radius (mm)
    fhc_phys = np.asarray(image.transform_index_to_physical_point(fhc_index), dtype=float)
    radius_surface_phys = np.asarray(image.transform_index_to_physical_point(fhc_index + np.array([fhc_radius_index, 0, 0])), dtype=float)
    fhc_radius_mm = np.linalg.norm(radius_surface_phys - fhc_phys)
    ray_length_mm = ray_length_factor * fhc_radius_mm

    acetabulum_voxels = np.argwhere(acetabulum_mask)
    if acetabulum_voxels.size == 0:
        raise ValueError('Acetabulum mask is empty; cannot measure subchondral distance')

    # restrict the (whole-pelvis) acetabulum label to the peri-acetabular region so
    # the iliac wing does not drag the centroid / cone axis superiorly (see above)
    if acetabulum_radius_factor is not None and np.isfinite(acetabulum_radius_factor):
        distances_from_fhc = _physical_distances_from_point(image, acetabulum_voxels, fhc_index)
        keep = distances_from_fhc <= acetabulum_radius_factor * fhc_radius_mm
        if keep.any():  # guard against a factor so small it empties the mask
            acetabulum_voxels = acetabulum_voxels[keep]
            restricted = np.zeros_like(acetabulum_mask)
            restricted[acetabulum_voxels[:, 0], acetabulum_voxels[:, 1], acetabulum_voxels[:, 2]] = 1
            acetabulum_mask = restricted

    # cone axis: either FHC -> peri-acetabular centroid, or straight up (superior)
    if cone_axis == 'superior':
        axis = _superior_direction()
    else:
        acetabulum_centroid_phys = np.asarray(image.transform_index_to_physical_point(acetabulum_voxels.mean(axis=0)), dtype=float)
        axis = acetabulum_centroid_phys - fhc_phys
        if np.linalg.norm(axis) < 1e-6:
            raise ValueError('Femoral head center coincides with acetabulum centroid; cannot define a cone axis')

    directions = _sample_cone_directions(axis, n_rays, cone_angle)
    fhc_voxel = np.rint(fhc_index).astype(int)

    distances, exit_points, hit_points = [], [], []

    for d in directions:
        end_index = np.rint(image.transform_physical_point_to_index(fhc_phys + d * ray_length_mm)).astype(int)
        # bresenhamline returns (start, end] (start excluded); prepend the FHC so index 0 == FHC
        path = bresenhamline(fhc_voxel[np.newaxis, :], end_index[np.newaxis, :], max_iter=-1)
        path = np.vstack([fhc_voxel, path])

        # keep the in-bounds prefix (stop at the first voxel that leaves the volume)
        in_bounds = np.all((path >= 0) & (path < shape), axis=1)
        if not in_bounds[0]:
            continue  # FHC itself out of bounds
        if not in_bounds.all():
            path = path[:int(np.argmin(in_bounds))]

        fv = femur_mask[path[:, 0], path[:, 1], path[:, 2]]
        av = acetabulum_mask[path[:, 0], path[:, 1], path[:, 2]]

        # first voxel that is inside the femoral head (handles FHC landing just outside the mask)
        femur_hits = np.argwhere(fv == 1)
        if femur_hits.size == 0:
            continue  # ray never passes through the femur
        first_femur = int(femur_hits[0, 0])

        # femur exit = last femur voxel before the first outward 1->0 transition
        exit_i = None
        for j in range(first_femur, len(fv) - 1):
            if fv[j] == 1 and fv[j + 1] == 0:
                exit_i = j
                break
        if exit_i is None:
            continue  # ray never exits the femoral head within range

        # first acetabulum hit beyond the exit
        acetabulum_after = np.argwhere(av[exit_i + 1:] == 1)
        if acetabulum_after.size == 0:
            continue  # ray never reaches the acetabulum
        hit_i = exit_i + 1 + int(acetabulum_after[0, 0])

        exit_phys = np.asarray(image.transform_index_to_physical_point(path[exit_i]), dtype=float)
        hit_phys = np.asarray(image.transform_index_to_physical_point(path[hit_i]), dtype=float)
        distance = float(np.linalg.norm(hit_phys - exit_phys))
        if distance > ray_length_mm:
            continue  # generous sanity cap against tangential grazes

        distances.append(distance)
        exit_points.append(exit_phys)
        hit_points.append(hit_phys)

    if len(distances) == 0:
        raise ValueError('No valid rays connected the femoral head to the acetabulum')

    # Ray attrition is only meaningful for a fixed axis. The 'acetabulum' axis is built by
    # aiming at the label's own centroid, so its rays cannot miss the label the way a fixed
    # axis can; a low survival count there would say nothing about acetabular coverage and
    # the threshold is not calibrated for it. Keep the check scoped to 'superior'.
    if cone_axis == 'superior' and len(distances) < min_ray_fraction * n_rays:
        logger.warning(
            'Subchondral distance (superior axis): only %d of %d rays (%.1f%%) reached the '
            'acetabulum, below the %.0f%% expected; the missing rays typically clear the '
            'lateral acetabular rim (a truncated field of view can also cost rays), which '
            'worsens with a deficient/dysplastic lateral roof and biases the reported mean '
            'low because the discarded rays are the long ones.',
            len(distances), n_rays, 100.0 * len(distances) / n_rays, 100.0 * min_ray_fraction)

    distances = np.array(distances)
    exit_points = np.array(exit_points)
    hit_points = np.array(hit_points)

    if plot is not False and plot is not None:
        if isinstance(plot, pv.Plotter):
            for exit_phys, hit_phys in zip(exit_points, hit_points):
                plot.add_lines(np.array([exit_phys, hit_phys]), color='red', width=2)
            plot.add_points(exit_points, color='blue', point_size=6, render_points_as_spheres=True)
            plot.add_points(hit_points, color='green', point_size=6, render_points_as_spheres=True)
        else:  # assume a matplotlib Axes; show a sagittal maximum-intensity projection
            plot.imshow(femur_mask.max(axis=1).T, cmap='gray')
            for exit_phys, hit_phys in zip(exit_points, hit_points):
                exit_idx = image.transform_physical_point_to_index(exit_phys)
                hit_idx = image.transform_physical_point_to_index(hit_phys)
                plot.plot([exit_idx[0], hit_idx[0]], [exit_idx[2], hit_idx[2]], 'r-', linewidth=0.5)
            plot.set_aspect('equal')
            plot.set_title(f'Subchondral distance: {np.nanmean(distances):.2f} mm ({len(distances)} rays)')

    return float(np.nanmean(distances)), float(np.nanstd(distances)), float(np.nanmin(distances)), float(np.nanmax(distances)), distances, exit_points, hit_points

def calculate_subchondral_distance_ray_tracing(image: Segmentation, side: str = 'left', femur_label: int = 1,
                                               acetabulum_label: int = 3, isotropic: bool = False,
                                               n_rays: int = 200, cone_angle: float = 45.0,
                                               acetabulum_radius_factor: float | None = 1.5,
                                               cone_axis: str = 'superior',
                                               min_ray_fraction: float = 0.7,
                                               plot: bool | plt.Axes | pv.Plotter = False) -> Tuple[float, float, float, float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Measure the subchondral femoral-head-to-acetabulum distance on an MRI hip segmentation.

    Rays are cast from the femoral head center within a cone aimed at the acetabulum;
    for each ray the femoral head contour exit and the first acetabulum contour hit are
    found and their physical (mm) distance recorded. See
    :func:`_subchondral_distance_ray_tracing` for the algorithm. The mask must already be
    in LPI orientation (call ``transform_coordinate_system`` first).
    :param image: A Segmentation of the (single-side) proximal-femur hip mask.
    :param side: Side of the image (not patient!), either 'left' or 'right'.
    :param femur_label: The label of the femur in the segmentation mask.
    :param acetabulum_label: The label of the acetabulum in the segmentation mask.
    :param isotropic: Whether the image has isotropic voxels.
    :param n_rays: The number of rays to cast within the cone.
    :param cone_angle: The half-angle of the cone in degrees.
    :param acetabulum_radius_factor: Restrict the acetabulum label to voxels within this
        many femoral-head radii of the FHC before aiming the cone, so a whole-pelvis label
        does not bias the axis toward the iliac wing; ``None`` uses the full mask.
    :param cone_axis: Which direction the ray cone is centred on. ``'superior'`` (default)
        aims it straight up along world ``+z`` — a fixed, standardised axis that samples the
        weight-bearing acetabular dome, the part of the joint where a subchondral distance is
        clinically meaningful, in every subject and independently of the labelling scheme.
        ``'acetabulum'`` is the legacy behaviour: it aims the cone from the FHC at the
        peri-acetabular centroid, which follows the subject's own acetabulum but depends on how
        much ischium / pubis / ilium the label happens to include and on
        ``acetabulum_radius_factor``, so the sampled part of the lunate surface varies between
        subjects and between the MRI and CT labelling schemes. On sample NaKo data that centroid
        axis sits roughly 40-55 degrees medial of superior (mean ~46 over 8 cases, both hips),
        which with the default 45 degree half-angle sends about half its rays into the
        non-articular **acetabular fossa**, where the head contacts no bone; those long fossa
        rays inflate the mean by ~1.5 mm and roughly triple its spread. Where the two modes
        overlap — the innermost 0-20 degrees of the cone, all true lunate surface — they agree
        (3.65-3.77 mm vs 3.78-3.94 mm). Prefer the default; use ``'acetabulum'`` only to
        reproduce results captured before the default changed. Because ``'superior'`` does not
        aim at the label by construction, the number of surviving rays can fall well below
        ``n_rays`` — 3.5-18.5% were lost across 8 healthy NaKo samples x both hips, every one of
        them clearing the lateral acetabular rim. Heavy loss is logged as a WARNING (see
        ``min_ray_fraction``), so it need not be noticed unaided, though ``len(distances)``
        remains the exact count. This matters most in acetabular dysplasia: a deficient
        lateral roof drops proportionally more rays, and the reported mean, taken over the
        surviving medial rays, is then biased low in exactly the cohort of interest. Note that
        the superior axis itself does not depend on the LPI precondition, but the rest of this
        function does — ``side`` and the upstream axis-0 left/right split still assume it. Any
        other value raises ``ValueError``.
    :param min_ray_fraction: Warning threshold on the surviving-ray fraction, applied only in
        ``'superior'`` mode: if fewer than this fraction of ``n_rays`` reach the acetabulum, a
        WARNING is logged naming the count and the likely cause. It never raises on the
        measurement and never changes the result; pass 0 to disable the warning. Must be in
        [0, 1]; anything else raises ``ValueError``. The 0.7 default sits below the worst
        healthy sample measured (survival down to 81.5%) with headroom, so it should stay quiet
        on a normal cohort while still firing on a genuinely deficient acetabulum.
    :param plot: A matplotlib Axes / PyVista Plotter to overlay the rays on, or False.
    :return: A tuple ``(mean, std, min, max, distances, exit_points, hit_points)`` in mm.
    """
    assert side in ['left', 'right'], 'Side must be either "left" or "right"'

    r_idx, fhc_idx = get_femoral_head_center(image.array, side=side, segmentation_label=femur_label, isotropic=isotropic,
                                             spacing=image.spacing)
    femur_mask = np.where(image.array == femur_label, 1, 0)
    acetabulum_mask = np.where(image.array == acetabulum_label, 1, 0)

    return _subchondral_distance_ray_tracing(image, fhc_idx, r_idx, femur_mask, acetabulum_mask,
                                             n_rays=n_rays, cone_angle=cone_angle,
                                             acetabulum_radius_factor=acetabulum_radius_factor,
                                             cone_axis=cone_axis,
                                             min_ray_fraction=min_ray_fraction, plot=plot)

def calculate_subchondral_distance_ray_tracing_ct(femur_image: Segmentation, side: str = 'left', femur_label: int = 1,
                                                  acetabulum_label: int = 7, n_rays: int = 200, cone_angle: float = 45.0,
                                                  acetabulum_radius_factor: float | None = 1.5,
                                                  cone_axis: str = 'superior',
                                                  min_ray_fraction: float = 0.7,
                                                  plot: bool | plt.Axes | pv.Plotter = False) -> Tuple[float, float, float, float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Measure the subchondral femoral-head-to-acetabulum distance on a whole-leg CT segmentation.

    Identical to :func:`calculate_subchondral_distance_ray_tracing` but uses the CT femoral
    head center (returned in physical space and converted to index space here, mirroring
    ``get_proximal_reference_line_ct`` in femur.py). In whole-leg CT there is no distinct
    acetabulum label, so the hip bone label (7 by default) plays the acetabulum role. The
    mask must already be in LPI orientation.
    :param femur_image: A Segmentation of the (single-side) whole-leg mask.
    :param side: Side of the image (not patient!), either 'left' or 'right'.
    :param femur_label: The label of the femur in the segmentation mask.
    :param acetabulum_label: The label of the hip bone (acetabulum) in the segmentation mask.
    :param n_rays: The number of rays to cast within the cone.
    :param cone_angle: The half-angle of the cone in degrees.
    :param acetabulum_radius_factor: Restrict the hip-bone label to voxels within this many
        femoral-head radii of the FHC before aiming the cone, so the iliac wing does not bias
        the axis; ``None`` uses the full mask.
    :param cone_axis: Which direction the ray cone is centred on. ``'superior'`` (default)
        aims it straight up along world ``+z`` — a fixed, standardised axis that samples the
        weight-bearing acetabular dome, the part of the joint where a subchondral distance is
        clinically meaningful, in every subject and independently of the labelling scheme.
        ``'acetabulum'`` is the legacy behaviour: it aims the cone from the FHC at the
        peri-acetabular centroid, which follows the subject's own acetabulum but depends on how
        much of the hip bone the label happens to include and on ``acetabulum_radius_factor``,
        so the sampled part of the lunate surface varies between subjects and between the MRI
        and CT labelling schemes. On sample NaKo data that centroid axis sits roughly 40-55
        degrees medial of superior (mean ~46 over 8 cases, both hips), which with the default
        45 degree half-angle sends about half its rays into the non-articular **acetabular
        fossa**, where the head contacts no bone; those long fossa rays inflate the mean by
        ~1.5 mm and roughly triple its spread. Where the two modes overlap — the innermost
        0-20 degrees of the cone, all true lunate surface — they agree (3.65-3.77 mm vs
        3.78-3.94 mm). Prefer the default; use ``'acetabulum'`` only to reproduce results
        captured before the default changed. Because ``'superior'`` does not
        aim at the label by construction, the number of surviving rays can fall well below
        ``n_rays`` — 3.5-18.5% were lost across 8 healthy NaKo samples x both hips, every one of
        them clearing the lateral acetabular rim. Heavy loss is logged as a WARNING (see
        ``min_ray_fraction``), so it need not be noticed unaided, though ``len(distances)``
        remains the exact count. This matters most in acetabular dysplasia: a deficient
        lateral roof drops proportionally more rays, and the reported mean, taken over the
        surviving medial rays, is then biased low in exactly the cohort of interest. Note that
        the superior axis itself does not depend on the LPI precondition, but the rest of this
        function does — ``side`` and the upstream axis-0 left/right split still assume it. Any
        other value raises ``ValueError``.
    :param min_ray_fraction: Warning threshold on the surviving-ray fraction, applied only in
        ``'superior'`` mode: if fewer than this fraction of ``n_rays`` reach the acetabulum, a
        WARNING is logged naming the count and the likely cause. It never raises on the
        measurement and never changes the result; pass 0 to disable the warning. Must be in
        [0, 1]; anything else raises ``ValueError``. The 0.7 default sits below the worst
        healthy sample measured (survival down to 81.5%) with headroom, so it should stay quiet
        on a normal cohort while still firing on a genuinely deficient acetabulum.
    :param plot: A matplotlib Axes / PyVista Plotter to overlay the rays on, or False.
    :return: A tuple ``(mean, std, min, max, distances, exit_points, hit_points)`` in mm.
    """
    assert side in ['left', 'right'], 'Side must be either "left" or "right"'

    r_phys, fhc_phys = get_femoral_head_center_ct(femur_image, segmentation_label=femur_label, side=side)
    fhc_idx = femur_image.transform_physical_point_to_index(fhc_phys)
    tmp = femur_image.transform_physical_point_to_index(fhc_phys + np.array([r_phys, 0, 0]))
    r_idx = np.linalg.norm(fhc_idx - tmp)

    femur_mask = np.where(femur_image.array == femur_label, 1, 0)
    acetabulum_mask = np.where(femur_image.array == acetabulum_label, 1, 0)

    return _subchondral_distance_ray_tracing(femur_image, fhc_idx, r_idx, femur_mask, acetabulum_mask,
                                             n_rays=n_rays, cone_angle=cone_angle,
                                             acetabulum_radius_factor=acetabulum_radius_factor,
                                             cone_axis=cone_axis,
                                             min_ray_fraction=min_ray_fraction, plot=plot)

def calculate_cartilage_thickness_knn(segmentation_mask: np.ndarray, cartilage_label: int = 2) -> Tuple[float, float, float, float]:
    """
    Calculate the cartilage thickness using a k-nearest neighbors approach.
    :param segmentation_mask: A 3D segmentation mask of the hip.
    :param cartilage_label: The segmentation label of the cartilage.
    :return: The average thickness of the cartilage.
    """
    inner_surface, outer_surface = get_cartilage_inner_and_outer_surface_points(segmentation_mask, cartilage_label=cartilage_label)
    inner_tree = KDTree(inner_surface)
    distances = np.empty(len(outer_surface))

    for i, point in enumerate(outer_surface):
        distance, _ = inner_tree.query(point)
        distances[i] = distance

    return np.nanmean(distances), np.nanstd(distances), np.nanmin(distances), np.nanmax(distances)

def calculate_cartilage_thickness_ray_tracing(segmentation_mask: np.ndarray, cartilage_label: int = 2) -> float:
    """
    Calculate the cartilage thickness using ray tracing.
    :param segmentation_mask: A 3D segmentation mask of the hip.
    :param cartilage_label: The segmentation label of the cartilage.
    :return: The average thickness of the cartilage.
    """
    inner_surface, outer_surface = get_cartilage_inner_and_outer_surface_points(segmentation_mask, cartilage_label=cartilage_label)
    raise NotImplementedError('Ray tracing is not yet implemented for cartilage thickness calculation.')
    return 1.

def calculate_femoral_offset(hip_image: Image, knee_image: Optional[Image] = None, side: str = 'left', femur_label: int = 1, isotropic: bool = False, plot: pv.Plotter | bool = False) -> float:
    """
    Calculate the femoral offset, i.e. the distance between the femoral head center and the femoral shaft axis.
    :param hip_image: Image: A segmentation mask of the proximal femur.
    :param knee_image: Image: A segmentation mask of the knee (optional).
    :param side: str: Side of the image (not patient!), either 'left' or 'right'.
    :param femur_label: int: The label of the femur in the segmentation mask.
    :param isotropic: bool: Whether the image has isotropic voxels.
    :param plot: pv.Plotter: A PyVista plotter to visualize the femoral offset (optional).
    :return: The femoral offset in mm.
    """
    r, c = get_femoral_head_center(hip_image.array, side=side, segmentation_label=femur_label, isotropic=isotropic,
                                   spacing=hip_image.spacing)
    start, end = get_femoral_shaft_axis(hip_image.array, knee_mask=(knee_image.array if knee_image is not None else None), femur_label=femur_label, isotropic=isotropic)

    _, projection_vector = get_vector_through_point_perpendicular_to_line(start, (end - start), c)

    c_world = hip_image.transform_index_to_physical_point(c)
    projection_vector_world = hip_image.transform_index_to_physical_point(projection_vector)
    femoral_offset = np.linalg.norm(c_world - projection_vector_world)

    if plot:
        femur_coords = np.argwhere(hip_image.array == femur_label).astype(np.float32)
        for i, coord in enumerate(femur_coords):
            femur_coords[i] = hip_image.transform_index_to_physical_point(coord)

        start_world = hip_image.transform_index_to_physical_point(start)
        end_world = hip_image.transform_index_to_physical_point(end)

        plot.add_mesh(pv.PolyData(femur_coords), color=('g' if side == 'left' else 'y'), opacity=.1)
        plot.add_lines(np.array([start_world, end_world]), color='red', width=5)
        plot.add_lines(np.array([c_world, projection_vector_world]), color='red', width=5)

    return femoral_offset

def calculate_femoral_offset_projected(hip_image: Segmentation, knee_image: Optional[Image] = None, side: str = 'left', femur_label: int = 1, isotropic: bool = False, ct: bool = False) -> float:
    """
    Calculate the femoral offset, i.e. the distance between the femoral head center and the femoral shaft axis.
    Landmarks are projected to the coronal plane before final calculations.
    :param hip_image: Image: A segmentation mask of the proximal femur.
    :param knee_image: Image: A segmentation mask of the knee (optional).
    :param side: str: Side of the image (not patient!), either 'left' or 'right'.
    :param femur_label: int: The label of the femur in the segmentation mask.
    :param isotropic: bool: Whether the image has isotropic voxels.
    :param ct: bool: Whether the image is a CT scan.
    :return:
    """
    if knee_image is None:
        # the hip-only path (NaKo, CT): landmarks and value come from the landmark getter
        return get_femoral_offset_projected_landmarks(hip_image, side, femur_label, isotropic, ct).values[side]

    _, c, start, end = _femoral_offset_landmark_search(hip_image, knee_image, side, femur_label, isotropic, ct)
    return _projected_femoral_offset(c, start, end)


def _femoral_offset_landmark_search(hip_image: Segmentation, knee_image: Optional[Image], side: str, femur_label: int,
                                    isotropic: bool, ct: bool) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Find the femoral head centre and the shaft-axis endpoints of the projected femoral offset.

    Shared by ``get_femoral_offset_projected_landmarks`` and the knee path of
    ``calculate_femoral_offset_projected``. The half is searched with its own ``side`` (no mirror),
    exactly as the offset always has been.
    :param hip_image: A segmentation mask of the proximal femur (an image half).
    :param knee_image: A segmentation mask of the knee, or ``None`` (MRI only; ignored with ``ct``).
    :param side: Side of the image (not patient!), either 'left' or 'right'.
    :param femur_label: The label of the femur in the segmentation mask.
    :param isotropic: Whether the image has isotropic voxels (MRI only).
    :param ct: Whether the image is a whole-leg CT; then all three landmarks are physical mm points.
    :return: ``(r, head_center, shaft_start, shaft_end)``: the head radius and the three landmarks,
        unprojected -- index points of ``hip_image`` for MRI, physical mm for CT.
    """
    if ct:
        r, c = get_femoral_head_center_ct(hip_image, segmentation_label=femur_label, side=side)
        start, end = get_femoral_shaft_axis_ct(hip_image, segmentation_label=femur_label)
    else:
        r, c = get_femoral_head_center(hip_image.array, side=side, segmentation_label=femur_label, isotropic=isotropic,
                                   spacing=hip_image.spacing)
        start, end = get_femoral_shaft_axis(hip_image.array,
                                            knee_mask=(knee_image.array if knee_image is not None else None),
                                            femur_label=femur_label, isotropic=isotropic)
    return r, c, start, end


def _projected_femoral_offset(c: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    """
    The distance from the head centre to the shaft axis after projecting all three onto the coronal plane.

    The arithmetic ``calculate_femoral_offset_projected`` has always used; keep it bit-identical.
    :param c: Femoral head centre.
    :param start: First shaft-axis endpoint.
    :param end: Second shaft-axis endpoint (same frame as the other two).
    :return: The offset, in the units of the input frame (voxels for MRI indices, mm for CT).
        The projection zeroes the second (y) component of each point.
    """
    c = np.array([c[0], 0, c[2]])  # zero out coronal component
    start = np.array([start[0], 0, start[2]])
    end = np.array([end[0], 0, end[2]])

    _, projection_vector = get_vector_through_point_perpendicular_to_line(start, (end - start), c)

    femoral_offset = np.linalg.norm(c - projection_vector)

    return femoral_offset


def get_femoral_offset_projected_landmarks(hip_image: Segmentation, side: str = 'left', femur_label: int = 1,
                                           isotropic: bool = False, ct: bool = False) -> HipLandmarks:
    """
    The landmarks of the hip-only projected femoral offset (``calculate_femoral_offset_projected`` with
    ``knee_image=None``) and its value.

    ``calculate_femoral_offset_projected`` reads its hip-only value from here, so ``values[side]`` is
    bit-identical to ``calculate_femoral_offset_projected(hip_image, None, side, ...)``. The half is
    measured directly with its own ``side`` (no mirror), so every index point is an index of
    ``hip_image`` and is converted to world mm with ``hip_image`` itself. The points are the
    **unprojected** landmarks; the value is the distance after zeroing their second (index y)
    component. On the MRI path the value is in voxels (mm only for 1 mm voxels, as on NaKo).

    With ``ct=True`` the CT landmark functions return physical mm points and the value is computed in
    mm with the *world* y zeroed; ``points_physical`` then holds those points as returned and
    ``points_index`` their indices in ``hip_image`` (``transform_physical_point_to_index``), so the
    value's frame is the physical one there.
    :param hip_image: A segmentation mask of the proximal femur (one image half, LPI).
    :param side: Side of the image (not patient!), either 'left' or 'right'.
    :param femur_label: The label of the femur in the segmentation mask.
    :param isotropic: Whether the image has isotropic voxels (MRI only).
    :param ct: Whether the image is a whole-leg CT.
    :return: A ``HipLandmarks`` with ``values[side]`` = the projected offset; points ``head_center``,
        ``shaft_low`` and ``shaft_high`` (the shaft-axis endpoints as the shaft function returns them,
        first then second); scalars ``head_radius`` (as the head-centre function returns it).
    """
    r, c, start, end = _femoral_offset_landmark_search(hip_image, None, side, femur_label, isotropic, ct)
    offset = _projected_femoral_offset(c, start, end)

    native = {'head_center': np.array(c, dtype=float), 'shaft_low': np.array(start, dtype=float),
              'shaft_high': np.array(end, dtype=float)}
    if ct:
        points_physical = native
        points_index = {name: _physical_to_index(hip_image, point) for name, point in native.items()}
    else:
        points_index = native
        points_physical = {name: _index_to_physical(hip_image, point) for name, point in native.items()}
    return HipLandmarks(values={side: offset}, points_index=points_index, points_physical=points_physical,
                        scalars={'head_radius': float(r)})
