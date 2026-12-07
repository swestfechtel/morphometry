"""The NaKo measurements return the same values with and without ``plot=`` (the production plot path).

``scripts/process_nako.py`` calls ``calculate_ccd`` (both image sides, onto a ``pv.Plotter``),
``calculate_acetabular_anteversion``, ``calculate_center_edge_angle`` (projected, with the case's MR
image) and ``calculate_anteversion_head_line`` with a plot target, and writes ``NaN`` into the cohort
table whenever a call raises. The viewer export and the characterization goldens measure *without*
``plot``. So a plot-only exception, or a plot branch that alters a value, would make the production
table silently differ from what the viewer shows. This test pins, on the first NaKo sample case, that
every one of those calls returns exactly the same value (or raises the same exception type) with and
without its plot target.
"""
import math
import warnings
from pathlib import Path

import matplotlib
import pytest

matplotlib.use('Agg')
from matplotlib import pyplot as plt  # noqa: E402

from morphometry.image_io import Segmentation, split_image_left_right  # noqa: E402
from morphometry.measurements.hip import (  # noqa: E402
    calculate_acetabular_anteversion, calculate_anteversion_head_line, calculate_ccd,
    calculate_center_edge_angle)
from tests import data_paths, nako_cases  # noqa: E402

pytestmark = pytest.mark.needs_nako

#: Directory of the NaKo MR images (``<stem>_0000.nii.gz``), as ``process_nako.py`` reads them.
NIFTI_DIR = Path('/home/simon/Data/NaKo_sample/nifti')


def _load(path: Path) -> Segmentation:
    """Load a NaKo segmentation exactly as ``scripts/process_nako.py`` does (LPI + ``remove_outliers``).

    :param path: The segmentation file.
    :return: The loaded mask.
    """
    mask = Segmentation('nibabel')
    mask.read_image(path)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mask.transform_coordinate_system()
        mask.remove_outliers()
    return mask


def _outcome(fn, *args, **kwargs):
    """Call ``fn`` and return its result, or the exception type it raised (so failures compare too).

    :param fn: The measurement function.
    :return: ``('value', result)`` or ``('raised', exception type)``.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return 'value', fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - production turns any exception into NaN
        return 'raised', type(exc)


def _same(a, b) -> bool:
    """Exact equality of two outcomes, element-wise for tuples, with NaN equal to NaN.

    :param a: An outcome of :func:`_outcome`.
    :param b: Another outcome.
    :return: Whether they are identical.
    """
    if a[0] != b[0]:
        return False
    if a[0] == 'raised':
        return a[1] is b[1]
    x, y = a[1], b[1]
    if isinstance(x, tuple) != isinstance(y, tuple):
        return False
    xs, ys = (x, y) if isinstance(x, tuple) else ((x,), (y,))
    if len(xs) != len(ys):
        return False
    for u, v in zip(xs, ys):
        if isinstance(u, float) and isinstance(v, float) and math.isnan(u) and math.isnan(v):
            continue
        if u != v:
            return False
    return True


@pytest.fixture(scope='module')
def case():
    """The first NaKo sample case: ``(segmentation path, MR image path or None)``, or skip."""
    seg_dir = data_paths.NAKO_SAMPLE_DIR
    first = nako_cases.first_case(seg_dir)
    if first is None:
        pytest.skip(f'No NaKo segmentations in {seg_dir}')
    image = NIFTI_DIR / f'{first}_30_PD_FS_SPC_COR_0000.nii.gz'
    return seg_dir / f'{first}{nako_cases.FILE_SUFFIX}', (str(image) if image.exists() else None)


def test_ccd_plot_path_is_value_neutral(case):
    """``calculate_ccd`` on both image halves: same values with and without a ``pv.Plotter``."""
    pv = pytest.importorskip('pyvista')
    plain_left, plain_right = split_image_left_right(_load(case[0]))
    plot_left, plot_right = split_image_left_right(_load(case[0]))
    plotter = pv.Plotter(off_screen=True)
    try:
        for side, plain, plotted in (('left', plain_left, plot_left), ('right', plain_right, plot_right)):
            without = _outcome(calculate_ccd, plain, None, side, 1, isotropic=True)
            with_plot = _outcome(calculate_ccd, plotted, None, side, 1, isotropic=True, plot=plotter)
            assert _same(without, with_plot), (side, without, with_plot)
    finally:
        plotter.close()


@pytest.mark.parametrize('name', ['acetabular_anteversion', 'center_edge_angle', 'anteversion_head_line'])
def test_axes_plot_paths_are_value_neutral(case, name):
    """AAV, projected CE (with the MR image when present) and the head-line torsion: plot-neutral."""
    # (function, positional args, kwargs of both calls, extra kwargs of the plot call only). The plain
    # call is the one the viewer export makes; the plot call is the one process_nako.py makes.
    calls = {
        'acetabular_anteversion': (calculate_acetabular_anteversion, (1, 3), {'isotropic': True}, {}),
        'center_edge_angle': (calculate_center_edge_angle, (1, 3), {'isotropic': True, 'project': True},
                              {'image_path': case[1]}),
        'anteversion_head_line': (calculate_anteversion_head_line, (1,), {'isotropic': True}, {}),
    }
    fn, args, kwargs, plot_only = calls[name]
    without = _outcome(fn, _load(case[0]), *args, **kwargs)
    fig, ax = plt.subplots()
    try:
        with_plot = _outcome(fn, _load(case[0]), *args, plot=ax, **kwargs, **plot_only)
    finally:
        plt.close('all')
    assert without[0] == 'value', (name, without)  # the first case measures; a raise would hide a regression
    assert _same(without, with_plot), (name, without, with_plot)
