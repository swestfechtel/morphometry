"""``build_payload`` of ``scripts/export_nako_viewer.py`` on real NaKo cases.

``build_payload`` runs all of its own cross-checks (each value against a fresh ``calculate_*`` call,
against ``eval.xlsx``, against a physical-space recompute, and every point on its own image half)
and raises if one fails, so building a payload without an exception *is* the check. These tests add
the payload's shape: both patient sides of every parameter, the size budget, and how a failed side
is represented (a case whose head-line torsion is NaN on one patient side in ``eval.xlsx``, found
at test time by :func:`tests.nako_cases.failed_side_case` -- that side has no Murphy landmarks, and
the other side falls back to the image x-axis). No participant id is named here.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from tests import data_paths, nako_cases

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts import export_nako_viewer as ex  # noqa: E402

pytestmark = pytest.mark.needs_nako


def _case_path(case_id=None):
    """The segmentation file of a NaKo sample case (the first sorted one by default), or skip.

    :param case_id: Case id, or ``None`` for the first case.
    :return: The path.
    """
    d = data_paths.NAKO_SAMPLE_DIR
    files = sorted(d.glob(f'*{ex.FILE_SUFFIX}')) if d.exists() else []
    if not files:
        pytest.skip(f'No NaKo segmentations in {d}')
    if case_id is None:
        return files[0]
    path = d / f'{case_id}{ex.FILE_SUFFIX}'
    if not path.exists():
        pytest.skip(f'the failed-side case is not in {d}')
    return path


def _failed_side_case():
    """The failed-side case and its failed patient side (see :mod:`tests.nako_cases`), or skip.

    :return: ``(case_id, patient_side)``.
    """
    found = nako_cases.failed_side_case(data_paths.NAKO_SAMPLE_DIR, ex.DEFAULT_EVAL)
    if found is None:
        pytest.skip('no NaKo sample case with a NaN head-line torsion side (or no data / eval.xlsx)')
    return found


def _build(path):
    """Load a case as the export does and build its payload (all checks run inside).

    :param path: Segmentation file.
    :return: The payload.
    """
    if not ex.DEFAULT_EVAL.exists():
        pytest.skip(f'eval table not found at {ex.DEFAULT_EVAL}')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return ex.build_payload(ex.case_id_of(path), ex.load_mask(path))


def test_build_payload_nako_sample():
    """One real case: every parameter has both patient sides, all checks pass, size < 2.5 MB."""
    path = _case_path()
    payload = _build(path)
    assert payload['case'] == ex.case_id_of(path)
    assert set(payload['meshes']) == {'femur', 'cartilage', 'acetabulum'}
    assert set(payload['parameters']) == set(ex.PARAMETERS)
    for name, rec in payload['parameters'].items():
        for side in ('patient_right', 'patient_left'):
            assert 'value' in rec[side], (name, side)
            if rec[side]['value'] is not None:
                assert rec[side]['points'], (name, side)
    assert payload['parameters']['torsion']['reference'] in ('head_line', 'x_axis')
    assert len(json.dumps(payload)) < 2.5e6


def test_build_payload_failed_side():
    """A case with one failed torsion side: that side is null with an error and no points."""
    case_id, failed_side = _failed_side_case()
    payload = _build(_case_path(case_id))
    torsion = payload['parameters']['torsion']
    assert torsion['reference'] == 'x_axis'
    failed = torsion[failed_side]
    assert failed['value'] is None and failed['error'] and 'points' not in failed
    other = 'patient_right' if failed_side == 'patient_left' else 'patient_left'
    survivor = torsion[other]
    assert survivor['value'] is not None
    assert 'other_head_center' not in survivor['points']


def test_build_payload_ce_carries_head_line():
    """Each measured CE side carries the other head centre, and its vertical reference is perpendicular
    to the head line in the coronal projection, so the viewer's head line is the one CE is built on."""
    payload = _build(_case_path())
    axes = np.array([payload['frame']['index_axes'][a] for a in 'xyz']).T
    y = axes[:, 1] / np.linalg.norm(axes[:, 1])
    coronal = lambda v: np.asarray(v, float) - np.dot(v, y) * y
    measured = 0
    for side in ('patient_right', 'patient_left'):
        rec = payload['parameters']['CE'][side]
        if rec['value'] is None:
            continue
        measured += 1
        p = rec['points']
        head = np.asarray(p['head_center'], float)
        line = coronal(head - np.asarray(p['other_head_center'], float))
        ref = coronal(np.asarray(p['reference_tip'], float) - head)
        cos = np.dot(line, ref) / np.linalg.norm(line) / np.linalg.norm(ref)
        assert abs(cos) < 1e-6
    assert measured
