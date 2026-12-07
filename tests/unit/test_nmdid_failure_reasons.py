"""The ``failure_reasons`` column of ``scripts/process_nmdid.py`` and its shard-header guard.

No image data needed: the reason text is built from real exceptions raised inside the library, and
the header guard runs on small CSV files in a temporary directory.
"""
import csv
import importlib.util
import pathlib

import numpy as np
import pytest

_SCRIPT = pathlib.Path(__file__).resolve().parents[2] / 'scripts' / 'process_nmdid.py'
_spec = importlib.util.spec_from_file_location('script_process_nmdid_failure_reasons', _SCRIPT)
pn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pn)

from morphometry.utils import find_notch  # noqa: E402  (after the script put the repo on sys.path)


def _raise(exc):
    raise exc


def _library_error():
    """A real exception raised inside the morphometry package (an empty section)."""
    try:
        find_notch(np.zeros((5, 5)))
    except ValueError as exc:
        return exc
    raise AssertionError('find_notch did not raise on an empty section')


def test_reason_names_the_innermost_library_function():
    """The frame reported is the library function that raised, not the script's lambda."""
    exc = _library_error()
    assert pn._failure_reason(exc) == 'ValueError@find_notch: find_notch: the section is empty'


def test_reason_falls_back_to_the_innermost_frame_outside_the_library():
    try:
        _raise(IndexError('index 0 is out of bounds'))
    except IndexError as exc:
        assert pn._failure_reason(exc) == 'IndexError@_raise: index 0 is out of bounds'


def test_reason_message_cannot_break_the_column_structure():
    """';', '=' and line breaks are replaced, long messages are cut, an empty message is omitted."""
    try:
        _raise(RuntimeError('a; b = c\nd' + 'x' * 500))
    except RuntimeError as exc:
        reason = pn._failure_reason(exc)
    assert ';' not in reason and '=' not in reason and '\n' not in reason
    assert reason.startswith('RuntimeError@_raise: a, b : c d')
    message = reason.split(': ', 1)[1]
    assert len(message) == pn.FAILURE_REASON_MAX_MESSAGE and message.endswith('...')
    try:
        _raise(ValueError())
    except ValueError as exc:
        assert pn._failure_reason(exc) == 'ValueError@_raise'


def test_measure_records_a_reason_per_key_and_leaves_values_unchanged():
    results, failures, reasons = {}, [], {}
    pn._measure(results, failures, ('a', 'b'), lambda: _raise(_library_error()), reasons=reasons)
    pn._measure(results, failures, 'c', lambda: 1.5, reasons=reasons)
    assert np.isnan(results['a']) and np.isnan(results['b']) and results['c'] == 1.5
    assert failures == ['a', 'b']
    assert reasons == {'a': 'ValueError@find_notch: find_notch: the section is empty',
                       'b': 'ValueError@find_notch: find_notch: the section is empty'}
    # without ``reasons`` the old behaviour is untouched
    results2, failures2 = {}, []
    pn._measure(results2, failures2, 'a', lambda: _raise(ValueError('x')))
    assert failures2 == ['a'] and np.isnan(results2['a'])


def test_join_reasons_is_sorted_and_empty_when_nothing_failed():
    assert pn._join_reasons({}) == ''
    assert pn._join_reasons({'tibial_torsion': 'B', 'femoral_torsion': 'A'}) == \
        'femoral_torsion=A;tibial_torsion=B'


def test_failure_reasons_column_sits_after_failed():
    assert pn.FIELDNAMES.index('failure_reasons') == pn.FIELDNAMES.index('failed') + 1


def _write(path, header, rows=()):
    with open(path, 'w', newline='') as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def test_resume_refuses_a_shard_written_without_the_column(tmp_path):
    old = [f for f in pn.FIELDNAMES if f != 'failure_reasons']
    shard = tmp_path / 'shard_000.csv'
    _write(shard, old, [['case-1', 'left'] + [''] * (len(old) - 2)])
    with pytest.raises(ValueError, match='shard_000.csv has header'):
        pn._read_done(shard)


def test_resume_reads_a_shard_with_the_current_header(tmp_path):
    shard = tmp_path / 'shard_000.csv'
    _write(shard, pn.FIELDNAMES, [['case-1', 'left'] + [''] * (len(pn.FIELDNAMES) - 2)])
    assert pn._read_done(shard) == {'case-1'}


def test_merge_refuses_mixed_headers_and_writes_nothing(tmp_path):
    old = [f for f in pn.FIELDNAMES if f != 'failure_reasons']
    _write(tmp_path / 'shard_000.csv', pn.FIELDNAMES)
    _write(tmp_path / 'shard_001.csv', old)
    merged = tmp_path / 'morphometry.csv'
    with pytest.raises(ValueError, match='shard_001.csv has header'):
        pn.merge_shards(tmp_path, merged)
    assert not merged.exists()


def test_measure_case_reasons_cover_exactly_the_failed_keys(monkeypatch):
    """Every key in ``failed`` has a reason and nothing else does, including the both-sides
    measurements (listed with side suffixes, as ``failed`` lists them), a refused CE side, and the
    torsions lost to a failed knee/ankle split. The measurement functions are stubbed, so this runs
    the script's bookkeeping, not the library."""
    from types import SimpleNamespace

    monkeypatch.setattr(pn, 'load_case', lambda path: SimpleNamespace())
    monkeypatch.setattr(pn, 'split_legs', lambda seg: ({'left': 'L', 'right': 'R'}, seg, {'left': '', 'right': ''}))
    monkeypatch.setattr(pn, 'calculate_center_edge_angle', lambda *a, **k: (np.nan, 25.0))  # left refused
    monkeypatch.setattr(pn, 'calculate_acetabular_anteversion', lambda *a, **k: _raise(ValueError('no rim')))

    def split(leg, *a, **k):
        if leg == 'R':
            raise ValueError('split_ct_image: the knee crop is empty or inverted')
        return None, (None, 'knee', 'ankle')

    monkeypatch.setattr(pn, 'split_ct_image', split)
    monkeypatch.setattr(pn, 'calculate_ccd_ct', lambda *a, **k: (140.0, 135.0))
    monkeypatch.setattr(pn, 'calculate_bone_length_ct', lambda *a, **k: 400.0)
    monkeypatch.setattr(pn, 'calculate_femoral_offset_projected', lambda *a, **k: 40.0)
    monkeypatch.setattr(pn, 'condylar_qc', lambda *a, **k: '')
    monkeypatch.setattr(pn, 'calculate_femoral_torsion_ct',
                        lambda *a, **k: _raise(RuntimeError('Could not find a plausible trochanter minor')))
    monkeypatch.setattr(pn, 'calculate_tibial_torsion', lambda *a, **k: 30.0)
    monkeypatch.setattr(pn, 'calculate_mechanical_axis_deviation', lambda *a, **k: 5.0)
    monkeypatch.setattr(pn, 'calculate_hip_knee_ankle_angle', lambda *a, **k: 3.0)
    monkeypatch.setattr(pn, 'murphy_qc', lambda *a, **k: '')
    monkeypatch.setattr(pn, 'plausibility_flags', lambda *a, **k: '')

    rows = {r['side']: r for r in pn.measure_case(pathlib.Path('case-1_seg.nii.gz'))}
    for side, row in rows.items():
        failed = set(row['failed'].split(';'))
        reasons = dict(e.split('=', 1) for e in row['failure_reasons'].split(';'))
        assert set(reasons) == failed, side
    left = dict(e.split('=', 1) for e in rows['left']['failure_reasons'].split(';'))
    right = dict(e.split('=', 1) for e in rows['right']['failure_reasons'].split(';'))
    assert left['center_edge_angle_left'].startswith('NaN@_center_edge_angle_or_nan')
    assert 'center_edge_angle_right' not in left and 'center_edge_angle_left' not in right
    assert left['acetabular_version_right'] == 'ValueError@_raise: no rim'
    assert left['femoral_torsion'].startswith('RuntimeError@_raise: Could not find a plausible trochanter')
    assert right['femoral_torsion'].startswith('split_ct_image failed: ValueError@split: ')
    assert rows['left']['tibial_torsion'] == 30.0  # values untouched
