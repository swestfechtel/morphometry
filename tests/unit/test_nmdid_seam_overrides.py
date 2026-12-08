"""Unit tests for ``scripts/process_nmdid.py``'s seam overrides (no data needed).

``apply_seam_overrides`` turns the reviewed seam decisions (``seam_overrides.csv``) into the case
list: ``exclude`` cases are dropped, ``shift`` cases are replaced by their rebuilt segmentation,
``header`` and unlisted cases are kept. It must refuse every disagreement between the CSV and the
replacement directory, because each one would silently measure a wrong volume.
"""
import importlib.util
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / 'scripts' / 'process_nmdid.py'


@pytest.fixture(scope='module')
def nmdid():
    """Import ``scripts/process_nmdid.py`` as a module (it is not a package member)."""
    spec = importlib.util.spec_from_file_location('process_nmdid_seam_under_test', _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _touch(directory: Path, *cases) -> list:
    """Create empty ``<case>_seg.nii.gz`` files and return their paths."""
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for case in cases:
        path = directory / f'{case}_seg.nii.gz'
        path.touch()
        paths.append(path)
    return paths


def _overrides(tmp_path: Path, rows, header='case,action,dz_mm') -> Path:
    """Write a ``seam_overrides.csv`` with the given ``(case, action)`` rows."""
    path = tmp_path / 'seam_overrides.csv'
    path.write_text(header + '\n' + ''.join(f'{c},{a},0\n' for c, a in rows))
    return path


def test_drops_excluded_replaces_shifted_keeps_the_rest(nmdid, tmp_path):
    cohort = _touch(tmp_path / 'segmentations', 'case-1', 'case-2', 'case-3', 'case-4')
    rebuilt = _touch(tmp_path / 'restitched', 'case-2')
    csv_path = _overrides(tmp_path, [('case-2', 'shift'), ('case-3', 'exclude'), ('case-4', 'header')])

    out = nmdid.apply_seam_overrides(cohort, csv_path, tmp_path / 'restitched')

    assert out == sorted([cohort[0], rebuilt[0], cohort[3]])


def test_shift_case_without_replacement_is_refused(nmdid, tmp_path):
    cohort = _touch(tmp_path / 'segmentations', 'case-1', 'case-2')
    _touch(tmp_path / 'restitched')  # empty directory
    csv_path = _overrides(tmp_path, [('case-2', 'shift')])

    with pytest.raises(ValueError, match='case-2'):
        nmdid.apply_seam_overrides(cohort, csv_path, tmp_path / 'restitched')
    with pytest.raises(ValueError, match='no replacement directory'):
        nmdid.apply_seam_overrides(cohort, csv_path, None)


def test_replacement_without_reviewed_shift_is_refused(nmdid, tmp_path):
    cohort = _touch(tmp_path / 'segmentations', 'case-1', 'case-2')
    _touch(tmp_path / 'restitched', 'case-2', 'case-1')
    csv_path = _overrides(tmp_path, [('case-2', 'shift'), ('case-1', 'header')])

    with pytest.raises(ValueError, match='case-1'):
        nmdid.apply_seam_overrides(cohort, csv_path, tmp_path / 'restitched')


def test_shift_case_filtered_out_upstream_is_not_added_back(nmdid, tmp_path):
    cohort = _touch(tmp_path / 'segmentations', 'case-1')
    _touch(tmp_path / 'restitched', 'case-2')
    csv_path = _overrides(tmp_path, [('case-2', 'shift')])

    assert nmdid.apply_seam_overrides(cohort, csv_path, tmp_path / 'restitched') == cohort


def test_unknown_action_and_missing_column_are_refused(nmdid, tmp_path):
    cohort = _touch(tmp_path / 'segmentations', 'case-1')
    with pytest.raises(ValueError, match='unknown action'):
        nmdid.apply_seam_overrides(cohort, _overrides(tmp_path, [('case-1', 'restitch')]))
    with pytest.raises(ValueError, match='missing column'):
        nmdid.apply_seam_overrides(cohort, _overrides(tmp_path, [('case-1', 'shift')], header='case,verdict,dz'))


def test_replacements_require_seam_overrides_on_the_command_line(nmdid, tmp_path):
    _touch(tmp_path / 'segmentations', 'case-1')
    with pytest.raises(SystemExit):
        nmdid.main(['-i', str(tmp_path / 'segmentations'), '-o', str(tmp_path / 'out'),
                    '--replacements', str(tmp_path / 'restitched')])
