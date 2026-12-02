"""Unit tests of the data-free parts of ``scripts/export_nako_viewer.py``.

They pin the case-file naming, the image-side to patient-side mapping, the ``index.js`` /
``case_NN.js`` formats (round trips through :func:`scripts.viewer_export.crypto.decrypt`), the
physical-space recompute formulas on hand-built points with known answers, the value comparison
rule, and that every run deletes and rewrites ``site/data/`` (with ``load_mask`` and
``build_payload`` monkeypatched, so no NaKo data is needed). The mesh and crypto helpers themselves
are tested in ``test_viewer_export.py``.
"""
import base64
import concurrent.futures
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts import export_nako_viewer as ex  # noqa: E402
from scripts.viewer_export.crypto import CHECK_PLAINTEXT, decrypt, derive_key  # noqa: E402

#: Frame of an LPI voxel grid in RAS world (index x -> patient left, y -> posterior, z -> inferior).
LPI_FRAME = {'index_axes': {'x': [-1.0, 0.0, 0.0], 'y': [0.0, -1.0, 0.0], 'z': [0.0, 0.0, -1.0]},
             'patient': {'R': [1.0, 0.0, 0.0], 'A': [0.0, 1.0, 0.0], 'S': [0.0, 0.0, 1.0]}}


def test_case_file_names_sorted():
    """Case files are numbered over the sorted case ids, from ``case_01``."""
    assert ex.case_file_names(['3', '1', '2']) == [('case_01', '1'), ('case_02', '2'), ('case_03', '3')]


def test_image_side_to_patient_side():
    """In LPI the image-left half is the patient's right, and vice versa."""
    assert ex.image_side_to_patient_side('left') == 'patient_right'
    assert ex.image_side_to_patient_side('right') == 'patient_left'
    with pytest.raises(ValueError):
        ex.image_side_to_patient_side('patient_left')


def test_index_js_format():
    """``index.js`` is one ``window.NAKO_VIEWER.index({...});`` call whose blobs decrypt."""
    salt = os.urandom(16)
    key = derive_key('pw', salt, 1000)
    cases = [{'file': 'case_01', 'case': '1', 'values': {'CCD': {'patient_right': 130.0, 'patient_left': None}}}]
    text = ex.index_js_text(key, salt, 1000, cases)
    prefix, suffix = 'window.NAKO_VIEWER.index(', ');\n'
    assert text.startswith(prefix) and text.endswith(suffix)
    meta = json.loads(text[len(prefix):-len(suffix)])
    assert meta['version'] == 1 and meta['kdf'] == 'PBKDF2-SHA256' and meta['iterations'] == 1000
    assert base64.b64decode(meta['salt']) == salt
    assert decrypt(key, meta['check'], 'check') == CHECK_PLAINTEXT  # raw bytes, not JSON
    assert json.loads(decrypt(key, meta['cases'], 'index')) == cases
    assert ex.read_index_js(text, key) == cases


def test_case_js_format():
    """``case_NN.js`` registers one blob whose AAD is the file name."""
    key = derive_key('pw', b'0' * 16, 1000)
    text = ex.case_js_text(key, 'case_07', {'case': '1'})
    prefix = 'window.NAKO_VIEWER.register("case_07", "'
    assert text.startswith(prefix) and text.endswith('");\n')
    blob = text[len(prefix):-len('");\n')]
    assert json.loads(decrypt(key, blob, 'case_07')) == {'case': '1'}


def test_physical_value_formulas():
    """The five physical-space formulas on hand-built points with known answers."""
    # CCD: neck 45 deg up-lateral, shaft vertical -> 135 deg (folded to the obtuse angle)
    ccd = {'head_center': [0, 0, 0], 'neck_center': [-10, 0, -10], 'shaft_low': [-10, 0, -100],
           'shaft_high': [-10, 0, -20]}
    assert ex.physical_value('CCD', ccd, LPI_FRAME) == pytest.approx(135.0)
    # torsion against the head line (along R): neck turned 20 deg in the axial plane; z is ignored
    t = np.radians(20)
    tors = {'head_center': [0, 0, 0], 'neck_base': [-np.cos(t) * 30, -np.sin(t) * 30, -25],
            'other_head_center': [-180, 0, 3]}
    assert ex.physical_value('torsion', tors, LPI_FRAME) == pytest.approx(20.0)
    assert ex.physical_value('torsion', {k: tors[k] for k in ('head_center', 'neck_base')}, LPI_FRAME,
                             reference='x_axis') == pytest.approx(20.0)
    # AAV: rim line 30 deg off the A direction (the axial normal of a head line along R)
    a = np.radians(30)
    aav = {'head_center': [0, 0, 0], 'other_head_center': [-180, 0, 0],
           'rim_posterior': [0, -10, 5], 'rim_anterior': [-20 * np.sin(a), -10 + 20 * np.cos(a), 5]}
    assert ex.physical_value('AAV', aav, LPI_FRAME) == pytest.approx(30.0)
    # CE: edge 25 deg lateral of the vertical reference; the index-y component is removed
    c = np.radians(25)
    ce = {'head_center': [0, 0, 0], 'reference_tip': [0, 7, 100],
          'lateral_edge': [-np.sin(c) * 20, -4, np.cos(c) * 20], 'band_top': [0, 0, 5]}
    assert ex.physical_value('CE', ce, LPI_FRAME) == pytest.approx(25.0)
    # offset: head 40 mm medial of a vertical shaft line; y is ignored
    off = {'head_center': [40, 9, 0], 'shaft_low': [0, 0, -100], 'shaft_high': [0, -3, -20]}
    assert ex.physical_value('offset', off, LPI_FRAME) == pytest.approx(40.0)
    with pytest.raises(ValueError):
        ex.physical_value('alpha', ccd, LPI_FRAME)


def test_values_agree():
    """Cross-check equality: within the tolerance, NaN (or None) equals NaN, a value never equals NaN."""
    assert ex.values_agree(1.0, 1.0 + 5e-7, 1e-6)
    assert not ex.values_agree(1.0, 1.0 + 5e-6, 1e-6)
    assert ex.values_agree(np.nan, np.nan, 1e-6)
    assert ex.values_agree(None, np.nan, 1e-6)
    assert not ex.values_agree(1.0, np.nan, 1e-6)
    assert ex.values_agree(13.15, 13.1, ex.EVAL_TOLERANCE)
    assert not ex.values_agree(13.2, 13.1, ex.EVAL_TOLERANCE)


def _fake_payload(case_id, mask=None, **kwargs):
    """A minimal payload standing in for :func:`build_payload` (no data, no checks).

    :param case_id: Case id.
    :param mask: Ignored.
    :param kwargs: Ignored (e.g. ``eval_table``).
    :return: A payload dict with one value per parameter and patient side.
    """
    side = {'value': 1.5, 'points': {'head_center': [0.0, 0.0, 0.0]}}
    return {'case': case_id, 'frame': LPI_FRAME, 'meshes': {},
            'parameters': {p: {'patient_right': side, 'patient_left': side} for p in ex.PARAMETERS}}


def _fake_segmentations(tmp_path, cases):
    """Create empty, correctly named segmentation files.

    :param tmp_path: Base directory.
    :param cases: Case ids.
    :return: The segmentation directory.
    """
    seg = tmp_path / 'seg'
    seg.mkdir()
    for case in cases:
        (seg / f'{case}{ex.FILE_SUFFIX}').write_bytes(b'')
    return seg


def test_data_dir_is_rewritten(tmp_path, monkeypatch):
    """A run deletes ``site/data/`` first, so files from an earlier export (another salt) are gone."""
    seg = _fake_segmentations(tmp_path, ('3', '1'))
    out = tmp_path / 'out'
    stale = out / 'site' / 'data' / 'case_99.js'
    stale.parent.mkdir(parents=True)
    stale.write_text('stale')
    monkeypatch.setattr(ex, 'load_mask', lambda path: None)
    monkeypatch.setattr(ex, 'build_payload', _fake_payload)
    monkeypatch.setenv('NAKO_VIEWER_PASSWORD', 'pw')
    monkeypatch.setenv('NAKO_VIEWER_ITERATIONS', '1000')
    monkeypatch.setenv('NAKO_VIEWER_ALLOW_WEAK_KDF_FOR_TESTS', '1')

    assert ex.main(['--segmentations', str(seg), '--out', str(out), '--workers', '1']) == 0

    data = out / 'site' / 'data'
    assert not stale.exists()
    assert sorted(p.name for p in data.iterdir()) == ['case_01.js', 'case_02.js', 'index.js']
    assert (out / 'site' / 'index.html').exists() and (out / 'site' / 'viewer.js').exists()
    assert not (out / 'site' / 'tests').exists()
    assert json.loads((out / 'plain' / 'case_01.json').read_text())['case'] == '1'
    text = (data / 'index.js').read_text()
    meta = json.loads(text[len('window.NAKO_VIEWER.index('):-len(');\n')])
    assert meta['iterations'] == 1000
    key = derive_key('pw', base64.b64decode(meta['salt']), 1000)
    cases = ex.read_index_js(text, key)
    assert [c['case'] for c in cases] == ['1', '3']
    assert cases[0]['values']['CCD'] == {'patient_right': 1.5, 'patient_left': 1.5}


def test_failed_case_gives_nonzero_exit(tmp_path, monkeypatch):
    """A case whose build raises is skipped, the others are written, and the exit code is non-zero."""
    seg = _fake_segmentations(tmp_path, ('1', '2'))

    def build(case_id, mask=None, **kwargs):
        """Fail on case 2, else return the fake payload."""
        if case_id == '2':
            raise ex.ExportCheckError('case 2: synthetic check failure')
        return _fake_payload(case_id)

    monkeypatch.setattr(ex, 'load_mask', lambda path: None)
    monkeypatch.setattr(ex, 'build_payload', build)
    monkeypatch.setenv('NAKO_VIEWER_PASSWORD', 'pw')
    monkeypatch.setenv('NAKO_VIEWER_ITERATIONS', '1000')
    monkeypatch.setenv('NAKO_VIEWER_ALLOW_WEAK_KDF_FOR_TESTS', '1')
    out = tmp_path / 'out'
    assert ex.main(['--segmentations', str(seg), '--out', str(out), '--workers', '1']) == 1
    assert sorted(p.name for p in (out / 'site' / 'data').iterdir()) == ['case_01.js', 'index.js']


def test_password_from_env_never_argv(monkeypatch):
    """The password comes from the environment; there is no command-line option for it."""
    monkeypatch.setenv('NAKO_VIEWER_PASSWORD', 'secret')
    assert ex.read_password() == 'secret'
    with pytest.raises(SystemExit):
        ex.parse_args(['--password', 'x'])


def test_weak_kdf_needs_the_test_flag(monkeypatch):
    """A count below ITERATIONS is refused without the test flag, accepted (with a warning) with it."""
    monkeypatch.delenv('NAKO_VIEWER_ALLOW_WEAK_KDF_FOR_TESTS', raising=False)
    monkeypatch.delenv('NAKO_VIEWER_ITERATIONS', raising=False)
    assert ex._iterations() == ex.ITERATIONS
    monkeypatch.setenv('NAKO_VIEWER_ITERATIONS', '1000')
    with pytest.raises(SystemExit):
        ex._iterations()
    monkeypatch.setenv('NAKO_VIEWER_ITERATIONS', 'lots')
    with pytest.raises(SystemExit):
        ex._iterations()
    monkeypatch.setenv('NAKO_VIEWER_ITERATIONS', '1000')
    monkeypatch.setenv('NAKO_VIEWER_ALLOW_WEAK_KDF_FOR_TESTS', '1')
    assert ex._iterations() == 1000
    monkeypatch.setenv('NAKO_VIEWER_ITERATIONS', str(2 * ex.ITERATIONS))
    monkeypatch.delenv('NAKO_VIEWER_ALLOW_WEAK_KDF_FOR_TESTS')
    assert ex._iterations() == 2 * ex.ITERATIONS  # stronger is always allowed


def test_main_refuses_weak_kdf_before_touching_out(tmp_path, monkeypatch):
    """Without the flag, a low count aborts before the output directory is wiped."""
    seg = _fake_segmentations(tmp_path, ('1',))
    out = tmp_path / 'out'
    keep = out / 'site' / 'data' / 'index.js'
    keep.parent.mkdir(parents=True)
    keep.write_text('earlier export')
    monkeypatch.setenv('NAKO_VIEWER_PASSWORD', 'pw')
    monkeypatch.setenv('NAKO_VIEWER_ITERATIONS', '1000')
    monkeypatch.delenv('NAKO_VIEWER_ALLOW_WEAK_KDF_FOR_TESTS', raising=False)
    with pytest.raises(SystemExit):
        ex.main(['--segmentations', str(seg), '--out', str(out), '--workers', '1'])
    assert keep.read_text() == 'earlier export'


def test_result_of_turns_pool_errors_into_failed_cases():
    """A future that raises (e.g. BrokenProcessPool) becomes a failed case instead of escaping."""
    future = concurrent.futures.Future()
    future.set_exception(concurrent.futures.process.BrokenProcessPool('worker died'))
    case, payload, error, _ = ex._result_of(future, '7')
    assert case == '7' and payload is None and 'BrokenProcessPool' in error
    ok = concurrent.futures.Future()
    ok.set_result(('8', {'case': '8'}, None, 1.0))
    assert ex._result_of(ok, '8') == ('8', {'case': '8'}, None, 1.0)


def _crashing_export_case(case_id, path, eval_path):
    """Stand-in worker: kills its process for case 2 (a real BrokenProcessPool), else a fake payload.

    Module level so the pool can pickle it; the forked worker sees the monkeypatched module.
    """
    if case_id == '2':
        os._exit(1)
    return case_id, _fake_payload(case_id), None, 0.0


def test_crashed_worker_still_writes_index(tmp_path, monkeypatch):
    """A worker crash fails its cases, the run continues, index.js is written and the exit code is 1."""
    seg = _fake_segmentations(tmp_path, ('1', '2', '3'))
    monkeypatch.setattr(ex, '_export_case', _crashing_export_case)
    monkeypatch.setenv('NAKO_VIEWER_PASSWORD', 'pw')
    monkeypatch.setenv('NAKO_VIEWER_ITERATIONS', '1000')
    monkeypatch.setenv('NAKO_VIEWER_ALLOW_WEAK_KDF_FOR_TESTS', '1')
    out = tmp_path / 'out'
    assert ex.main(['--segmentations', str(seg), '--out', str(out), '--workers', '2']) == 1
    data = out / 'site' / 'data'
    text = (data / 'index.js').read_text()
    meta = json.loads(text[len('window.NAKO_VIEWER.index('):-len(');\n')])
    cases = ex.read_index_js(text, derive_key('pw', base64.b64decode(meta['salt']), 1000))
    written = {c['case'] for c in cases}
    assert '2' not in written  # the crashed case; others may be lost with the broken pool
    assert {p.name for p in data.glob('case_*.js')} == {c['file'] + '.js' for c in cases}


def test_prepare_out_refuses_a_directory_inside_the_repository(tmp_path, monkeypatch):
    """``--out`` inside the repo is refused (``plain/`` is unencrypted and not git-ignored), untouched.

    Covers the repo root itself, a subdirectory, a relative path resolved from the repo, and a
    symlink outside the repo that points into it; a directory outside the repo is accepted. The
    repository is a stand-in under ``tmp_path`` (``ex.REPO`` patched), so a regression cannot write
    ``site/`` / ``plain/`` into the real checkout.
    """
    repo = tmp_path / 'repo'
    repo.mkdir()
    monkeypatch.setattr(ex, 'REPO', repo)
    inside = repo / 'nako_viewer_out_should_never_exist'
    link = tmp_path / 'link_into_repo'
    link.symlink_to(repo, target_is_directory=True)
    monkeypatch.chdir(repo)
    for out in (repo, inside, Path('nako_viewer_out_should_never_exist'), link / 'out'):
        with pytest.raises(SystemExit, match='inside the repository'):
            ex._prepare_out(out)
    assert sorted(p.name for p in repo.iterdir()) == []
    plain, data = ex._prepare_out(tmp_path / 'out')
    assert plain.is_dir() and data.is_dir()


def test_main_refuses_out_in_repo_before_asking_for_the_password(tmp_path, monkeypatch):
    """``main`` refuses ``--out`` inside the repo before reading the password or writing anything."""
    seg = _fake_segmentations(tmp_path, ('1',))
    monkeypatch.delenv('NAKO_VIEWER_PASSWORD', raising=False)
    monkeypatch.delenv('NAKO_VIEWER_ITERATIONS', raising=False)

    def no_prompt(*args, **kwargs):
        """Fail the test if the password is asked for."""
        raise AssertionError('password requested before --out was checked')

    monkeypatch.setattr(ex.getpass, 'getpass', no_prompt)
    repo = tmp_path / 'repo'
    repo.mkdir()
    monkeypatch.setattr(ex, 'REPO', repo)  # a stand-in, so a regression cannot write into the checkout
    out = repo / 'nako_viewer_out_should_never_exist'
    with pytest.raises(SystemExit, match='inside the repository'):
        ex.main(['--segmentations', str(seg), '--out', str(out), '--workers', '1'])
    assert sorted(p.name for p in repo.iterdir()) == []
