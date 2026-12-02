"""Headless-Chromium smoke test of the NaKo landmark viewer (``viewer/``).

A synthetic two-case encrypted site (:mod:`tests.viewer.build_synthetic_site`; no NaKo data, no
dependency on the export script) is opened both from ``file://`` and over ``http.server`` and
driven through: a wrong password, the right one, the case picker, every parameter toggle, the side
values in the parameter panel (including ``—`` for a failed side), and the guarantee that nothing is
written to ``localStorage``. Skips when Playwright or its cached Chromium is unavailable.

``test_viewer_smoke_real_export`` runs the same assertions on a two-case site written by the real
export (``scripts/export_nako_viewer.py``: the first NaKo sample case and a case with a failed
torsion side, found at test time by :func:`tests.nako_cases.failed_side_case`) and skips when the
NaKo sample data is absent.
"""
import contextlib
import functools
import http.server
import io
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

playwright_sync = pytest.importorskip('playwright.sync_api')

from tests.viewer.build_synthetic_site import build_payloads, write_site  # noqa: E402

PASSWORD = 'smoke'
PARAMS = ('CCD', 'torsion', 'AAV', 'CE', 'offset')
LAUNCH_ARGS = ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader']


@pytest.fixture(scope='module')
def site(tmp_path_factory):
    """Write the synthetic site once per module.

    :return: ``(index_html_path, payloads)``.
    """
    payloads = build_payloads()
    index = write_site(tmp_path_factory.mktemp('site') / 'site', PASSWORD, payloads=payloads)
    return index, payloads


@pytest.fixture(scope='module')
def browser():
    """Launch headless Chromium with software WebGL; skip if the cached browser is missing."""
    with playwright_sync.sync_playwright() as p:
        try:
            b = p.chromium.launch(args=LAUNCH_ARGS)
        except Exception as exc:  # missing/mismatched browser download
            pytest.skip(f'Playwright Chromium unavailable: {exc}')
        yield b
        b.close()


@contextlib.contextmanager
def _site_url(index, scheme):
    """Yield a site's ``index.html`` URL over ``file://`` or a temporary local ``http.server``.

    :param index: Path of the site's ``index.html``.
    :param scheme: ``'file'`` or ``'http'``.
    :return: A context manager yielding the URL string.
    """
    if scheme == 'file':
        yield index.as_uri()
        return
    handler = functools.partial(_QuietHandler, directory=str(index.parent))
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_address[1]}/index.html'
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture(params=['file', 'http'])
def url(request, site):
    """The synthetic site's ``index.html`` URL, once over ``file://`` and once over ``http.server``."""
    with _site_url(site[0], request.param) as u:
        yield u


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    """Static file handler that does not log every request to stderr."""

    def log_message(self, *args):  # noqa: D401 - silence
        """Suppress request logging."""


def _unlock(page, password):
    """Type a password into the unlock form and submit it."""
    page.fill('#password', password)
    page.click('#unlock-button')


def _fmt(v, signed=False):
    """Format a value as the panel must show it (one decimal), or the em dash for a failure.

    :param v: The value, or ``None`` for a failed side.
    :param signed: Prefix positive values with ``+`` (the panel shows torsion signed, like its label).
    :return: The expected panel text.
    """
    if v is None:
        return '—'
    return ('+' if signed and v > 0 else '') + f'{v:.1f}'


def test_viewer_smoke(browser, url, site):
    """Drive the viewer end to end and assert the smoke-test contract of the plan's Task 7."""
    _drive(browser, url, site[1])


def _drive(browser, url, payloads):
    """Drive the viewer at ``url`` through the smoke-test contract for the given payloads.

    Every side whose value is ``None`` (a failed measurement) must show ``—`` in its parameter row.

    :param browser: A Playwright browser.
    :param url: The site's ``index.html`` URL.
    :param payloads: The site's payloads, in case-file order (``case_01`` first).
    """
    page = browser.new_page(viewport={'width': 1280, 'height': 800})
    errors, warnings = [], []
    page.on('console', lambda m: errors.append(m.text) if m.type == 'error' else
            (warnings.append(m.text) if m.type == 'warning' else None))
    page.on('pageerror', lambda e: errors.append(str(e)))
    page.goto(url)

    # Wrong password: says so, and the form stays usable.
    _unlock(page, 'not-the-password')
    page.wait_for_selector('#password-error:has-text("Wrong password")')
    assert page.is_enabled('#password') and page.is_enabled('#unlock-button')

    # Right password: the viewer appears and the first case renders.
    _unlock(page, PASSWORD)
    page.wait_for_selector('#app:not([hidden])')
    page.wait_for_function("document.getElementById('view').dataset.loadedCase === 'case_01'")
    assert page.locator('#case-select option').count() == 2

    for n, payload in enumerate(payloads, start=1):
        if n > 1:
            page.click('#next-case')
            page.wait_for_function(f"document.getElementById('view').dataset.loadedCase === 'case_{n:02d}'")
        panel = page.inner_text('#parameters')
        for name in PARAMS:
            for side in ('patient_right', 'patient_left'):
                expected = _fmt(payload['parameters'][name][side]['value'], signed=name == 'torsion')
                assert expected in panel, (name, side, panel)
            page.check(f'#param-{name}')
            page.wait_for_timeout(50)
        for name in PARAMS:
            if any(payload['parameters'][name][s]['value'] is None for s in ('patient_right', 'patient_left')):
                row = page.inner_text(f'#param-row-{name}')
                assert '—' in row, row
        for name in PARAMS:
            page.uncheck(f'#param-{name}')

    png = page.locator('#view canvas').first.screenshot()
    from PIL import Image
    pixels = np.asarray(Image.open(io.BytesIO(png)).convert('RGB'), dtype=float)
    assert pixels.std() > 0

    assert page.evaluate('localStorage.length') == 0
    assert errors == []
    # The viewer warns when it skips a malformed overlay; neither the synthetic payloads (including
    # case 2's real-shaped failed sides without other_head_center) nor real exports may trigger any.
    assert warnings == []
    page.close()


@pytest.fixture(scope='module')
def real_site(tmp_path_factory):
    """Write a two-case site with the real export (first NaKo sample case + a failed-side case), or skip.

    The export runs as a subprocess, as a user runs it: password from ``NAKO_VIEWER_PASSWORD`` and a
    small PBKDF2 count from ``NAKO_VIEWER_ITERATIONS`` (plus the weak-KDF test flag) so the browser unlocks quickly.

    :return: ``(index_html_path, payloads)``; the payloads are read from the export's ``plain/``.
    """
    from tests import data_paths, nako_cases
    repo = Path(__file__).resolve().parents[2]
    seg = data_paths.NAKO_SAMPLE_DIR
    first = nako_cases.first_case(seg)
    found = nako_cases.failed_side_case(seg, Path('/home/simon/Data/NaKo_sample/tables/eval.xlsx'))
    if first is None or found is None:
        pytest.skip(f'NaKo sample data (incl. a case with a failed torsion side) not found in {seg}')
    failed_case, failed_side = found
    if failed_case == first:
        pytest.skip('the first NaKo sample case is the failed-side case; need two distinct cases')
    out = tmp_path_factory.mktemp('real') / 'export'
    env = dict(os.environ, NAKO_VIEWER_PASSWORD=PASSWORD, NAKO_VIEWER_ITERATIONS='1000',
               NAKO_VIEWER_ALLOW_WEAK_KDF_FOR_TESTS='1')
    result = subprocess.run([sys.executable, str(repo / 'scripts' / 'export_nako_viewer.py'), '--segmentations',
                             str(seg), '--out', str(out), '--cases', first, failed_case, '--workers', '2'],
                            env=env, capture_output=True, text=True, timeout=900)
    assert result.returncode == 0, result.stdout + result.stderr
    payloads = [json.loads(p.read_text()) for p in sorted((out / 'plain').glob('case_*.json'))]
    assert len(payloads) == 2
    assert any(p['parameters']['torsion'][failed_side]['value'] is None for p in payloads)
    return out / 'site' / 'index.html', payloads


@pytest.mark.needs_nako
@pytest.mark.parametrize('scheme', ['file', 'http'])
def test_viewer_smoke_real_export(browser, real_site, scheme):
    """The smoke-test contract on a site written by the real export, over ``file://`` and http."""
    index, payloads = real_site
    with _site_url(index, scheme) as u:
        _drive(browser, u, payloads)
