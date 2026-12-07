"""Build a small synthetic, encrypted NaKo-viewer site for the viewer's smoke test and screenshots.

It uses no NaKo data and does not depend on ``scripts/export_nako_viewer.py``. Two cases are
generated from a hand-built phantom hip label map (femur=1, cartilage=2, acetabulum=3) in an LPI
voxel grid (affine ``diag(-1, -1, -1)``, so index x runs toward the patient's left). Meshes come
from the real export helpers (:func:`label_mesh`, :func:`encode_mesh`) and the data files are
encrypted with the real export crypto, in exactly the site format of the plan's Task 5:

- ``data/case_NN.js``: ``window.NAKO_VIEWER.register("case_NN", "<blob aad 'case_NN'>");``
- ``data/index.js``: ``window.NAKO_VIEWER.index({...})`` with ``check`` (AAD ``check``, plaintext
  :data:`CHECK_PLAINTEXT`) and ``cases`` (AAD ``index``).

Case 2 has a failed patient-left side for torsion, AAV and CE (``value: null`` plus ``error``, no
``points``), uses the ``x_axis`` torsion reference, and its surviving torsion and AAV sides carry no
``other_head_center`` (the real export cannot supply it when the other side failed).

The landmark positions and values are plausible stand-ins computed from the phantom with simple
physical formulas; they are not produced by the morphometry library.

Usage: ``python tests/viewer/build_synthetic_site.py OUT_DIR [--password PW]``
"""
import argparse
import base64
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.viewer_export.crypto import CHECK_PLAINTEXT, derive_key, encrypt  # noqa: E402
from scripts.viewer_export.mesh import encode_mesh, label_mesh  # noqa: E402

#: Synthetic case ids (deliberately not NaKo-shaped).
CASE_IDS = ('900001', '900002')
#: Small PBKDF2 count so the smoke test stays fast; the viewer reads it from index.js.
ITERATIONS = 1000
SHAPE = (128, 96, 140)
#: LPI voxel grid in RAS world: index x → patient left, y → posterior, z → inferior.
AFFINE = np.array([[-1.0, 0, 0, 64.0], [0, -1.0, 0, 48.0], [0, 0, -1.0, 40.0], [0, 0, 0, 1.0]])
HEAD_RADIUS = 11.0


def to_physical(index_point) -> list:
    """Map a (continuous) index point to RAS millimetres through :data:`AFFINE`.

    :param index_point: ``(i, j, k)`` index coordinates.
    :return: ``[x, y, z]`` in mm as plain floats.
    """
    p = AFFINE[:3, :3] @ np.asarray(index_point, float) + AFFINE[:3, 3]
    return [float(v) for v in p]


def _grid():
    """Return the index-coordinate grids ``(I, J, K)`` of :data:`SHAPE` (float32)."""
    return np.meshgrid(*[np.arange(n, dtype=np.float32) for n in SHAPE], indexing='ij')


def _segment(grid, a, b, radius):
    """Boolean mask of a capsule (cylinder with round ends) from index point ``a`` to ``b``.

    :param grid: ``(I, J, K)`` index grids.
    :param a: Start point (index).
    :param b: End point (index).
    :param radius: Capsule radius in voxels.
    :return: Boolean array of :data:`SHAPE`.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    rel = [g - a[n] for n, g in enumerate(grid)]
    t = np.clip(sum(r * d[n] for n, r in enumerate(rel)) / d.dot(d), 0, 1)
    dist2 = sum((r - t * d[n]) ** 2 for n, r in enumerate(rel))
    return dist2 <= radius ** 2


def _hip_side(grid, mirror: bool, neck_shift: float):
    """Draw one phantom hip side (patient right, or mirrored to patient left) and its landmarks.

    :param grid: ``(I, J, K)`` index grids.
    :param mirror: ``False`` for patient right (image-left, low index x); ``True`` mirrors to the
        patient-left side.
    :param neck_shift: Anterior shift (voxels) of the neck end, to vary the cases.
    :return: ``(femur, cartilage, acetabulum, landmarks)``: three boolean masks and a dict of index
        landmarks (``head_center``, ``neck_center``, ``neck_base``, ``shaft_low``, ``shaft_high``).
    """
    w = SHAPE[0] - 1
    fx = (lambda i: w - i) if mirror else (lambda i: i)
    lat = 1.0 if mirror else -1.0  # index-x direction of "lateral" for this side
    H = np.array([fx(44), 44, 30.0])
    neck_end = np.array([fx(26), 40 - neck_shift, 44])
    gt = np.array([fx(19), 46, 33.0])
    shaft_top, shaft_bot = np.array([fx(22), 46, 40.0]), np.array([fx(22), 46, 132.0])
    I, J, K = grid
    r2 = (I - H[0]) ** 2 + (J - H[1]) ** 2 + (K - H[2]) ** 2
    femur = (r2 <= HEAD_RADIUS ** 2) | _segment(grid, H, neck_end, 7) | _segment(grid, gt + [0, 0, 4], shaft_top, 6.5) \
        | _segment(grid, shaft_top, shaft_bot, 8) | _segment(grid, shaft_top + [-lat * 3, 0, 18], shaft_top + [-lat * 7, 2, 20], 4)
    # The acetabular cup opens laterally, anteriorly and inferiorly; keep the half-shell behind that.
    n_open = np.array([lat, -0.35, 0.6])
    n_open /= np.linalg.norm(n_open)
    behind = (I - H[0]) * n_open[0] + (J - H[1]) * n_open[1] + (K - H[2]) * n_open[2] < 0
    acetabulum = (r2 >= 13 ** 2) & (r2 <= 17 ** 2) & behind
    cartilage = (r2 > HEAD_RADIUS ** 2) & (r2 <= 12.5 ** 2) & (K < H[2] + 3) & ~femur
    nd = (neck_end - H) / np.linalg.norm(neck_end - H)
    landmarks = {
        'head_center': H, 'neck_center': H + 12.5 * nd, 'neck_base': np.array([fx(23), 44 - 0.8 * neck_shift, 52.0]),
        'shaft_low': np.array([fx(22), 46, 127.0]), 'shaft_high': gt,
    }
    return femur, cartilage, acetabulum, landmarks


def _acetabular_points(acetabulum, H, mirror: bool):
    """Locate CE and AAV acetabulum landmarks on the phantom, mimicking the model's rules.

    :param acetabulum: Boolean acetabulum mask of this side only.
    :param H: Head centre (index).
    :param mirror: ``True`` for the patient-left side (lateral = increasing index x).
    :return: dict of index points ``lateral_edge``, ``band_top``, ``reference_tip``,
        ``rim_anterior``, ``rim_posterior``.
    """
    idx = np.argwhere(acetabulum).astype(float)
    lateral = (lambda a: a.max()) if mirror else (lambda a: a.min())
    band_top = H[2] - 1.1 * HEAD_RADIUS
    band = idx[idx[:, 2] >= band_top]
    col = lateral(band[:, 0])
    in_col = band[band[:, 0] == col]
    k_edge = in_col[:, 2].max()
    # Like the real export: the edge is found in the coronal projection, so it has no AP position
    # of its own and is placed in the coronal plane through the head centre.
    edge = np.array([col, H[1], k_edge])
    sl = idx[idx[:, 2] == round(H[2])]
    ant, post = sl[sl[:, 1] < H[1]], sl[sl[:, 1] > H[1]]
    rim_a = ant[ant[:, 0] == lateral(ant[:, 0])][0]
    rim_p = post[post[:, 0] == lateral(post[:, 0])][0]
    return {'lateral_edge': edge, 'band_top': np.array([H[0], H[1], band_top]),
            'reference_tip': H - np.array([0, 0, 20.0]), 'rim_anterior': rim_a, 'rim_posterior': rim_p}


def _angle(u, v) -> float:
    """Unsigned angle between two vectors in degrees."""
    c = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def _values(lm: dict, other_head) -> dict:
    """Plausible stand-in values from physical landmarks (simple formulas, not the library's).

    :param lm: Physical landmarks of one side (lists of 3 floats).
    :param other_head: Physical head centre of the other side.
    :return: dict ``{'CCD', 'torsion', 'AAV', 'CE', 'offset'}`` of floats.
    """
    p = {k: np.asarray(v) for k, v in lm.items()}
    oh = np.asarray(other_head)
    ccd = _angle(p['neck_center'] - p['head_center'], p['shaft_high'] - p['shaft_low'])
    head_line = p['head_center'] - oh
    tors = _angle(head_line[:2], (p['neck_base'] - p['head_center'])[:2])
    perp = np.array([-head_line[1], head_line[0]])
    rim = (p['rim_anterior'] - p['rim_posterior'])[:2]
    aav = _angle(perp, rim)
    aav = min(aav, 180 - aav)
    ce = _angle(np.array([0, 1.0]), (p['lateral_edge'] - p['head_center'])[[0, 2]])
    a, b, h = p['shaft_low'][[0, 2]], p['shaft_high'][[0, 2]], p['head_center'][[0, 2]]
    d = (b - a) / np.linalg.norm(b - a)
    rel = h - a
    offset = float(abs(rel[0] * d[1] - rel[1] * d[0]))
    return {'CCD': max(ccd, 180 - ccd), 'torsion': tors, 'AAV': aav, 'CE': ce, 'offset': offset}


def build_payloads(target_faces: int = 4000) -> list:
    """Build both synthetic case payloads in the export's schema.

    :param target_faces: Face budget of the femur mesh (the others get half).
    :return: list of two payload dicts, in :data:`CASE_IDS` order.
    """
    grid = _grid()
    payloads = []
    for n, case in enumerate(CASE_IDS):
        mask = np.zeros(SHAPE, np.uint8)
        sides = {}
        for side, mirror in (('patient_right', False), ('patient_left', True)):
            femur, cart, acet, lm = _hip_side(grid, mirror, neck_shift=6.0 + 3 * n + (2 if mirror else 0))
            mask[acet] = 3
            mask[cart] = 2
            mask[femur] = 1
            lm.update(_acetabular_points(acet, lm['head_center'], mirror))
            sides[side] = {k: to_physical(v) for k, v in lm.items()}
        meshes = {name: encode_mesh(*label_mesh(mask, lab, AFFINE, target_faces if lab == 1 else target_faces // 2))
                  for name, lab in (('femur', 1), ('acetabulum', 3), ('cartilage', 2))}
        keys = {'CCD': ('head_center', 'neck_center', 'shaft_low', 'shaft_high'),
                'torsion': ('head_center', 'neck_base', 'other_head_center'),
                'AAV': ('head_center', 'rim_posterior', 'rim_anterior', 'other_head_center'),
                'CE': ('head_center', 'lateral_edge', 'reference_tip', 'band_top', 'other_head_center'),
                'offset': ('head_center', 'shaft_low', 'shaft_high')}
        params = {name: {} for name in keys}
        for side, other in (('patient_right', 'patient_left'), ('patient_left', 'patient_right')):
            lm = dict(sides[side], other_head_center=sides[other]['head_center'])
            vals = _values(lm, sides[other]['head_center'])
            for name, pts in keys.items():
                params[name][side] = {'value': round(vals[name], 4), 'points': {k: lm[k] for k in pts}}
        params['torsion']['reference'] = 'head_line'
        if n == 1:  # the case with a failed side and the x-axis torsion fallback
            params['torsion']['reference'] = 'x_axis'
            params['torsion']['patient_left'] = {'value': None, 'error': 'synthetic failure: no lesser trochanter'}
            params['CE']['patient_left'] = {'value': None, 'error': 'synthetic failure: edge not above head'}
            params['AAV']['patient_left'] = {'value': None, 'error': 'synthetic failure: no rim on the slice'}
            # As in real exports: when one side's torsion landmarks fail, the surviving side cannot
            # carry the other head centre, and neither can AAV's surviving side.
            del params['torsion']['patient_right']['points']['other_head_center']
            del params['AAV']['patient_right']['points']['other_head_center']
        axes = AFFINE[:3, :3] / np.linalg.norm(AFFINE[:3, :3], axis=0)
        frame = {'index_axes': {a: [float(v) for v in axes[:, i]] for i, a in enumerate('xyz')},
                 'patient': {'R': [1.0, 0.0, 0.0], 'A': [0.0, 1.0, 0.0], 'S': [0.0, 0.0, 1.0]}}
        payloads.append({'case': case, 'frame': frame, 'meshes': meshes, 'parameters': params})
    return payloads


def write_site(out_dir, password: str = 'smoke', iterations: int = ITERATIONS, payloads=None) -> Path:
    """Write the encrypted two-case site: ``viewer/`` (minus ``tests/``) plus ``data/``.

    :param out_dir: Target directory (created; an existing one is replaced).
    :param password: Site password.
    :param iterations: PBKDF2 iteration count written into ``index.js``.
    :param payloads: Payloads to encrypt; defaults to :func:`build_payloads`.
    :return: Path of the site's ``index.html``.
    """
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(REPO / 'viewer', out, ignore=shutil.ignore_patterns('tests'))
    data = out / 'data'
    data.mkdir()
    payloads = payloads if payloads is not None else build_payloads()
    salt = os.urandom(16)
    key = derive_key(password, salt, iterations)
    cases = []
    for n, p in enumerate(payloads, start=1):
        name = f'case_{n:02d}'
        blob = encrypt(key, json.dumps(p).encode('utf-8'), name)
        (data / f'{name}.js').write_text(f'window.NAKO_VIEWER.register("{name}", "{blob}");\n')
        cases.append({'file': name, 'case': p['case'],
                      'values': {k: {s: v[s]['value'] for s in ('patient_right', 'patient_left')}
                                 for k, v in p['parameters'].items()}})
    index = {'version': 1, 'kdf': 'PBKDF2-SHA256', 'iterations': iterations,
             'salt': base64.b64encode(salt).decode('ascii'), 'check': encrypt(key, CHECK_PLAINTEXT, 'check'),
             'cases': encrypt(key, json.dumps(cases).encode('utf-8'), 'index')}
    (data / 'index.js').write_text(f'window.NAKO_VIEWER.index({json.dumps(index)});\n')
    return out / 'index.html'


def main() -> None:
    """CLI: write the synthetic site to the given directory."""
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('out')
    ap.add_argument('--password', default='smoke')
    args = ap.parse_args()
    print(write_site(args.out, args.password))


if __name__ == '__main__':
    main()
