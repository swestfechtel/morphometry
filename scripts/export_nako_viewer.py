"""Export the NaKo sample hips as an encrypted, static landmark-viewer site.

For every NaKo sample segmentation this script measures the five hip parameters the NaKo pipeline
reports (CCD, head-line femoral antetorsion, acetabular anteversion, projected center-edge angle,
projected femoral offset) through the landmark getters of ``morphometry.measurements.hip``, so the
landmarks and the values come from one computation, and writes a payload of bone meshes, landmarks
(RAS millimetres) and values per case. The payloads are encrypted with a password (PBKDF2 + AES-GCM,
decryptable in the browser by WebCrypto) and written next to a copy of the viewer (``viewer/``).

Every payload is cross-checked before it is written; a failed check aborts that case, which is
printed and skipped, and makes the exit code non-zero:

(a) every value equals a fresh ``calculate_*`` call made exactly as ``scripts/process_nako.py``
    makes it (1e-6; NaN equals NaN; a call that raises counts as NaN). Since every ``calculate_*``
    now reads its value from the same landmark getter, this is a determinism / consistency check
    (same call, same answer; the export did not mis-wire a side or a parameter), not independent
    evidence; the independent evidence is (b) and (c);
(b) every value matches the published ``eval.xlsx`` (rounded to 0.1, so within 0.05);
(c) the value recomputed from the exported *physical* points (:func:`physical_value`) matches
    (1e-3), so the points shown are the points measured;
(d) every point of a side maps back (inverse affine of the whole hip) into that side's image half.
    Additionally, a femur landmark outside the femur label is logged as a WARNING only (the Murphy
    neck base, for example, may legitimately lie outside the bone).

Output (``--out``)::

    plain/case_NN.json   unencrypted payloads, for inspection only -- never publish this directory
    site/                index.html, viewer.js, core.js, style.css, vendor/ (copied from viewer/,
                         without viewer/tests/) and data/ (case_NN.js, index.js)

``site/`` (and ``plain/``) are deleted and rewritten on every run, so no file encrypted under an
earlier salt survives. ``case_NN`` numbers the requested case ids in sorted order; a failed case
leaves its number unused. A worker that crashes (e.g. a ``BrokenProcessPool``) fails only the
cases it takes down; ``index.js`` is still written for every case that succeeded.

**The run's stdout/stderr print the ``case_NN`` <-> case-id mapping** (``wrote case_01 (case
<id>, ...)``), which the encrypted site deliberately hides. Never publish the run log with
``site/``.

The password is prompted for twice with ``getpass`` (the recipe to use: nothing reaches the shell
history). For tests and CI it is read from the environment variable ``NAKO_VIEWER_PASSWORD`` instead,
which should be set without typing the password into a command line (``read -s
NAKO_VIEWER_PASSWORD && export NAKO_VIEWER_PASSWORD``), never as ``NAKO_VIEWER_PASSWORD=... python``.
It is never accepted on the command line and never logged. The PBKDF2
iteration count is :data:`scripts.viewer_export.crypto.ITERATIONS` (600 000) unless
``NAKO_VIEWER_ITERATIONS`` is set (meant for tests only; the viewer reads the count from
``index.js``). A count below :data:`ITERATIONS` is refused unless
``NAKO_VIEWER_ALLOW_WEAK_KDF_FOR_TESTS=1`` is also set, so a variable left over in a test shell
cannot silently weaken a published site; any count other than :data:`ITERATIONS` is logged as a
WARNING.

Sides: the library measures **image** halves (``'left'`` / ``'right'``); in the LPI orientation the
image-left half is the patient's right. The payload is keyed by patient side.

Usage::

    python scripts/export_nako_viewer.py [--segmentations DIR] [--eval XLSX] [--out DIR]
        [--cases ID ...] [--workers N]          # prompts for the password

``--out`` must lie outside the repository (``plain/`` is unencrypted, names the case ids, and is not
git-ignored); :func:`_prepare_out` refuses it otherwise.
"""
import argparse
import base64
import concurrent.futures
import functools
import getpass
import json
import logging
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from morphometry.image_io import Segmentation, split_image_left_right  # noqa: E402
from morphometry.measurements.hip import (  # noqa: E402
    calculate_acetabular_anteversion, calculate_anteversion_head_line, calculate_ccd,
    calculate_center_edge_angle, calculate_femoral_offset_projected,
    get_acetabular_anteversion_landmarks, get_anteversion_head_line_landmarks, get_ccd_landmarks,
    get_center_edge_landmarks, get_femoral_offset_projected_landmarks)
from scripts.viewer_export.crypto import CHECK_PLAINTEXT, ITERATIONS, decrypt, derive_key, encrypt  # noqa: E402
from scripts.viewer_export.mesh import encode_mesh, label_mesh  # noqa: E402

logger = logging.getLogger('export_nako_viewer')

DEFAULT_SEGMENTATIONS = Path('/home/simon/Data/NaKo_sample/segmentations')
DEFAULT_EVAL = Path('/home/simon/Data/NaKo_sample/tables/eval.xlsx')
DEFAULT_OUT = Path('/home/simon/Data/NaKo_sample/viewer')
VIEWER_DIR = REPO / 'viewer'

#: File-name suffix of a NaKo sample segmentation; the case id is the part before it.
FILE_SUFFIX = '_30_PD_FS_SPC_COR.nii.gz'
#: Row-name suffix of a case in ``eval.xlsx`` (the segmentation file's ``.nii.gz`` stem).
EVAL_ROW_SUFFIX = '_30_PD_FS_SPC_COR'

#: Parameter keys of the payload, in display order.
PARAMETERS = ('CCD', 'torsion', 'AAV', 'CE', 'offset')
#: Payload parameter -> ``eval.xlsx`` column.
EVAL_COLUMNS = {'CCD': 'CCD', 'torsion': 'AT_murphy_headline', 'AAV': 'AAV', 'CE': 'CE', 'offset': 'Offset'}
#: Points of each parameter, per side, as they appear in the payload (``other_head_center`` is added
#: to torsion, AAV and CE when the other image side's head centre exists).
POINT_NAMES = {
    'CCD': ('head_center', 'neck_center', 'shaft_low', 'shaft_high'),
    'torsion': ('head_center', 'neck_base'),
    'AAV': ('head_center', 'rim_posterior', 'rim_anterior'),
    'CE': ('head_center', 'lateral_edge', 'reference_tip', 'band_top'),
    'offset': ('head_center', 'shaft_low', 'shaft_high'),
}
#: Points that are femur landmarks (checked against the femur label, WARNING only).
FEMUR_POINTS = {
    'CCD': ('head_center', 'neck_center', 'shaft_low', 'shaft_high'),
    'torsion': ('head_center', 'neck_base'),
    'AAV': ('head_center',),
    'CE': ('head_center',),
    'offset': ('head_center', 'shaft_low', 'shaft_high'),
}
#: Bone meshes: payload key -> (label, face budget). The plan's 40 000 / 20 000 / 20 000 gave
#: ~2.1 MB encrypted per case (over the 1.5 MB budget); these give ~1.4 MB. The femur label holds
#: both femurs, so each gets ~14 000 faces.
MESHES = {'femur': (1, 28_000), 'cartilage': (2, 12_000), 'acetabulum': (3, 12_000)}
FEMUR_LABEL, ACETABULUM_LABEL = 1, 3

#: Check (a): getter value vs a fresh ``calculate_*`` call.
CALCULATE_TOLERANCE = 1e-6
#: Check (b): ``eval.xlsx`` holds values rounded to 0.1, so they agree to 0.05. The 1e-9 only absorbs
#: binary floating-point representation of a value that sits exactly half-way (e.g. 13.15 -> 13.1).
EVAL_TOLERANCE = 0.05 + 1e-9
#: Check (c): the value recomputed from the physical points (the library composes in index space,
#: the CCD in float32).
PHYSICAL_TOLERANCE = 1e-3

#: The patient's RAS directions in nibabel's RAS world (constant).
PATIENT_DIRECTIONS = {'R': [1.0, 0.0, 0.0], 'A': [0.0, 1.0, 0.0], 'S': [0.0, 0.0, 1.0]}


class ExportCheckError(RuntimeError):
    """A payload failed one of the export's cross-checks; the message names the case and every failure."""


# --------------------------------------------------------------------------------------------------
# small pure helpers


def case_id_of(path: Path) -> str:
    """The case id of a NaKo sample segmentation file.

    :param path: A file named ``<id>_30_PD_FS_SPC_COR.nii.gz``.
    :return: ``<id>``.
    :raises ValueError: If the name does not end with :data:`FILE_SUFFIX`.
    """
    name = Path(path).name
    if not name.endswith(FILE_SUFFIX):
        raise ValueError(f'not a NaKo sample segmentation file name: {name}')
    return name[:-len(FILE_SUFFIX)]


def case_file_names(case_ids) -> list:
    """Number case ids into viewer data-file names, in sorted order.

    :param case_ids: Iterable of case id strings.
    :return: ``[(file_name, case_id), ...]`` with ``file_name`` = ``case_01``, ``case_02``, ...
        assigned over ``sorted(case_ids)``.
    """
    return [(f'case_{n:02d}', case) for n, case in enumerate(sorted(case_ids), start=1)]


def image_side_to_patient_side(side: str) -> str:
    """Map an image side to the payload's patient-side key (LPI: image left = patient right).

    :param side: ``'left'`` or ``'right'`` (image side, as the library uses it).
    :return: ``'patient_right'`` for ``'left'``, ``'patient_left'`` for ``'right'``.
    :raises ValueError: For any other string.
    """
    mapping = {'left': 'patient_right', 'right': 'patient_left'}
    if side not in mapping:
        raise ValueError(f'image side must be "left" or "right", got {side!r}')
    return mapping[side]


def _finite(value) -> bool:
    """Whether ``value`` is a real, finite number (``None`` and NaN are not).

    :param value: Anything.
    :return: ``True`` for a finite int/float.
    """
    try:
        return value is not None and bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def values_agree(a, b, tol: float) -> bool:
    """Compare two values for the cross-checks: NaN (or ``None``) equals NaN, else ``|a - b| <= tol``.

    :param a: First value (number, NaN or ``None``).
    :param b: Second value (number, NaN or ``None``).
    :param tol: Absolute tolerance.
    :return: ``True`` if both are missing, or both are finite and within ``tol``.
    """
    fa, fb = _finite(a), _finite(b)
    if not fa and not fb:
        return True
    if fa != fb:
        return False
    return abs(float(a) - float(b)) <= tol


def _unit(v) -> np.ndarray:
    """Normalise a vector.

    :param v: A non-zero vector.
    :return: ``v / |v|`` as a float array.
    """
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def _angle_deg(u, v) -> float:
    """Unsigned angle between two vectors in degrees.

    :param u: First vector.
    :param v: Second vector.
    :return: The angle in [0, 180].
    """
    u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
    cos = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def _without(direction):
    """A projection removing from a vector its component along ``direction``.

    :param direction: The direction to remove (need not be unit length).
    :return: ``v -> v - (v . d) d`` with ``d`` the unit ``direction``.
    """
    d = _unit(direction)
    return lambda v: np.asarray(v, dtype=float) - np.dot(v, d) * d


def physical_value(param: str, side_points: dict, frame: dict, reference: str = 'head_line') -> float:
    """Recompute a parameter from one side's exported physical (RAS mm) points.

    These are the formulas the landmark-getter tests use to show that the physical points reproduce
    the value (``tests/characterization/test_hip_landmarks.py``); the export applies them to every
    payload as check (c). NaKo voxels are isotropic, so the index-space angle the library computes
    equals the physical one up to float error.

    - ``CCD``: the angle between ``neck_center - head_center`` and ``shaft_high - shaft_low``, folded
      to the obtuse angle.
    - ``torsion``: in the axial plane (component along index z removed), the acute angle between the
      reference line and the neck axis ``head_center - neck_base``. The reference is
      ``head_center - other_head_center`` (``'head_line'``) or the physical index-x direction
      (``'x_axis'``). It equals ``abs`` of the signed value.
    - ``AAV``: in the axial plane, the acute angle between the rim line ``rim_posterior -
      rim_anterior`` and the axial normal of the head line (``index_z x (head_center -
      other_head_center)``).
    - ``CE``: the angle between ``reference_tip - head_center`` and ``lateral_edge - head_center``
      with their components along index y removed (the projected CE is measured in the coronal
      plane; ``head_center`` is unprojected and the other two are placed on its coronal plane).
    - ``offset``: in the coronal plane (index y removed), the distance from ``head_center`` to the
      line through ``shaft_low`` and ``shaft_high``.

    :param param: One of :data:`PARAMETERS`.
    :param side_points: Point name -> ``[x, y, z]`` RAS mm, as in a payload side's ``points``.
    :param frame: The payload ``frame`` (``index_axes`` are the unit physical directions of the index
        axes).
    :param reference: Torsion only: ``'head_line'`` or ``'x_axis'``.
    :return: The recomputed value (degrees, or mm for the offset).
    :raises ValueError: For an unknown parameter or torsion reference.
    """
    p = {k: np.asarray(v, dtype=float) for k, v in side_points.items()}
    axes = {k: np.asarray(v, dtype=float) for k, v in frame['index_axes'].items()}
    if param == 'CCD':
        a = _angle_deg(p['neck_center'] - p['head_center'], p['shaft_high'] - p['shaft_low'])
        return max(a, 180.0 - a)
    if param == 'torsion':
        axial = _without(axes['z'])
        if reference == 'head_line':
            ref = axial(p['head_center'] - p['other_head_center'])
        elif reference == 'x_axis':
            ref = axial(axes['x'])
        else:
            raise ValueError(f'unknown torsion reference {reference!r}')
        a = _angle_deg(ref, axial(p['head_center'] - p['neck_base']))
        return min(a, 180.0 - a)
    if param == 'AAV':
        axial = _without(axes['z'])
        normal = np.cross(axes['z'], axial(p['head_center'] - p['other_head_center']))
        a = _angle_deg(axial(p['rim_posterior'] - p['rim_anterior']), normal)
        return min(a, 180.0 - a)
    if param == 'CE':
        coronal = _without(axes['y'])
        head = p['head_center']
        return _angle_deg(coronal(p['reference_tip'] - head), coronal(p['lateral_edge'] - head))
    if param == 'offset':
        coronal = _without(axes['y'])
        shaft = coronal(p['shaft_high'] - p['shaft_low'])
        to_head = coronal(p['head_center'] - p['shaft_low'])
        return float(np.linalg.norm(to_head - np.dot(to_head, shaft) / np.dot(shaft, shaft) * shaft))
    raise ValueError(f'unknown parameter {param!r}')


# --------------------------------------------------------------------------------------------------
# site file formats


def case_js_text(key: bytes, file_name: str, payload: dict) -> str:
    """The text of ``data/<file_name>.js``: one ``register`` call with the encrypted payload.

    :param key: AES key from :func:`derive_key`.
    :param file_name: ``case_NN``; also the blob's AAD, so blobs cannot be swapped between files.
    :param payload: The payload dict (JSON-serialisable).
    :return: ``window.NAKO_VIEWER.register("case_NN", "<blob>");`` plus a newline.
    """
    blob = encrypt(key, json.dumps(payload, separators=(',', ':')).encode('utf-8'), file_name)
    return f'window.NAKO_VIEWER.register("{file_name}", "{blob}");\n'


def index_js_text(key: bytes, salt: bytes, iterations: int, cases: list) -> str:
    """The text of ``data/index.js``: KDF parameters, a password check and the encrypted case list.

    :param key: AES key from :func:`derive_key` (derived from ``salt`` and ``iterations``).
    :param salt: The PBKDF2 salt (stored in the clear, base64).
    :param iterations: The PBKDF2 iteration count the viewer must use.
    :param cases: The case list ``[{"file", "case", "values"}, ...]``, encrypted with AAD ``index``.
    :return: ``window.NAKO_VIEWER.index({...});`` plus a newline; ``check`` decrypts (AAD ``check``)
        to the raw bytes :data:`CHECK_PLAINTEXT`.
    """
    meta = {'version': 1, 'kdf': 'PBKDF2-SHA256', 'iterations': int(iterations),
            'salt': base64.b64encode(salt).decode('ascii'),
            'check': encrypt(key, CHECK_PLAINTEXT, 'check'),
            'cases': encrypt(key, json.dumps(cases, separators=(',', ':')).encode('utf-8'), 'index')}
    return f'window.NAKO_VIEWER.index({json.dumps(meta)});\n'


def read_index_js(text: str, key: bytes) -> list:
    """Decrypt an ``index.js`` text (the export's self-check, and tests).

    :param text: The file's text, as written by :func:`index_js_text`.
    :param key: The AES key.
    :return: The decrypted case list.
    :raises ValueError: If the text is not in the expected format or the check token is wrong.
    :raises cryptography.exceptions.InvalidTag: On a wrong key or a tampered blob.
    """
    prefix, suffix = 'window.NAKO_VIEWER.index(', ');\n'
    if not (text.startswith(prefix) and text.endswith(suffix)):
        raise ValueError('index.js is not a single window.NAKO_VIEWER.index(...) call')
    meta = json.loads(text[len(prefix):-len(suffix)])
    if decrypt(key, meta['check'], 'check') != CHECK_PLAINTEXT:
        raise ValueError('index.js check token does not decrypt to the check plaintext')
    return json.loads(decrypt(key, meta['cases'], 'index'))


# --------------------------------------------------------------------------------------------------
# measurement and payload


def load_mask(path) -> Segmentation:
    """Load a NaKo segmentation exactly as ``scripts/process_nako.py`` does (LPI, outliers removed).

    :param path: The segmentation file.
    :return: The ``Segmentation`` (nibabel backend).
    """
    mask = Segmentation('nibabel')
    mask.read_image(str(path))
    mask.transform_coordinate_system()
    mask.remove_outliers()
    return mask


@functools.lru_cache(maxsize=4)
def read_eval(path: str):
    """Read ``eval.xlsx`` (cached per process).

    :param path: The file path (a string, so it can be a cache key).
    :return: The table, indexed by ``(<case>_30_PD_FS_SPC_COR, patient side 'right'/'left')``.
    """
    import pandas as pd  # only the checks need it
    return pd.read_excel(path, index_col=[0, 1])


class _WarningCapture(logging.Handler):
    """Collects the messages of the ``morphometry`` WARNING records emitted during one call."""

    def __init__(self):
        """Create an empty capture at WARNING level."""
        super().__init__(level=logging.WARNING)
        self.messages = []

    def emit(self, record):
        """Store a record's formatted message.

        :param record: The log record.
        """
        self.messages.append(record.getMessage())


def _call(fn, *args, **kwargs):
    """Call ``fn``, catching every exception and the ``morphometry`` warnings it logs.

    Measurements are caught per call with ``except Exception``, as ``scripts/process_nako.py`` does.

    :param fn: The function.
    :param args: Positional arguments.
    :param kwargs: Keyword arguments.
    :return: ``(result, exception, warning_messages)``; ``result`` is ``None`` when it raised.
    """
    capture = _WarningCapture()
    lib_logger = logging.getLogger('morphometry')
    lib_logger.addHandler(capture)
    try:
        return fn(*args, **kwargs), None, capture.messages
    except Exception as exc:  # noqa: BLE001 - per-measurement isolation, as in process_nako.py
        return None, exc, capture.messages
    finally:
        lib_logger.removeHandler(capture)


def _error_text(exc) -> str:
    """Format an exception for a payload ``error`` field.

    :param exc: The exception.
    :return: ``"<ExceptionType>: <message>"``.
    """
    return f'{type(exc).__name__}: {exc}'


def _point(v) -> list:
    """A point as a JSON list of three plain floats.

    :param v: A ``(3,)`` array-like.
    :return: ``[x, y, z]``.
    """
    return [float(x) for x in np.asarray(v, dtype=float)]


def _side_record(value, points: dict, error_hint: str) -> dict:
    """A payload side record: ``{"value", "points"}``, or ``{"value": null, "error"}`` if not finite.

    :param value: The measured value (may be NaN).
    :param points: Point name -> world point.
    :param error_hint: Error text for a non-finite value.
    :return: The record.
    """
    if not _finite(value):
        return {'value': None, 'error': error_hint}
    return {'value': float(value), 'points': {k: _point(v) for k, v in points.items()}}


def _failed_side(text: str) -> dict:
    """A failed side record.

    :param text: The error text.
    :return: ``{"value": None, "error": text}``.
    """
    return {'value': None, 'error': text}


def _measure(mask: Segmentation) -> tuple:
    """Measure all five parameters through the landmark getters, as the NaKo pipeline calls them.

    :param mask: The whole (two-sided) hip, LPI.
    :return: ``(parameters, raw)``: ``parameters`` is the payload's ``parameters`` dict (patient-side
        keys); ``raw`` maps ``param -> {image side: value or NaN}`` (a raised getter gives NaN) plus
        ``raw['torsion_reference']`` (``None`` if the getter raised), for the cross-checks.
    """
    halves = dict(zip(('left', 'right'), split_image_left_right(mask)))
    params = {name: {} for name in PARAMETERS}
    raw = {name: {} for name in PARAMETERS}

    # per-half getters: CCD and offset
    for name, getter in (('CCD', lambda h, s: get_ccd_landmarks(h, s, 1, isotropic=True)),
                         ('offset', lambda h, s: get_femoral_offset_projected_landmarks(h, s, 1, True, False))):
        for side, half in halves.items():
            lm, exc, _ = _call(getter, half, side)
            patient = image_side_to_patient_side(side)
            if exc is not None:
                params[name][patient] = _failed_side(_error_text(exc))
                raw[name][side] = np.nan
                continue
            raw[name][side] = lm.values[side]
            params[name][patient] = _side_record(lm.values[side], {k: lm.points_physical[k] for k in POINT_NAMES[name]},
                                                 f'{name} measurement returned NaN')

    # whole-hip getters: torsion (head line), AAV, CE; keys carry the image side as a prefix
    whole = {
        'torsion': lambda: get_anteversion_head_line_landmarks(mask, 1, isotropic=True),
        'AAV': lambda: get_acetabular_anteversion_landmarks(mask, FEMUR_LABEL, ACETABULUM_LABEL, isotropic=True),
        'CE': lambda: get_center_edge_landmarks(mask, FEMUR_LABEL, ACETABULUM_LABEL, isotropic=True, project=True),
    }
    for name, getter in whole.items():
        lm, exc, messages = _call(getter)
        if name == 'torsion':
            params[name]['reference'] = None if lm is None else lm.scalars['reference']
            raw['torsion_reference'] = params[name]['reference']
        for side in ('left', 'right'):
            patient = image_side_to_patient_side(side)
            if exc is not None:
                params[name][patient] = _failed_side(_error_text(exc))
                raw[name][side] = np.nan
                continue
            value = lm.values[side]
            raw[name][side] = value
            # library messages name image sides; say which image half this patient side is
            hint = f'image-{side} half ({patient.replace("_", " ")}): ' + (
                '; '.join(messages) or f'{name} measurement returned NaN')
            if not _finite(value):
                params[name][patient] = _failed_side(hint)
                continue
            points = {k: lm.points_physical[f'{side}_{k}'] for k in POINT_NAMES[name]}
            other = 'right' if side == 'left' else 'left'
            if name in ('torsion', 'AAV', 'CE') and f'{other}_head_center' in lm.points_physical:
                points['other_head_center'] = lm.points_physical[f'{other}_head_center']
            params[name][patient] = _side_record(value, points, hint)

    # keep the payload's key order stable: reference first, then the two sides
    if 'reference' in params['torsion']:
        t = params['torsion']
        params['torsion'] = {'reference': t['reference'], 'patient_right': t['patient_right'],
                             'patient_left': t['patient_left']}
    return params, raw


def _reference_values(mask: Segmentation) -> dict:
    """Fresh ``calculate_*`` values for check (a), called exactly as ``scripts/process_nako.py`` calls them.

    :param mask: The whole (two-sided) hip, LPI.
    :return: ``param -> {image side: value or NaN}`` (a raised call gives NaN on the sides it covers),
        plus ``'torsion_reference'``.
    """
    halves = dict(zip(('left', 'right'), split_image_left_right(mask)))
    out = {name: {} for name in PARAMETERS}
    for side, half in halves.items():
        res, exc, _ = _call(calculate_ccd, half, None, side, 1, isotropic=True)
        out['CCD'][side] = np.nan if exc else res[0]
        res, exc, _ = _call(calculate_femoral_offset_projected, half, None, side, 1, True, False)
        out['offset'][side] = np.nan if exc else res
    res, exc, _ = _call(calculate_anteversion_head_line, mask, 1, isotropic=True)
    out['torsion'] = {'left': np.nan, 'right': np.nan} if exc else {'left': res[0], 'right': res[1]}
    out['torsion_reference'] = None if exc else res[2]
    res, exc, _ = _call(calculate_acetabular_anteversion, mask, FEMUR_LABEL, ACETABULUM_LABEL, isotropic=True)
    out['AAV'] = {'left': np.nan, 'right': np.nan} if exc else {'left': res[0], 'right': res[1]}
    res, exc, _ = _call(calculate_center_edge_angle, mask, FEMUR_LABEL, ACETABULUM_LABEL, isotropic=True, project=True)
    out['CE'] = {'left': np.nan, 'right': np.nan} if exc else {'left': res[0], 'right': res[1]}
    return out


def frame_of(mask: Segmentation) -> dict:
    """The payload ``frame``: unit physical directions of the index axes, and the patient directions.

    :param mask: The image.
    :return: ``{"index_axes": {"x", "y", "z"}, "patient": {"R", "A", "S"}}`` (lists of 3 floats).
    """
    affine = np.asarray(mask.affine, dtype=float)
    return {'index_axes': {a: _point(_unit(affine[:3, i])) for i, a in enumerate('xyz')},
            'patient': {k: list(v) for k, v in PATIENT_DIRECTIONS.items()}}


def check_payload(case_id: str, mask: Segmentation, params: dict, raw: dict, frame: dict, eval_table) -> list:
    """Run the export's cross-checks (a)-(d) on a measured case.

    :param case_id: The case id (for messages and the ``eval.xlsx`` row).
    :param mask: The whole hip, LPI (for the half boundary and the femur-label warning).
    :param params: The payload ``parameters`` (from :func:`_measure`).
    :param raw: The getter values per image side (from :func:`_measure`).
    :param frame: The payload ``frame``.
    :param eval_table: The ``eval.xlsx`` table (see :func:`read_eval`).
    :return: A list of failure strings (empty if every check passed). Femur landmarks outside the
        femur label are logged as warnings and are not failures.
    """
    failures = []
    fresh = _reference_values(mask)
    if raw.get('torsion_reference') != fresh['torsion_reference']:
        failures.append(f'(a) torsion reference {raw.get("torsion_reference")!r} != calculate '
                        f'{fresh["torsion_reference"]!r}')

    boundary = mask.shape[0] // 2  # == left half's shape[0] of split_image_left_right
    array = np.asarray(mask.array)
    row = f'{case_id}{EVAL_ROW_SUFFIX}'
    for name in PARAMETERS:
        for side in ('left', 'right'):
            patient = image_side_to_patient_side(side)
            value = raw[name][side]
            # (a) the getter value is the calculate_* value
            if not values_agree(value, fresh[name][side], CALCULATE_TOLERANCE):
                failures.append(f'(a) {name} {patient}: getter {value!r} != calculate {fresh[name][side]!r}')
            # (b) the published table
            try:
                published = eval_table.loc[(row, patient.split('_')[1]), EVAL_COLUMNS[name]]
            except KeyError:
                failures.append(f'(b) {name} {patient}: no eval.xlsx row ({row}, {patient.split("_")[1]})')
            else:
                if not values_agree(value, published, EVAL_TOLERANCE):
                    failures.append(f'(b) {name} {patient}: value {value!r} vs eval.xlsx {published!r}')
            rec = params[name][patient]
            if rec['value'] is None:
                continue
            # (c) the physical points reproduce the value
            reference = params['torsion']['reference'] if name == 'torsion' else 'head_line'
            try:
                recomputed = physical_value(name, rec['points'], frame, reference=reference)
            except (KeyError, ValueError) as exc:
                failures.append(f'(c) {name} {patient}: cannot recompute ({_error_text(exc)})')
            else:
                expected = abs(rec['value']) if name == 'torsion' else rec['value']
                if not abs(recomputed - expected) <= PHYSICAL_TOLERANCE:
                    failures.append(f'(c) {name} {patient}: physical {recomputed!r} vs value {rec["value"]!r}')
            # (d) every point of this side lies on this side's image half
            for pname, point in rec['points'].items():
                if pname == 'other_head_center':
                    continue
                index = np.asarray(mask.transform_physical_point_to_index(point), dtype=float)
                on_side = index[0] < boundary if side == 'left' else index[0] >= boundary
                if not on_side:
                    failures.append(f'(d) {name} {patient}: {pname} at index x {index[0]:.2f} is not on the '
                                    f'image-{side} half (boundary {boundary})')
                if pname in FEMUR_POINTS[name]:
                    voxel = np.rint(index).astype(int)
                    inside = (np.all(voxel >= 0) and np.all(voxel < array.shape)
                              and array[tuple(voxel)] == FEMUR_LABEL)
                    if not inside:
                        logger.warning('case %s: %s %s %s (voxel %s) is outside the femur label',
                                       case_id, name, patient, pname, voxel.tolist())
    return failures


def build_payload(case_id: str, mask: Segmentation, eval_table=DEFAULT_EVAL,
                  meshes: dict = None) -> dict:
    """Measure one case, cross-check it and assemble its viewer payload.

    :param case_id: The case id (the segmentation file name without its suffix).
    :param mask: The whole hip segmentation, loaded with :func:`load_mask`.
    :param eval_table: ``eval.xlsx`` as a path (read with :func:`read_eval`) or an already-read table.
    :param meshes: Mesh name -> ``(label, face budget)``; defaults to :data:`MESHES`.
    :return: ``{"case", "frame", "meshes", "parameters"}``; every point is a RAS-mm list, and each
        parameter has ``patient_right`` / ``patient_left`` records ``{"value", "points"}`` or
        ``{"value": None, "error"}`` (torsion also has ``"reference"``).
    :raises ExportCheckError: If any cross-check fails; the message names the case and every failure.
    """
    if isinstance(eval_table, (str, Path)):
        eval_table = read_eval(str(eval_table))
    frame = frame_of(mask)
    params, raw = _measure(mask)
    failures = check_payload(case_id, mask, params, raw, frame, eval_table)
    if failures:
        raise ExportCheckError(f'case {case_id}: ' + '; '.join(failures))
    array = np.asarray(mask.array)
    affine = np.asarray(mask.affine, dtype=float)
    encoded = {name: encode_mesh(*label_mesh(array, label, affine, faces))
               for name, (label, faces) in (meshes or MESHES).items()}
    return {'case': case_id, 'frame': frame, 'meshes': encoded, 'parameters': params}


def index_entry(file_name: str, payload: dict) -> dict:
    """The case-list entry of a payload for ``index.js``.

    :param file_name: ``case_NN``.
    :param payload: The payload.
    :return: ``{"file", "case", "values": {param: {"patient_right", "patient_left"}}}``.
    """
    return {'file': file_name, 'case': payload['case'],
            'values': {name: {s: rec[s]['value'] for s in ('patient_right', 'patient_left')}
                       for name, rec in payload['parameters'].items()}}


# --------------------------------------------------------------------------------------------------
# CLI


def parse_args(argv=None) -> argparse.Namespace:
    """Parse the command line (there is deliberately no password option).

    :param argv: Arguments, or ``None`` for ``sys.argv[1:]``.
    :return: The namespace.
    """
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--segmentations', type=Path, default=DEFAULT_SEGMENTATIONS,
                    help=f'directory of NaKo hip segmentations (default {DEFAULT_SEGMENTATIONS})')
    ap.add_argument('--eval', type=Path, default=DEFAULT_EVAL, help=f'eval.xlsx (default {DEFAULT_EVAL})')
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT, help=f'output directory (default {DEFAULT_OUT})')
    ap.add_argument('--cases', nargs='+', default=None, help='case ids to export (default: all)')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) // 2),
                    help='worker processes (1 = run in this process)')
    return ap.parse_args(argv)


def read_password() -> str:
    """Read the site password: ``NAKO_VIEWER_PASSWORD``, or ``getpass`` twice with a confirmation.

    :return: The password (never printed or logged).
    :raises SystemExit: If the prompted passwords differ or are empty.
    """
    env = os.environ.get('NAKO_VIEWER_PASSWORD')
    if env:
        return env
    first = getpass.getpass('Viewer password: ')
    second = getpass.getpass('Repeat password: ')
    if first != second:
        raise SystemExit('passwords do not match')
    if not first:
        raise SystemExit('empty password')
    return first


def _iterations() -> int:
    """The PBKDF2 iteration count: ``NAKO_VIEWER_ITERATIONS`` if set (tests), else :data:`ITERATIONS`.

    A count below :data:`ITERATIONS` is only accepted together with
    ``NAKO_VIEWER_ALLOW_WEAK_KDF_FOR_TESTS=1``; any count other than :data:`ITERATIONS` is logged as
    a WARNING, so a weakened KDF never goes unnoticed in a run log.

    :return: The count.
    :raises SystemExit: If ``NAKO_VIEWER_ITERATIONS`` is not a positive integer, or is below
        :data:`ITERATIONS` without the test flag.
    """
    env = os.environ.get('NAKO_VIEWER_ITERATIONS')
    if not env:
        return ITERATIONS
    try:
        count = int(env)
    except ValueError:
        raise SystemExit(f'NAKO_VIEWER_ITERATIONS must be an integer, got {env!r}') from None
    if count < 1:
        raise SystemExit(f'NAKO_VIEWER_ITERATIONS must be positive, got {count}')
    if count < ITERATIONS and os.environ.get('NAKO_VIEWER_ALLOW_WEAK_KDF_FOR_TESTS') != '1':
        raise SystemExit(f'refusing NAKO_VIEWER_ITERATIONS={count} (< {ITERATIONS}): a weak KDF is for tests only; '
                         'unset it, or also set NAKO_VIEWER_ALLOW_WEAK_KDF_FOR_TESTS=1 for a test site')
    if count != ITERATIONS:
        logger.warning('PBKDF2 iteration count is %d, not the default %d (NAKO_VIEWER_ITERATIONS)', count, ITERATIONS)
    return count


def _result_of(future, case_id: str) -> tuple:
    """The result of one worker future, turning any exception into a failed case.

    ``_export_case`` already catches everything a case can raise; what is left are failures of the
    pool itself (a worker killed by the OOM killer or a segfault gives ``BrokenProcessPool`` for its
    case and every case still pending). Those must not escape after ``site/data`` was wiped.

    :param future: A ``concurrent.futures.Future`` of :func:`_export_case`.
    :param case_id: The case the future belongs to.
    :return: ``(case_id, payload or None, error text or None, seconds)`` as :func:`_export_case`.
    """
    try:
        return future.result()
    except Exception:  # noqa: BLE001 - a crashed worker fails its cases, not the run
        return case_id, None, f'worker failed: {traceback.format_exc()}', 0.0


def _export_case(case_id: str, path: str, eval_path: str) -> tuple:
    """Worker: load, measure, check and build one case.

    :param case_id: The case id.
    :param path: Its segmentation file.
    :param eval_path: ``eval.xlsx``.
    :return: ``(case_id, payload or None, error text or None, seconds)``.
    """
    start = time.time()
    try:
        payload = build_payload(case_id, load_mask(path), eval_table=eval_path)
        return case_id, payload, None, time.time() - start
    except ExportCheckError as exc:
        return case_id, None, str(exc), time.time() - start
    except Exception:  # noqa: BLE001 - a failed case is reported and skipped
        return case_id, None, traceback.format_exc(), time.time() - start


def _refuse_out_in_repo(out: Path) -> None:
    """Refuse an output directory that lies inside the repository (:data:`REPO`).

    ``plain/`` holds the unencrypted payloads with the case ids and is not git-ignored, so an export
    into the checkout is one ``git add -A`` away from committing participant data; ``site/`` would
    also land on top of the git-ignored mkdocs ``/site``. Both paths are resolved first (relative
    paths against the working directory, symlinks followed), so neither a relative path nor a symlink
    from outside gets around the check.

    :param out: The requested output directory (it need not exist).
    :raises SystemExit: If ``out`` is the repository root or lies below it.
    """
    resolved, repo = Path(out).resolve(), Path(REPO).resolve()
    if resolved == repo or resolved.is_relative_to(repo):
        raise SystemExit(f'refusing --out {out}: it is inside the repository ({repo}); plain/ is unencrypted, '
                         'names the case ids and is not git-ignored. Choose a directory outside the repo.')


def _prepare_out(out: Path) -> tuple:
    """Delete and recreate ``out/site`` (a fresh copy of ``viewer/`` without ``tests/``) and ``out/plain``.

    :param out: The output directory; it must lie outside the repository (see
        :func:`_refuse_out_in_repo`), checked before anything is deleted or written.
    :return: ``(plain_dir, data_dir)``.
    :raises SystemExit: If ``out`` lies inside the repository.
    """
    _refuse_out_in_repo(out)
    site, plain = out / 'site', out / 'plain'
    for d in (site, plain):
        if d.exists():
            shutil.rmtree(d)
    shutil.copytree(VIEWER_DIR, site, ignore=shutil.ignore_patterns('tests'))
    (site / 'data').mkdir()
    plain.mkdir(parents=True)
    return plain, site / 'data'


def main(argv=None) -> int:
    """Run the export (see the module docstring).

    :param argv: Command-line arguments, or ``None`` for ``sys.argv[1:]``.
    :return: The exit code: 0 if every case was written and the self-check passed, 1 if any case
        failed, 2 for a usage error.
    """
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format='%(levelname)s %(name)s: %(message)s')
    available = {case_id_of(p): p for p in sorted(args.segmentations.glob(f'*{FILE_SUFFIX}'))}
    wanted = args.cases if args.cases else list(available)
    missing = [c for c in wanted if c not in available]
    if missing:
        print(f'unknown case ids (not in {args.segmentations}): {missing}', file=sys.stderr)
        return 2
    if not wanted:
        print(f'no segmentations in {args.segmentations}', file=sys.stderr)
        return 2

    _refuse_out_in_repo(args.out)  # before asking for the password (_prepare_out checks again)
    iterations = _iterations()  # refuse a weak KDF before asking for the password or touching --out
    password = read_password()
    salt = os.urandom(16)
    key = derive_key(password, salt, iterations)
    del password
    plain, data = _prepare_out(args.out)

    names = dict((case, name) for name, case in case_file_names(wanted))
    jobs = [(case, str(available[case]), str(args.eval)) for case in sorted(wanted)]
    if args.workers <= 1:
        results = (_export_case(*job) for job in jobs)
        pool = None
    else:
        pool = concurrent.futures.ProcessPoolExecutor(max_workers=args.workers)
        futures = {pool.submit(_export_case, *job): job[0] for job in jobs}
        results = (_result_of(f, futures[f]) for f in concurrent.futures.as_completed(futures))

    entries, failed = {}, {}
    start = time.time()
    try:
        for case, payload, error, seconds in results:
            name = names[case]
            if error is not None:
                failed[case] = error
                print(f'FAILED {name} (case {case}, {seconds:.0f} s):\n{error}', file=sys.stderr, flush=True)
                continue
            (plain / f'{name}.json').write_text(json.dumps(payload, indent=1))
            (data / f'{name}.js').write_text(case_js_text(key, name, payload))
            entries[name] = index_entry(name, payload)
            print(f'wrote {name} (case {case}, {seconds:.0f} s)', flush=True)
    finally:
        if pool is not None:
            pool.shutdown()

    cases = [entries[n] for n in sorted(entries)]
    index_text = index_js_text(key, salt, iterations, cases)
    (data / 'index.js').write_text(index_text)

    # self-check: the written index and every case file decrypt with the derived key
    if read_index_js((data / 'index.js').read_text(), key) != json.loads(json.dumps(cases)):
        print('self-check FAILED: index.js does not decrypt to the case list', file=sys.stderr)
        return 1
    prefix = 'window.NAKO_VIEWER.register("'
    for entry in cases:
        text = (data / f'{entry["file"]}.js').read_text()
        blob = text[len(prefix) + len(entry['file']) + len('", "'):-len('");\n')]
        if json.loads(decrypt(key, blob, entry['file']))['case'] != entry['case']:
            print(f'self-check FAILED: {entry["file"]}.js', file=sys.stderr)
            return 1

    print(f'{len(cases)}/{len(wanted)} cases written to {args.out / "site"} in {time.time() - start:.0f} s; '
          f'{len(failed)} failed{": " + ", ".join(sorted(failed)) if failed else ""}')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
