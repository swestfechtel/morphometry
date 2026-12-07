"""Unit tests for the NaKo viewer export helpers (``scripts/viewer_export/{mesh,crypto}.py``).

They pin the mesh extraction (bounds, face budget, absent label), the quantised mesh encoding
(round trip within half a quantisation step) and the AES-GCM / PBKDF2 contract that the browser
(WebCrypto) must be able to decrypt.
"""
import base64
import hashlib
import importlib.util
import pathlib

import numpy as np
import pytest
from cryptography.exceptions import InvalidTag

_DIR = pathlib.Path(__file__).resolve().parents[2] / 'scripts' / 'viewer_export'


def _load(name: str):
    """Load ``scripts/viewer_export/<name>.py`` as a standalone module.

    :param name: Module file stem.
    :return: The loaded module.
    """
    spec = importlib.util.spec_from_file_location(f'viewer_export_{name}', _DIR / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mesh = _load('mesh')
crypto = _load('crypto')


def _cube_case():
    """A 10^3 cube of label 1 in a 20^3 volume, with a 2 mm scaling affine plus translation.

    :return: ``(mask, affine, (lo_mm, hi_mm))`` with the cube's physical bounds.
    """
    mask = np.zeros((20, 20, 20), dtype=np.uint8)
    mask[5:15, 5:15, 5:15] = 1
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = [10.0, -20.0, 30.0]
    lo = affine[:3, :3] @ np.array([5, 5, 5]) + affine[:3, 3]
    hi = affine[:3, :3] @ np.array([14, 14, 14]) + affine[:3, 3]
    return mask, affine, (lo, hi)


def test_label_mesh_cube():
    mask, affine, (lo, hi) = _cube_case()
    vertices, faces = mesh.label_mesh(mask, 1, affine, target_faces=100)
    assert vertices.dtype == np.float32 and vertices.shape[1] == 3
    assert faces.dtype == np.uint32 and faces.shape[1] == 3
    assert len(vertices) > 0 and len(faces) > 0
    assert len(faces) <= 100
    assert np.all(vertices >= lo - 2) and np.all(vertices <= hi + 2)


def test_label_mesh_absent_label_raises_valueerror():
    mask, affine, _ = _cube_case()
    with pytest.raises(ValueError):
        mesh.label_mesh(mask, 7, affine, target_faces=100)


def test_label_mesh_respects_face_budget_on_sphere():
    g = np.indices((40, 40, 40)).astype(float) - 19.5
    mask = (np.sqrt((g ** 2).sum(axis=0)) <= 15).astype(np.uint8)
    vertices, faces = mesh.label_mesh(mask, 1, np.eye(4), target_faces=500)
    assert 0 < len(faces) <= 500


@pytest.mark.parametrize('sx', [2.0, -2.0])
def test_label_mesh_faces_wind_outward(sx):
    g = np.indices((40, 40, 40)).astype(float) - 19.5
    mask = (np.sqrt((g ** 2).sum(axis=0)) <= 12).astype(np.uint8)
    affine = np.diag([sx, 2.0, 2.0, 1.0])
    vertices, faces = mesh.label_mesh(mask, 1, affine, target_faces=800)
    v = vertices.astype(float)
    tri = v[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    centroids = tri.mean(axis=1)
    assert np.mean(np.einsum('ij,ij->i', normals, centroids - v.mean(axis=0))) > 0


def _decode(enc: dict):
    """Decode ``encode_mesh`` output the way the browser does.

    :param enc: The dict returned by ``encode_mesh``.
    :return: ``(positions float64 (V,3), indices uint32 (F,3))``.
    """
    q = np.frombuffer(base64.b64decode(enc['positions']), dtype='<u2').reshape(-1, 3)
    pos = np.array(enc['min']) + q * np.array(enc['scale'])
    idx = np.frombuffer(base64.b64decode(enc['indices']), dtype='<u4').reshape(-1, 3)
    return pos, idx


def test_encode_mesh_roundtrip():
    rng = np.random.default_rng(0)
    vertices = (rng.random((50, 3)) * [100, 40, 7] - 30).astype(np.float32)
    faces = rng.integers(0, 50, size=(30, 3)).astype(np.uint32)
    enc = mesh.encode_mesh(vertices, faces)
    pos, idx = _decode(enc)
    assert np.all(np.abs(pos - vertices) <= np.array(enc['scale']) / 2 + 1e-4)
    assert np.array_equal(idx, faces)


def test_crypto_roundtrip():
    key = crypto.derive_key('pw', b'salt' * 4, 1000)
    blob = crypto.encrypt(key, b'hello', 'aad')
    assert crypto.decrypt(key, blob, 'aad') == b'hello'
    with pytest.raises(InvalidTag):
        crypto.decrypt(crypto.derive_key('other', b'salt' * 4, 1000), blob, 'aad')
    with pytest.raises(InvalidTag):
        crypto.decrypt(key, blob, 'other-aad')


def test_encrypt_fresh_iv():
    key = crypto.derive_key('pw', b'salt' * 4, 1000)
    assert crypto.encrypt(key, b'x', 'a') != crypto.encrypt(key, b'x', 'a')


def test_derive_key_vector():
    assert crypto.derive_key('password', b'salt' * 4, 1000) == hashlib.pbkdf2_hmac(
        'sha256', b'password', b'salt' * 4, 1000)
