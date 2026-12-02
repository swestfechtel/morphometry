"""Surface-mesh extraction and compact encoding for the static NaKo viewer export."""
import base64

import numpy as np
import pyvista as pv
from skimage.measure import marching_cubes


def label_mesh(mask: np.ndarray, label: int, affine: np.ndarray, target_faces: int) -> tuple[np.ndarray, np.ndarray]:
    """Extract a smoothed, decimated surface mesh of one label in physical (RAS mm) coordinates.

    Marching cubes (level 0.5 on the binary label, ascent gradient so faces wind outward) runs in index space; the vertices are then mapped
    through ``affine``, lightly Taubin-smoothed and decimated to at most ``target_faces`` triangles.

    :param mask: 3-D integer label array.
    :param label: Label value to extract.
    :param affine: 4x4 index-to-mm affine of ``mask``.
    :param target_faces: Upper bound on the number of triangles returned.
    :return: ``(vertices float32 (V, 3), faces uint32 (F, 3))``; faces wind outward in world space
        (reversed when ``det(affine[:3, :3]) < 0``).
    :raises ValueError: If the label is absent or yields no surface.
    """
    binary = (np.asarray(mask) == label)
    if not binary.any():
        raise ValueError(f'label {label} is not present in the mask')
    # Pad so a label touching the array border still produces a closed surface.
    padded = np.pad(binary.astype(np.float32), 1)
    try:
        verts, faces, _, _ = marching_cubes(padded, level=0.5, gradient_direction='ascent')
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f'label {label} yields no surface: {exc}') from exc
    verts = verts - 1.0  # undo the padding offset
    affine = np.asarray(affine, dtype=float)
    verts = verts @ affine[:3, :3].T + affine[:3, 3]

    poly = pv.PolyData(verts, np.hstack([np.full((len(faces), 1), 3), faces]).ravel())
    poly = poly.smooth_taubin(n_iter=20, pass_band=0.1)
    poly = poly.triangulate().clean()
    # decimate() can stop short of the requested reduction; tighten until the budget is met.
    target_reduction = 1.0 - target_faces / max(poly.n_faces_strict, 1)
    for _ in range(10):
        if poly.n_faces_strict <= target_faces:
            break
        poly = poly.decimate(min(max(target_reduction, 0.05), 0.99)).triangulate().clean()
        target_reduction = 1.0 - 0.9 * target_faces / max(poly.n_faces_strict, 1)
    if poly.n_faces_strict > target_faces:
        raise ValueError(f'could not decimate label {label} to {target_faces} faces')
    out_faces = poly.faces.reshape(-1, 4)[:, 1:]
    if len(out_faces) == 0:
        raise ValueError(f'label {label} produced an empty mesh')
    if np.linalg.det(affine[:3, :3]) < 0:
        # A mirroring affine flips the winding; reverse it so faces stay outward-facing in world space.
        out_faces = out_faces[:, ::-1]
    return np.asarray(poly.points, dtype=np.float32), out_faces.astype(np.uint32)


def encode_mesh(vertices: np.ndarray, faces: np.ndarray) -> dict:
    """Encode a mesh compactly: vertices quantised to uint16 per axis, indices as uint32.

    A vertex decodes as ``min + q * scale`` per axis, with an error of at most ``scale / 2``.

    :param vertices: Float array ``(V, 3)``.
    :param faces: Integer array ``(F, 3)`` of vertex indices.
    :return: ``{"min": [3 floats], "scale": [3 floats], "positions": base64(uint16 LE, V*3),
        "indices": base64(uint32 LE, F*3)}``.
    """
    v = np.asarray(vertices, dtype=np.float64)
    vmin = v.min(axis=0)
    span = v.max(axis=0) - vmin
    scale = np.where(span > 0, span / 65535.0, 1.0)
    q = np.rint((v - vmin) / scale).astype('<u2')
    idx = np.asarray(faces).astype('<u4')
    return {
        'min': [float(x) for x in vmin],
        'scale': [float(x) for x in scale],
        'positions': base64.b64encode(q.tobytes()).decode('ascii'),
        'indices': base64.b64encode(idx.tobytes()).decode('ascii'),
    }
