# Changelog

One shared semantic version (`VERSION`) covers all four images. Entries are prefixed
`nnunet:`, `torsion:`, `api:` or `frontend:`.

## [1.2.0] - 2026-12-07

- torsion: input guards from the NMDID outlier review (`tibia.py`, `utils.py`, `knee.py`, `image_io.py`, `femur.py`, `geometry.py`, `constants.py`, `whole_leg.py`). Empty or degenerate masks now raise a named `ValueError`, which `compute_torsion.py` catches per measurement, where they used to raise a bare `IndexError` or return a silent NaN centroid. `get_layer_with_largest_diameter` no longer crashes on a mask with fewer sagittal columns than axial layers, and returns bit-identical layers on every input that worked before. Every MRI and CT golden passes un-recaptured; the PA000001 / PA001127 pipeline fixtures are unchanged. The CT-only NMDID changes (lesser-trochanter specks, crossed-leg tibia assignment, knee crop, CE `NaN` for an edge below the head) do not run in the torsion image.
- torsion: new golden `tibial_torsion_ct_left_own_bones` (48.03, the CT fixture's tibial torsion on its own leg's bones; `tibial_torsion_ct_left` stays the two-leg mixture it always was). It is a newly pinned value, not a moved one, but the release rule counts every torsion golden added since the last tag, hence MINOR rather than PATCH.
- api: carries the same library changes (`constants.py`, `image_io.py`); no endpoint or value change.

## [1.1.0] - 2026-12-02

- torsion: hip landmark getters (`get_ccd_landmarks`, `get_femoral_offset_projected_landmarks`, `get_anteversion_head_line_landmarks`, `get_acetabular_anteversion_landmarks`, `get_center_edge_landmarks`, returning `HipLandmarks`) expose the points behind CCD, femoral torsion against the head line, acetabular version, CE and projected offset; the `calculate_*` functions delegate to them. Every measured value is unchanged (MRI and CT goldens pass un-recaptured), so a rebuilt image computes the same numbers as 1.0.0.

## [1.0.0] - 2026-11-25

- nnunet: ResEncUNetXL 5-fold ensemble for hip/knee/ankle segmentation (datasets 004, 006, 007), same checkpoints and the exact package set of the pre-versioning image `sha256:70229af9…` (now pinned in `api/docker/nnunet_torsion/requirements.txt`); rebuilt slim (79.5 GB → 25.6 GB) by dropping the duplicate checkpoint layer, the unused `checkpoint_best.pth` files and the pip cache. Checked on stored examination 0003590329 (all three regions): old vs slim masks differ by 0–2 voxels per region (of ~16 M), within the pre-versioning image's own run-to-run variation (1–2 voxels; nnUNet on GPU is not bit-deterministic); all 24 model files byte-identical to `checkpoints.sha256`.
- torsion: morphometry library as of this release (mirror-equivariant torsion/CCD, QC gates, 3-D NaKo CCD), packaged with pinned dependencies.
- api: FastAPI service with DICOM/Orthanc ingest, two-phase torsion upload, RQ worker dispatch and username/password plus API-key auth.
- frontend: Next.js 15 web UI for the API.

### Pre-versioning history

Images built before versions existed, kept locally as `swestfechtel/torsion:pre-<sha>`:

- torsion: `pre-1bd8980`
- torsion: `pre-2d1fc91`
- torsion: `pre-51ce760`
- torsion: `pre-6d7be91`
- torsion: `pre-7ccaf44`
- torsion: `pre-822181b`
- torsion: `pre-pin-2026-06-17`
- nnunet: superseded Docker Hub manifest `sha256:69b6e0e0400daf13221c8ab6b24f472b827c882b6cc0f49ef3d033a2b0b34cff`
- nnunet: local image `sha256:70229af92e5a589e7f3ff615c539f42a09a748535b72bfb917a6d95ea67a7f9c` (79.5 GB), the image the API ran before 1.0.0; not archived on Docker Hub, superseded by the slim 1.0.0 build (same software and checkpoints)
