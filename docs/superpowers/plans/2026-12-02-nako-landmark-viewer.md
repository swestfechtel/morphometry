# NaKo Landmark Viewer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A password-protected static 3-D viewer that shows, for the 60 NaKo verification cases, the
landmarks, lines and planes the model uses for CCD, femoral torsion (head line), AAV, CE and offset.

**Architecture:**
1. The five hip measurements gain public `get_*_landmarks` functions, and each `calculate_*` is rebuilt
   on them without changing any number.
2. A Python export turns each case into one JSON payload with meshes and landmarks in RAS mm,
   cross-checks the values, encrypts the payload with AES-GCM and writes a static site.
3. A classic-script three.js viewer decrypts it in the browser with WebCrypto.

**Tech Stack:**
- Python 3.10 venv (`/home/simon/Work/morphometry/venv`): numpy, scikit-image, pyvista, `cryptography`
  (new), `playwright` (new, test only);
- three.js r147 UMD (vendored) + its `examples/js` OrbitControls;
- Node 22 (`node --test`) for the JS unit tests.

**Spec:** `docs/superpowers/specs/2026-12-02-nako-landmark-viewer-design.md`

**Work location:** worktree `/home/simon/Work/morphometry-viewer`, branch `feat/nako-landmark-viewer`
(off `main` at fd67944). Python: `/home/simon/Work/morphometry/venv/bin/python` (written `PY` below).

## Global Constraints

- **No measurement value may change.** Gate every library task on the full suite, including CT:
  - command: `PY -m pytest -q`;
  - it must pass with **no golden re-capture** (`MORPH_UPDATE_GOLDEN` is never set in this plan);
  - CT tests read over sshfs and take minutes. A skip because data is absent counts as a failure to
    verify: report it, don't ignore it.
- Unencrypted NaKo data (case ids, meshes, landmarks) never goes into the repo or into the publishable
  site directory.
- The NaKo case id appears only inside encrypted payloads. Data files are named `case_01` … `case_60`
  (sorted case-id order).
- Encryption:
  - PBKDF2-HMAC-SHA-256, random 16-byte salt, **600 000 iterations**, giving a 256-bit key;
  - AES-256-GCM with a fresh random 12-byte IV per file, and the file's own name as AAD;
  - stored as base64 of `iv || ciphertext+tag`.
- The password comes from env `NAKO_VIEWER_PASSWORD` or an interactive `getpass` prompt. It is never
  taken from argv or a file, and never logged.
- Sides in the viewer and the payload are **patient** sides. Image-left half = patient right.
- Parameters, in this order: CCD (3-D, `calculate_ccd(...)[0]`), femoral torsion
  (`calculate_anteversion_head_line`), AAV, CE (`project=True`), offset
  (`calculate_femoral_offset_projected`). No alpha angle, no MR images.
- Viewer:
  - no npm, no CDN, no `fetch`, no ES modules at runtime (all classic `<script src>`), so the site
    opens from `file://`;
  - the key is held in memory only, never in `localStorage`;
  - explanation texts in English.
- Docstrings verbose (`:param:` / `:return:` for every parameter), as CLAUDE.md requires.
- Pushing to `gh-pages` and enabling Pages happen **only after the user says so**. They are not part of
  any task.
- Run every library call with the NaKo arguments of `scripts/process_nako.py` on `main`. The mask is
  loaded by `Segmentation('nibabel').read_image(p); transform_coordinate_system(); remove_outliers()`.

## Review Focus

1. **A side whose measurement failed** (NaN in `eval.xlsx`, e.g. a case whose head-line torsion is NaN on one side): the
   viewer shows "not measured" for that side with no stray geometry, and the other side still draws.
   Pinned in Task 5 (payload) and Task 7 (smoke).
2. **Torsion's `x_axis` fallback:** the overlay draws the image x-axis as the reference and labels it
   "fallback: image x-axis", not "head line". Pinned in Tasks 2 and 7.
3. **A wrong password:** a clear "wrong password" message, nothing decrypted, and the user can retry
   without reloading. Pinned in Task 6 (core) and Task 7 (smoke).
4. **Frame mix-ups between halves**, i.e. a right-side landmark drawn in the left hip or offset by the
   half width. Caught by the per-landmark "inside its own bone/side" check and the physical-space
   recompute in Task 5.
5. **Opening `index.html` from `file://`** (the zip fallback) works exactly as over http. Pinned in
   Task 7 (the smoke test runs both).

---

### Task 1: `HipLandmarks` + CCD and offset landmark functions

**Files:**
- Modify: `morphometry/measurements/hip.py`:
  - `calculate_ccd` (around 54–223);
  - `calculate_femoral_offset_projected` (around 1751–1780);
  - add the dataclass near the top.
- Modify: `morphometry/measurements/__init__.py`: re-export the new names, and add them to `__all__`.
- Test: `tests/characterization/test_hip_landmarks.py` (new, marker `needs_nako`, fixture `nako_sample`).

**Interfaces:**
- Produces:
  ```python
  @dataclass(frozen=True)
  class HipLandmarks:
      values: dict[str, float]               # image side ('left'/'right') -> value; NaN when that side failed
      points_index: dict[str, np.ndarray]    # name -> float (3,) index point, in the frame the value is computed in
      points_physical: dict[str, np.ndarray] # name -> float (3,) world mm (nibabel affine = RAS), same keys
      scalars: dict[str, float | str]
  def get_ccd_landmarks(hip_image: Image, side: str = 'left', segmentation_label: int = 1,
                        isotropic: bool = False, x_ratio: float = 1.) -> HipLandmarks
  def get_femoral_offset_projected_landmarks(hip_image: Segmentation, side: str = 'left',
                        femur_label: int = 1, isotropic: bool = False, ct: bool = False) -> HipLandmarks
  ```
- CCD point keys:
  - `head_center`, `neck_center`, `shaft_low`, `shaft_high`;
  - scalars `head_radius` (voxels) and `ccd_projected`;
  - `values[side]` = the 3-D CCD.
- Offset point keys:
  - `head_center`, `shaft_low`, `shaft_high`, unprojected;
  - `values[side]` = the offset.
- Rule for physical points:
  - convert each index point with the `Image` whose index frame it is in (`transform_index_to_physical_point`);
  - for CCD's right side that is the **mirrored** image (`mirror_image_left_right` keeps physical
    positions, so this is correct);
  - for offset it is the half that was passed in.
- `get_ccd_landmarks` has no knee path. `calculate_ccd` keeps its knee/plot/debug behaviour and calls
  `get_ccd_landmarks` whenever `knee_image is None`. The knee path is left as is (YAGNI; NaKo passes
  `None`).

- [ ] **Step 1: Write the failing tests** in `tests/characterization/test_hip_landmarks.py`:
  ```python
  @pytest.mark.needs_nako
  @pytest.mark.parametrize('side', ['left', 'right'])
  def test_ccd_landmarks_reproduce_value(nako_sample, side):
      half = split_image_left_right(nako_sample)[0 if side == 'left' else 1]
      lm = get_ccd_landmarks(half, side, 1, isotropic=True)
      assert lm.values[side] == calculate_ccd(half, None, side, 1, isotropic=True)[0]   # exact
      assert set(lm.points_index) == {'head_center', 'neck_center', 'shaft_low', 'shaft_high'}
      p = lm.points_physical
      a = angle_deg(p['neck_center'] - p['head_center'], p['shaft_high'] - p['shaft_low'])
      assert abs(max(a, 180 - a) - lm.values[side]) < 1e-3                             # frame check
  # same pair for get_femoral_offset_projected_landmarks: exact equality with
  # calculate_femoral_offset_projected(half, None, side, 1, True, False); physical check = distance from
  # head_center to the shaft line after removing each vector's component along the physical
  # direction of index axis y, |difference| < 1e-3.
  @pytest.mark.needs_nako
  def test_right_landmarks_lie_in_right_half(nako_sample): ...
  ```
  - The last test: for both functions, every `side='right'` physical point, mapped back through the
    *parent* image's inverse affine, has index x ≥ `left_half.shape[0]`. For `'left'` it is < that.
  - `angle_deg` is a tiny local test helper.
- [ ] **Step 2:** Run `PY -m pytest tests/characterization/test_hip_landmarks.py -v`. Expected: FAIL,
  import error.
- [ ] **Step 3:** Implement `HipLandmarks`, `get_ccd_landmarks` and
  `get_femoral_offset_projected_landmarks`:
  - move the landmark-finding lines out of the two `calculate_*` into the getters;
  - each `calculate_*` then reads `values[side]`, or computes its value from `points_index` exactly as
    before (same dtype casts, e.g. `astype('float32')` in the CCD angle);
  - add verbose docstrings stating the frame rule above.
- [ ] **Step 4:** Run the new tests, then the gate `PY -m pytest -q`. Expected: all pass, and
  `git status tests/golden` is clean.
- [ ] **Step 5:** Commit `feat(hip): expose CCD and projected-offset landmarks (values unchanged)`.

### Task 2: Head-line torsion landmarks

**Files:**
- Modify: `morphometry/measurements/hip.py`, `calculate_anteversion_head_line` (around 393–490).
- Modify: `morphometry/measurements/__init__.py`.
- Test: `tests/characterization/test_hip_landmarks.py`.

**Interfaces:**
- Consumes: `HipLandmarks` (Task 1).
- Produces:
  ```python
  def get_anteversion_head_line_landmarks(segmentation_mask: Image, segmentation_label: int = 1,
                        isotropic: bool = False, x_ratio: Optional[float] = None) -> HipLandmarks
  ```
- Point keys: `left_head_center`, `left_neck_base`, `right_head_center`, `right_neck_base`, in the
  **parent** index frame, as today. A failed side's keys are absent and its value is NaN.
- Scalars: `reference` ∈ {`'head_line'`, `'x_axis'`}.
- Physical points come from `segmentation_mask.transform_index_to_physical_point`.
- It raises `ValueError` when both sides fail, as now.
- `calculate_anteversion_head_line` returns `(values['left'], values['right'], scalars['reference'])`.

- [ ] **Step 1: Failing tests:**
  - exact equality of the 3-tuple with `calculate_anteversion_head_line(nako_sample, 1, isotropic=True)`;
  - the four keys are present;
  - physical check: the unsigned axial angle between the head line and each neck axis, both with their
    component along the physical direction of index z removed, equals `abs(value)` within 1e-3 when
    `reference == 'head_line'`;
  - add the "right points in the right half" assertion to the Task 1 test.
  - `test_head_line_fallback_reference`: on the fixture with the right half zeroed (`array[half:] = 0`,
    as the existing head-line tests do; reuse their helper if there is one),
    `scalars['reference'] == 'x_axis'`, the `right_*` keys are absent, and `values['right']` is NaN.
- [ ] **Step 2:** Run; expect FAIL.
- [ ] **Step 3:** Implement by moving the landmark and fallback logic into the getter; keep the
  plotting in `calculate_*`.
- [ ] **Step 4:** Run the new tests, then the gate `PY -m pytest -q`; goldens unchanged.
- [ ] **Step 5:** Commit `feat(hip): expose head-line antetorsion landmarks (values unchanged)`.

### Task 3: AAV and CE landmarks

**Files:**
- Modify: `morphometry/measurements/hip.py`:
  - `calculate_acetabular_anteversion` (around 894–1000);
  - `calculate_center_edge_angle` (around 1074–1200);
  - `_lateral_acetabular_edge_point` (around 1042), which must additionally return the band's upper
    slice index (or have it recomputed identically).
- Modify: `morphometry/measurements/__init__.py`.
- Test: `tests/characterization/test_hip_landmarks.py`.

**Interfaces:**
- Produces:
  ```python
  def get_acetabular_anteversion_landmarks(hip_image: Segmentation, femur_label: int = 1, acetabulum_label: int = 3,
                        isotropic: bool = False, ct: bool = False, acetabulum_radius_factor: float = 0.) -> HipLandmarks
  def get_center_edge_landmarks(hip_image: Segmentation, femur_label: int = 1, acetabulum_label: int = 3,
                        isotropic: bool = False, ct: bool = False, project: bool = False,
                        acetabulum_radius_factor: float = 0.) -> HipLandmarks
  ```
- AAV keys, all as 3-D index points in their **half** frame:
  - `{left,right}_head_center`;
  - `{left,right}_rim_posterior` (p1) and `{left,right}_rim_anterior` (p2), each `(x, y, slice)`;
  - scalar `slice_index`.
- CE keys:
  - `{left,right}_head_center`: the unprojected head centre, in the half frame;
  - `{left,right}_lateral_edge`: as computed, y = 0 when `project`;
  - `{left,right}_reference_tip` = head centre + `d_perp_index`, in the half frame;
  - `{left,right}_band_top` = (edge x, head-centre y, upper-limit slice);
  - scalars `{left,right}_head_radius`.
- Physical rule:
  - each half-frame point is converted with its half `Image` from `split_image_left_right`;
  - with `project=True`, the y of `lateral_edge`, `reference_tip` and `band_top` is replaced, **for
    display only**, by that side's head-centre index y before converting. This puts them in the coronal
    plane through that head centre;
  - the edge has no real y, and this must be stated in the docstring;
  - `points_index` keeps exactly what the value used.
- The AAV right-side perpendicular plot bug (spec, "found along the way") stays **unfixed**.

- [ ] **Step 1: Failing tests:**
  - for each getter, exact equality of `values` with the `calculate_*` tuple on `nako_sample`;
  - AAV physical check: in the axial plane (component along index z removed), the angle between the rim
    line (p1−p2) and the normal of the head line, folded to [0, 90], equals the value within 1e-3;
  - CE physical check: the angle between `reference_tip − head_center` and `lateral_edge − head_center`,
    both with their component along index y removed, equals the value within 1e-3;
  - the right-half assertion is extended to both getters.
- [ ] **Step 2:** Run; expect FAIL.
- [ ] **Step 3:** Implement. The `ct=True` and `acetabulum_radius_factor > 0` paths must keep calling the
  same code; the CT goldens pin them.
- [ ] **Step 4:** Run the gate `PY -m pytest -q`, **including** `needs_ct`; goldens unchanged.
- [ ] **Step 5:** Commit `feat(hip): expose AAV and CE landmarks (values unchanged)`.

### Task 4: Export helpers — meshes and encryption

**Files:**
- Create: `scripts/viewer_export/mesh.py` and `scripts/viewer_export/crypto.py` (plain modules; the
  tests load them with `importlib`, like `tests/unit/test_process_nako_large_script.py` does).
- Modify: `requirements.txt`: add `cryptography==<installed version>` and `playwright==<installed version>`
  (the latter test-only; mark it with a comment). Install both into the venv with
  `PY -m pip install cryptography playwright`.
- Test: `tests/unit/test_viewer_export.py`.

**Interfaces:**
- Produces (in `mesh.py`):
  ```python
  def label_mesh(mask: np.ndarray, label: int, affine: np.ndarray, target_faces: int) -> tuple[np.ndarray, np.ndarray]
      # marching cubes (skimage, level 0.5 on the binary label) in index space -> vertices @ affine (RAS mm),
      # light Taubin/Laplacian smoothing + decimation via pyvista to <= target_faces; float32 (V,3), uint32 (F,3)
  def encode_mesh(vertices: np.ndarray, faces: np.ndarray) -> dict
      # {"min": [3 floats], "scale": [3 floats], "positions": b64(uint16 LE, V*3), "indices": b64(uint32 LE, F*3)}
  ```
- Produces (in `crypto.py`):
  ```python
  ITERATIONS = 600_000
  def derive_key(password: str, salt: bytes, iterations: int = ITERATIONS) -> bytes      # hashlib.pbkdf2_hmac
  def encrypt(key: bytes, plaintext: bytes, aad: str) -> str                           # b64(iv||ct+tag)
  def decrypt(key: bytes, blob: str, aad: str) -> bytes                                # for tests and self-check
  CHECK_PLAINTEXT = b'nako-viewer-v1'
  ```

- [ ] **Step 1: Failing tests:**
  - `test_label_mesh_cube`: a 10³ cube of label 1 inside a 20³ zero array, with the affine `diag(2,2,2)`
    plus a translation:
    - every vertex lies within the cube's mm bounds ± 2 mm;
    - the face count is ≤ `target_faces`;
    - the mesh is non-empty.
  - `test_label_mesh_absent_label_raises_valueerror`.
  - `test_encode_mesh_roundtrip`: decoding (with a test helper) restores the positions within `scale/2`
    and the indices exactly.
  - `test_crypto_roundtrip`: a wrong key or wrong AAD raises `cryptography.exceptions.InvalidTag`.
  - `test_encrypt_fresh_iv`: encrypting the same plaintext twice gives different blobs.
  - `test_derive_key_vector`: `derive_key('password', b'salt'*4, 1000)` equals
    `hashlib.pbkdf2_hmac('sha256', b'password', b'salt'*4, 1000)`.
- [ ] **Step 2:** Run `PY -m pytest tests/unit/test_viewer_export.py -v`; expect FAIL.
- [ ] **Step 3:** Implement the functions with the signatures above.
- [ ] **Step 4:** Run; expect PASS.
- [ ] **Step 5:** Commit `feat(viewer): mesh and encryption helpers for the NaKo viewer export`.

### Task 5: Export script — payloads, checks, site

**Files:**
- Create: `scripts/export_nako_viewer.py`.
- Test: `tests/unit/test_viewer_export.py` (pure parts) and
  `tests/characterization/test_viewer_export_nako.py` (`needs_nako`, one case).

**Interfaces:**
- Consumes:
  - Tasks 1–3 getters;
  - `label_mesh`, `encode_mesh`, `derive_key`, `encrypt`, `CHECK_PLAINTEXT`, `ITERATIONS`.
- CLI:
  ```
  export_nako_viewer.py [--segmentations DIR=/home/simon/Data/NaKo_sample/segmentations]
      [--eval XLSX=/home/simon/Data/NaKo_sample/tables/eval.xlsx]
      [--out DIR=/home/simon/Data/NaKo_sample/viewer] [--cases ID ...] [--workers N]
  ```
  - It writes `OUT/plain/case_NN.json` (unencrypted, for inspection; never published) and
    `OUT/site/` (`index.html`, `viewer.js`, `core.js`, `style.css`, `vendor/`, `data/`).
  - `site/` is copied from the repo `viewer/`, excluding `viewer/tests/`. `data/` holds
    `case_NN.js` and `index.js`.
- `build_payload(case_id: str, mask: Segmentation) -> dict`. Payload JSON, with all points as RAS-mm
  lists:
  ```
  {"case": "<id>",
   "frame": {"index_axes": {"x": [..], "y": [..], "z": [..]},          # unit physical dirs of index axes
             "patient": {"R": [..], "A": [..], "S": [..]}},            # unit RAS dirs (constant for nibabel)
   "meshes": {"femur": encode_mesh(...), "acetabulum": ..., "cartilage": ...},
   "parameters": {
     "CCD":     {"patient_right": {"value": 131.2, "points": {...}} | {"value": null, "error": "..."}, "patient_left": ...},
     "torsion": {"reference": "head_line"|"x_axis", "patient_right": ..., "patient_left": ...},
     "AAV": ..., "CE": ..., "offset": ...}}
  ```
  - Point names drop the `left_`/`right_` prefix inside each patient side, e.g. CE `patient_right`
    carries `head_center`, `lateral_edge`, `reference_tip`, `band_top`.
  - AAV, torsion and (since 2026-12-02) CE also carry the other side's `head_center` as
    `other_head_center`, for drawing the head line.
  - Image side `left` maps to `patient_right`.
  - Meshes: femur 1, cartilage 2, acetabulum 3. `target_faces` is 40 000 for the femur, 20 000 each for
    the others. Encrypted files should come out ≤ 1.5 MB per case; tune the face counts if not.
- Checks, run in `build_payload`; any failure raises and aborts that case with its id:
  - (a) each value equals a fresh `calculate_*` call (1e-6, NaN==NaN);
  - (b) each value matches `eval.xlsx` within ±0.05:
    - read with `index_col=[0,1]`, with rows `(case + '_30_PD_FS_SPC_COR'` and the `.nii.gz` stem as
      stored, patient side);
    - columns `CCD`, `AT_murphy_headline`, `AAV`, `CE`, `Offset`;
    - NaN == NaN;
  - (c) the physical-space recompute, with the same formulas as the Task 1–3 tests (1e-3). Put the five
    formulas in one function `physical_value(param, side_points, frame) -> float`, shared with nothing
    else;
  - (d) every femur landmark of a side lies within 3 mm of that side's femur mesh vertices. (CE edge,
    AAV rims and `band_top` are acetabulum landmarks, so this check is skipped for them.)
- `main`:
  - reads the password once (env, or `getpass` twice with a confirmation);
  - draws one random salt per export and derives the key once;
  - writes each payload to `plain/` and the encrypted `case_NN.js`:
    `window.NAKO_VIEWER.register("case_NN", "<blob>");`, with AAD `"case_NN"`;
  - writes `index.js`:
    `window.NAKO_VIEWER.index({"version":1,"kdf":"PBKDF2-SHA256","iterations":600000,"salt":"<b64>","check":"<blob aad 'check'>","cases":"<blob aad 'index'>"});`,
    where `cases` decrypts to `[{"file":"case_01","case":"<id>","values":{param:{patient_right,patient_left}}}, ...]`;
  - **deletes and rewrites `site/data/`** on every run (no stale files from an earlier salt);
  - uses a ProcessPool over cases; a failed case is printed and skipped. The exit code is non-zero if any
    case failed;
  - finally re-decrypts `index.js` with the derived key as a self-check.

- [ ] **Step 1: Failing tests:**
  - unit: `test_case_file_names_sorted` (ids `['3','1','2']` → `case_01` = `'1'`);
  - unit: `test_image_side_to_patient_side`;
  - unit: `test_index_js_format` (round trip of `index.js` text through `decrypt`);
  - unit: `test_data_dir_is_rewritten` (a stale `case_99.js` is gone after a run on a tmp dir with a
    monkeypatched `build_payload`);
  - characterization: `test_build_payload_nako_sample` (one real case: every parameter has both patient
    sides; all checks pass; the JSON-serialised size of the payload is < 2.5 MB);
  - characterization: a case with a failed side. The case is found at test time (the first `eval.xlsx` row
    whose `AT_murphy_headline` is NaN, overridable with `MORPH_NAKO_FAILED_SIDE_CASE`), else skip. That side has `value: null`
    and an `error`, and no `points`.
- [ ] **Step 2:** Run; expect FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Then the full export with a throwaway password into the scratchpad:
  ```
  NAKO_VIEWER_PASSWORD=test-only PY scripts/export_nako_viewer.py --out <scratchpad>/viewer_test
  ```
  - Expected: 60/60 cases written, exit 0, and `du -sh <scratchpad>/viewer_test/site/data` ≤ ~90 MB.
  - Report any case that fails a check; do not loosen a tolerance to make it pass.
- [ ] **Step 5:** Commit `feat(viewer): NaKo viewer export with value cross-checks and encrypted site`.

### Task 6: Viewer core (pure JS) + Node tests

**Files:**
- Create: `viewer/core.js`. It is a classic script: attach to `globalThis.NakoCore`, and also set
  `module.exports` when `module` is defined, so Node can `require` it.
- Create: `viewer/tests/core.test.js` and `viewer/tests/fixture.js`, the latter generated by
  `scripts/viewer_export/make_js_fixture.py`, a tiny script using Task 4's crypto with password
  `fixture`, 1000 iterations and a 2-triangle mesh.

**Interfaces:**
- Produces (`NakoCore`):
  ```js
  async deriveKey(password, saltB64, iterations) -> CryptoKey    // WebCrypto PBKDF2 -> AES-GCM 256, non-extractable
  async decryptJson(key, blobB64, aad) -> object                  // throws WrongPasswordError on tag failure
  class WrongPasswordError extends Error {}
  decodeMesh(enc) -> {positions: Float32Array, indices: Uint32Array}
  angleDeg(u, v) -> number
  projectOntoPlane(p, planePoint, normal) -> [x,y,z]
  arcPoints(center, from, to, radius, n=32) -> [[x,y,z], ...]     // arc in the plane of from/to
  ```

- [ ] **Step 1: Failing tests** (`node --test viewer/tests`):
  - Decrypt the Python fixture with password `fixture`. It returns the known JSON, and its mesh decodes
    to the fixture's vertices within `scale/2`.
  - A wrong password rejects with `WrongPasswordError`.
  - A wrong AAD rejects with `WrongPasswordError`.
  - `angleDeg([1,0,0],[0,1,0]) === 90`.
  - `projectOntoPlane` removes the normal component.
  - `arcPoints` endpoints lie along `from` and `to` at `radius`.
- [ ] **Step 2:** Run `node --test viewer/tests`; expect FAIL.
- [ ] **Step 3:** Implement `core.js` (WebCrypto `crypto.subtle`, available in Node 22 and in browsers
  on `https` and `file://`).
- [ ] **Step 4:** Run; expect PASS. Also `PY -m pytest tests/unit/test_viewer_export.py` still passes.
- [ ] **Step 5:** Commit `feat(viewer): decryption and geometry core with Node tests`.

### Task 7: Viewer UI

**Files:**
- Create: `viewer/index.html`, `viewer/viewer.js`, `viewer/style.css`.
- Create: `viewer/vendor/three.min.js` and `viewer/vendor/OrbitControls.js`, downloaded from
  `https://cdn.jsdelivr.net/npm/three@0.147.0/build/three.min.js` and
  `…/three@0.147.0/examples/js/controls/OrbitControls.js`.
- Create: `viewer/vendor/README.md` (source URLs, version, sha256 of both files, MIT licence notice).
- Test: `tests/viewer/test_viewer_smoke.py` (Playwright, headless Chromium), plus a test-only export of
  one case.

**Interfaces:**
- Consumes:
  - `NakoCore` (Task 6);
  - the payload schema and `window.NAKO_VIEWER.register/index` (Task 5). `viewer.js` defines
    `window.NAKO_VIEWER` **before** the data scripts load: `index.html` loads `vendor/*`, `core.js`,
    `viewer.js`, then `data/index.js`;
  - case files are added on demand as `<script src="data/case_NN.js">`.
- Layout as in the spec sketch:
  - a password screen first;
  - then: case picker with ◀ ▶, side filter (both / patient R / patient L), one checkbox per parameter
    showing its values per side (`—` when not measured), bone toggles (femur, acetabulum, cartilage),
    an opacity slider, view presets (anterior, superior, lateral R, lateral L, reset), an orientation
    marker with R/L/A/P/S/I, and an explanation panel;
  - a hover tooltip naming the landmark.
- Per-parameter drawing (physical points from the payload):
  - **CCD**:
    - spheres: head centre, neck centre, shaft low, shaft high;
    - lines: neck axis (head→neck, extended), shaft axis (low→high, extended);
    - an arc at the intersection region, built with `arcPoints` between the two directions placed at the
      head centre, plus a value label.
  - **Torsion**:
    - the axial plane through the mean head-centre height (normal = `frame.index_axes.z`);
    - the head line (or, when `reference == 'x_axis'`, a line along `index_axes.x` labelled
      "fallback: image x-axis");
    - the neck axis head→neck base, projected onto the plane, with the signed value.
  - **AAV**:
    - the axial plane at the slice (through the rim points);
    - head line, rim line p2→p1, the perpendicular to the head line through p1, and the arc.
  - **CE**:
    - the coronal plane through each head centre (normal `index_axes.y`);
    - the head centre, the reference ray to `reference_tip`, the ray to `lateral_edge`, the arc;
    - `band_top` as a short dashed horizontal line;
    - explanation text: the edge is located in the projection only.
  - **Offset**:
    - the coronal plane;
    - the shaft axis projected onto it and extended;
    - the perpendicular from the projected head centre to it, with a mm label.
- With any overlay on, bones are semi-transparent (opacity 0.35, slider overrides) and depth-write is
  off, so landmarks show through.
- Explanation texts (exact copy, English, one per parameter) are written into `viewer.js` as a
  constant `EXPLANATIONS`. Each describes the construction as built in Tasks 1–3, in two sentences,
  for a radiologist reader.

- [ ] **Step 1: Failing smoke test** `tests/viewer/test_viewer_smoke.py`. Skip if the NaKo data or
  Playwright Chromium is absent. It builds a site for two cases into `tmp_path` with password `smoke`
  (`--cases <first> <failed-side case>`, both found at test time), then for both `file://…/index.html`
  and a `http.server` URL:
  - Wrong password → the text "Wrong password" is visible, and the form is still usable.
  - Right password → the canvas renders: a screenshot is not uniform, i.e. pixel std > 0.
  - The case picker lists 2 cases.
  - Toggling each of the 5 parameters raises no console errors (collect `page.on('console')` errors and
    assert the list is empty). The parameter panel text includes each value as in the payload, to one
    decimal place.
  - For the case with a failed side, the panel shows `—` for that side.
  - Nothing is written to `localStorage` (`page.evaluate("localStorage.length") == 0`).
- [ ] **Step 2:** Run `PY -m pytest tests/viewer -v`; expect FAIL.
- [ ] **Step 3:** Implement the UI.
- [ ] **Step 4:** Run the smoke test; expect PASS. Then open the Task 5 scratchpad site in Chrome and
  take screenshots of one case with each parameter on (Playwright script, saved to the scratchpad) for
  the final report.
- [ ] **Step 5:** Commit `feat(viewer): three.js NaKo landmark viewer UI`.

### Task 8: Documentation and the real export

**Files:**
- Create: `viewer/README.md`, covering:
  - what it is;
  - how to export:
    ```
    NAKO_VIEWER_PASSWORD=… PY scripts/export_nako_viewer.py
    ```
  - how to open locally;
  - how to ship the zip (`cd OUT && zip -r nako_viewer.zip site`);
  - how to publish to an orphan `gh-pages` branch: a worktree of an orphan branch, copy `site/*`,
    `git add -A`, a single commit, `git push --force origin gh-pages`, then enable Pages for
    `gh-pages` / root via `gh api`;
  - the security notes from the spec, verbatim in meaning: public ciphertext, the password holder can
    keep the data, the password's strength, and the NaKo data-use agreement.
- Modify:
  - `CLAUDE.md`: in Hip, one bullet for the `get_*_landmarks` functions and `HipLandmarks` (values
    unchanged, the frame rule); in `scripts/`, one line for `export_nako_viewer.py` pointing to
    `docs/scripts.md`; in Repository layout, one line for `viewer/`.
  - `docs/scripts.md`: section for `export_nako_viewer.py`.
  - `README.md`: a short "NaKo landmark viewer" section linking `viewer/README.md`.
  - `/home/simon/Data/NaKo_sample/CLAUDE.md`: append where the viewer bundle lives.

- [ ] **Step 1:** Write the docs.
- [ ] **Step 2:** Run the final gate: `PY -m pytest -q` and `node --test viewer/tests`, both green.
- [ ] **Step 3:** The real export with the user's password. Ask the user to run it, e.g.
  `! NAKO_VIEWER_PASSWORD=… venv/bin/python …`, or have it prompted; the password must not pass
  through the agent. Output to `/home/simon/Data/NaKo_sample/viewer/`.
- [ ] **Step 4:** Commit `docs(viewer): document the NaKo landmark viewer and its export`.
- [ ] **Step 5:** Report to the user:
  - screenshots;
  - sizes;
  - any check failures;
  - the oddities seen (CE edge band, AAV plot);
  - and ask before pushing `gh-pages` / enabling Pages.
