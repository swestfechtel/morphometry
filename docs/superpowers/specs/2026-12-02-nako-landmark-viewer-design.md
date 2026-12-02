# NaKo landmark viewer — design

Status: draft 2026-12-02, awaiting approval. Hosting decided by the user: GitHub Pages with encrypted case data (option 2).

## Intent and the why

The NaKo reference readers (MH, TH) are re-reading part of the 60-case verification sample
(`NaKo_sample/tables/reader_discrepancy_review.xlsx`) and will re-measure offset. They should
**understand how the model measures each parameter**: which landmarks it finds, which lines and
planes it builds, and between what the angle or distance is taken. The tool is an interactive 3-D viewer:
- the segmentation is rendered as a volume (bone surfaces) that can be rotated, zoomed and panned;
- the model's landmarks and reference lines are drawn inside it, and can be switched on and off per parameter.

The tool is for explanation, not reader comparison. It shows the model's construction and value, not
the readers' values.

It ships as a lightweight standalone package to the readers, preferably with no server. Later it will be
folded into a project website for the repository.

## Goals

- Cover the 60 NaKo verification cases. Show the five parameters the readers work with:
  - CCD (3-D);
  - femoral torsion against the inter-head line (`AT_murphy_headline`);
  - acetabular anteversion (AAV);
  - centre-edge angle (CE);
  - femoral offset (projected).
- **What is drawn is what was measured.** Landmarks come from the same code path that produces
  `tables/eval.xlsx`. For every case and side, the export recomputes each value from the exported
  landmarks and asserts:
  - it equals a fresh, unrounded `calculate_*` call made in the export (tolerance 1e-6), or that both
    are NaN;
  - it agrees with `eval.xlsx`, which is rounded to 0.1, within ±0.05, to show it is the same run.
  - (My call, from the builder check. `eval.xlsx` is not regenerated: other analyses read it, and
    `process_nako.py` rewrites the plots.) A failed
  measurement is shown as "not measured", with no landmarks.
- Per parameter, the viewer shows:
  - its landmarks as labelled spheres;
  - its lines and axes;
  - where the measurement is taken in a plane, that plane (semi-transparent), plus the projected points
    and lines when the value is computed after a projection;
  - the angle as an arc, or the distance as a dimension line, with the value;
  - one or two sentences of plain-language explanation of the construction.
- Sides are labelled by **patient side** (image-left = patient right), as in the tables.
- Hosting:
  - Published as a **GitHub Pages site of the public repo `swestfechtel/morphometry`**, with the
    **case data encrypted** and unlocked in the browser by a password the user gives the readers out of
    band (decided by the user, 2026-12-02).
  - The same build must also open from a local folder by double-clicking `index.html` (`file://`), as a
    fallback.
  - No server code, and no third-party network access at runtime.

## Non-goals

- The alpha angle (unused at present), and the MR images. Masks only: this keeps the package small, and
  no participant MR data leaves the institute.
- Showing the readers' values, editing landmarks, or the readers measuring inside the tool.
- Other cohorts (Augsburg, NMDID CT) and the project website. The data format and viewer should not
  block them, but they are not built now.

## Anti-goals

- **Changing any measurement.** The landmark exposure below must be bit-identical: all goldens
  unchanged, and the export's equality check against `eval.xlsx` passes. Oddities the viewer reveals are
  reported to the user, not fixed in this project. One is already known: CE's lateral edge is the most
  inferior voxel of the most lateral acetabulum column, and the band is not bounded below the head
  centre, unlike what the docstring says.
- A second, re-implemented copy of the landmark logic that could drift from the measured values.

## Constraints

- Masks are 1 mm isotropic, LPI after `transform_coordinate_system()` + `remove_outliers()`, with
  labels femur=1, cartilage=2, acetabulum=3. There are 60 files, 7.8 MB in total.
- Must run from `main`, which has the 3-D CCD. Work happens on branch `feat/nako-landmark-viewer` in the
  worktree `../morphometry-viewer`.
- **Unencrypted NaKo data never leaves the machine.** Not in the repo, not on Pages. Only code is
  committed to `main`. The export writes the unencrypted working bundle to `NaKo_sample/viewer/`, and
  the publishable copy, with encrypted data only, to a separate directory.
- **Whether publishing encrypted NaKo-derived data is allowed under the NaKo data-use agreement is the
  user's to check (not settled here).** What the encryption does and does not protect:
  - the ciphertext is public, and stays public wherever it was copied;
  - anyone holding the password can decrypt and keep the data;
  - security rests entirely on the password's strength and on it not being passed on.
- Landmark frames currently differ per function:
  - CCD's right side is in the mirrored-half frame;
  - head-line torsion is in the parent frame;
  - AAV, CE and offset are in the half frames, with AAV/CE as 2-D or y-zeroed points.
  The export converts everything to **physical mm** through the image affine
  (`transform_index_to_physical_point` of the half the index belongs to), so meshes and landmarks share
  one frame.

## Approaches considered

1. **Static page with exported data (picked by the user).** A Python export writes per-case meshes and
   landmark data. A three.js single-page viewer renders them. It suits shipping without a server and can
   later live in the website.
2. PyVista `export_html` per case. Quick, and reuses the CCD/offset overlays. Rejected: clumsy per-parameter
   toggles, large files, explanations outside the page, nothing reusable for the website, and three
   parameters have only 2-D matplotlib overlays.
3. A hosted Python app (trame/Dash). Rejected: needs a maintained server and reader access, against
   "no server", for 60 fixed cases.

## Design

### Landmark exposure in the library (my call)

No function on `main` exposes hip landmarks; they are locals, and only the torsion functions have
`get_*_landmarks`. Following that existing pattern, each of the five measurements is split into:
- a public **landmark function** that returns a small dict of named points (index coordinates plus the
  frame they are in), together with the scalars the value is computed from (radius, etc.);
- the existing `calculate_*`, which calls it and computes the value from the dict.

`calculate_*` signatures and return values stay unchanged. Proof of bit-identity: the full golden suite,
plus the export's equality check on all 120 halves. The alternative was to re-derive the landmarks in the
export script from the public helpers. That was rejected because it is the drifting copy the anti-goal
forbids, and the agent's survey shows how easy it is to get wrong: mirrored vs reflected halves, which
frame each side is in, and the AAV right-side point left unshifted.

Per parameter (constructions as on `main`):

- **CCD** (`calculate_ccd`, value [0]):
  - femoral head centre (FHC) and its sphere radius;
  - neck centre (the KMeans centroid of the neck shell);
  - shaft low point (slice 5 above the distal end) and shaft high point (greater-trochanter tip);
  - drawn: neck axis, shaft axis, the 3-D angle between them.
- **Femoral torsion** (`calculate_anteversion_head_line`):
  - both FHCs, both Murphy neck bases, and which reference was used (`head_line` or the `x_axis` fallback);
  - drawn: the inter-head line, each neck axis, the axial plane they are projected into (z ignored), and
    the signed angle.
- **AAV** (`calculate_acetabular_anteversion`):
  - both FHCs;
  - the axial slice index;
  - p1 (posterior rim) and p2 (anterior rim) per side;
  - drawn: the slice plane, the inter-head line, its perpendicular through p1, the rim line p1–p2, the
    angle.
- **CE** (`calculate_center_edge_angle`, `project=True`):
  - FHCs;
  - the lateral edge point per side;
  - the reference ray (perpendicular to the inter-head line in the coronal plane);
  - the height of the upper-margin band;
  - drawn: the coronal plane through the FHC (where the projection lands), the inter-head line projected
    into that plane (added 2026-12-02 at the user's request), the reference ray, FHC→edge,
    the angle. Both 3-D landmark positions and their y-zeroed projections are shown, since the value
    uses the projections.
- **Offset** (`calculate_femoral_offset_projected`):
  - FHC and the shaft axis points;
  - drawn: the coronal projection plane, the projected shaft line, the perpendicular from the FHC, the
    distance in mm.

### Export (`scripts/export_nako_viewer.py`)

- Loads each mask exactly as `scripts/process_nako.py` does, and calls the landmark functions with the
  same arguments.
- Converts the landmarks to physical mm and recomputes and checks the values (see Goals).
- Builds bone surfaces per label with marching cubes on the whole mask in physical mm:
  - femur, acetabulum and cartilage;
  - light smoothing, and decimation to a size budget of roughly ≤ 1.5 MB per case for all meshes together.
  - Smoothing is display-only. It never feeds a landmark.
- Writes one data file per case, `data/case_NN.js` (NN = 01–60, in sorted case order; my call). The
  **NaKo case id appears only inside the encrypted payload**, never in a file name, the page or the
  repo.
  - Each file is a classic script that registers one string: the AES-GCM ciphertext (base64) of that
    case's meshes (quantised vertex and index arrays) plus its landmarks/values JSON. Classic scripts
    load over `file://`, where `fetch` and module imports do not.
  - Also writes `data/index.js`: the encrypted case list (id, values, failure flags), plus a small
    encrypted known-plaintext token used to check the password.
- Encryption (my call, all in the browser's WebCrypto, no library):
  - key = PBKDF2-SHA-256(password, random salt, 600 000 iterations) → AES-256-GCM, with a fresh random
    IV per file;
  - salt and iteration count are stored in `index.js`;
  - the password is read from an environment variable or an interactive prompt, never from a file in
    the repo or from the command line.
- **Packaging (my call, from the builder check):** module scripts are blocked on `file://`. So the export
  inlines vendored three.js, the viewer code and the CSS into **one self-contained `index.html`**.
  Next to it is `data/`. The same folder works on Pages and from a local double-click.
  **Changed during implementation (2026-12-02):** the single inlined `index.html` was dropped. The site is
  `index.html` plus separate classic `<script src>` files (`viewer.js`, `core.js`, `style.css`,
  `vendor/three` r147) and `data/`. Classic scripts, unlike module scripts, load from `file://`, so the
  double-click and Pages behaviour above is kept, and the viewer files stay diffable.
- **Publishing (my call):**
  - the publishable folder is pushed to an **orphan `gh-pages` branch**, force-pushed on every rebuild
    so old ciphertexts do not pile up in its history (anything already fetched stays fetched);
  - Pages is enabled to serve that branch;
  - `main` holds only code;
  - pushing and enabling Pages are done only when the user says so.
- Runs in parallel over cases. A failing case is reported and skipped, never aborting the export.

### Viewer (`viewer/` in the repo: `index.html` template, `viewer.js`, `style.css`, vendored pinned three.js + `OrbitControls`)

- Source is plain JS, with no npm and no CDN. The export's inlining step is the only build.
- On load, a password prompt derives the key and checks it against the token. A wrong password says so
  and nothing is decrypted.
- The key is kept in memory for the session only. It is never put in `localStorage`.
- Cases are decrypted on demand when selected. The case picker shows the NaKo ids, which are only
  visible once unlocked, so readers can match them to their reading lists.

Layout sketch:

```
┌───────────────────────────────────────────────────────────────┐
│ Case [<id>   ▾]  ◀ ▶     Side: [both|patient R|patient L]     │
├──────────────────┬────────────────────────────────────────────┤
│ ☑ CCD   R 131.2° │                                            │
│         L 129.8° │                                            │
│ ☐ Torsion …      │           3-D view (orbit/zoom/pan)        │
│ ☐ AAV …          │                                            │
│ ☐ CE …           │                                            │
│ ☐ Offset …       │                                            │
│ ── Bones ──      │                                            │
│ ☑ femur ☑ acet.  │                                            │
│ ☐ cartilage      │ [reset view] [anterior] [superior] [lat.]  │
│ opacity ──●──    │                                            │
├──────────────────┴────────────────────────────────────────────┤
│ CCD: angle between the neck axis (head centre → neck centre)  │
│ and the shaft axis (…). Hover a point for its name.           │
└───────────────────────────────────────────────────────────────┘
```

- Selecting a parameter shows its overlay and its explanation text; several can be on at once.
- Hovering or clicking a landmark shows its name.
- Bones are semi-transparent when an overlay is on, so landmarks inside the bone stay visible.
- Preset camera views use anatomical directions (anterior, superior, lateral), with an orientation
  marker (R/L/A/P/S/I patient labels).

## Left to the builder

- Mesh smoothing/decimation parameters and the quantisation scheme, within the size budget.
- Colours, sphere sizes, arc rendering, exact wording of the explanation texts (English).
- Names and exact return shape of the landmark functions, within the pattern above.
- Unit tests:
  - encrypt (Python) → decrypt (WebCrypto) round trip, checked with Node or a headless browser;
  - each landmark function's dict reproduces its `calculate_*` value on the NaKo fixture
    (`needs_nako`);
  - pure tests of the export's frame conversion (mirrored/reflected/parent → physical) on synthetic
    affines.
- Documentation: `CLAUDE.md` (scripts + the landmark functions), `docs/scripts.md`, README section, and
  `viewer/README.md` with how to open and ship the zip.
