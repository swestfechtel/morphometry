# NMDID outlier review: code defects found (2026-11-13; group A and #9 fixed 2026-11-16; #7 2026-11-18)

## Status (2026-11-16)

The defects split into three groups by what a fix needs. **Group A — no new parameter — is fixed**
on branch `fix/nmdid-outlier-defects-a`, pinned by `tests/unit/test_nmdid_outlier_defects.py`:

| # | fix | where | who it moves |
|---|---|---|---|
| 1 | CT LT search takes the component that passed the 40–75 mm test; the smaller one only when both pass | `femur.py::_find_trochanter_minor(ct=True)` | CT femoral torsion + CT Murphy QC flags; **MRI unchanged** (`ct=False` keeps the legacy smaller-component rule) |
| 2 (+ speck part of 3) | CT drops components under `C.MURPHY_TROCHANTER_MIN_COMPONENT_VOXELS` (10, the pre-existing isotropic literal, *not* chosen on the review) **before** the two-component test | same | same |
| 8 | `split_ct_image` raises a named `ValueError` for an empty/inverted hip, knee or ankle crop | `image_io.py` | legs that used to die on a raw `IndexError` now fail by name; every non-empty crop unchanged |
| 9 | crossing legs: tibia/fibula components are assigned to the half holding most of them before the split (`geometry.remove_other_halfs_bones`, in `process_nmdid.py::split_legs`); a label absent from the distal reference layer raises `ValueError`. The 2-D largest-component rule was tried and withdrawn — see below | `geometry.py`, `scripts/process_nmdid.py`, `tibia.py` | NMDID tibial torsion of every leg with bone across the split (31% of a random sample); MHA/HKA/tibia length may move |
| 10 | `get_layer_with_largest_diameter` sized on `shape[2]`; an empty mask raises `ValueError` | `tibia.py` | only previously-crashing or empty inputs |
| 11 | a CE side whose edge is not above the head centre (`dot(d_perp, edge) <= 0`, i.e. angle ≥ 90°) is `NaN` with a warning; the other side is still measured | `measurements/hip.py::_center_edge_angle_or_nan` | CE ≥ 90° rows (all modalities) become NaN; `process_nmdid.py`'s `center_edge_not_above_head` flag can no longer fire on new runs — the refused side is listed in that row's `failed` column instead |
| 12 | `find_notch`, `get_layer_with_biggest_convex_area`, `get_side_contour_points` raise `ValueError` on empty input (formerly a raw `IndexError`, or for the convex-area helper the last layer index) | `utils.py` | exception type only; `compute_torsion.py` now writes NaN instead of aborting. Visible in one place: an empty bone label's condylar QC flag reads `<bone>_condylar_landmark_failed:ValueError` (was `:IndexError`, e.g. Augsburg `PA000120` tibia) — don't pool `qc_flags` strings across it |

**Why #9's largest-component fix was withdrawn (2026-11-16).** It moved the CT golden
`tibial_torsion_ct_left` 66.84° → 71.33°. On the fixture (case-105094) the legs **cross at the
ankle**: on the left half's reference layer (absolute z 460) the tibia label has two pieces, 1171
voxels of the left leg's own tibia (3-D component spanning x 108–269) and 3157 voxels of the *right*
leg's (x 193–444); the fibula likewise, 158 own vs 722 other. The legacy centroid averages both legs;
the largest component measures the other leg outright — one wrong value swapped for a more
confidently wrong one. It would fix a small fragment (188320 L) and break every crossed leg where
the intruder is bigger (151348, 175037 L, 145316 L belong to this class). The real fix needs this
leg's **own** 3-D bone identity, and the layer choice (`get_layer_with_largest_diameter`) is driven
by the intruder too. The golden fixture's bare-library `tibial_torsion_ct_left` is therefore a
two-leg mixture — **do not quote it as a reference value**.

**#9 fixed by 3-D identity (2026-11-16, same day).** `geometry.remove_other_halfs_bones`, called by
`process_nmdid.py::split_legs` *before* the split, assigns every 3-D (6-connected) tibia and fibula
component of the whole volume to the half holding the majority of its voxels and removes it from the
other half — except a half's own largest component of that label, so two bones in contact (one
component) are left as before. No threshold; legs that do not cross are bit-identical. The library's
`get_distal_reference_line` is unchanged (it averages every voxel of the label again); the fix is in
what the half contains. Femur and other labels are not processed (not measured).

Probe through the production path (`load_case` + `split_legs` + `split_ct_image` +
`calculate_tibial_torsion`, with and without the step), voxels removed from the left/right half:

| case | removed L / R | left leg | right leg |
|---|---|---|---|
| 105094 (golden fixture) | 58031 / 3715 | 65.58 → **47.92** | 44.77 (same) |
| 188320 | 1031 / 0 | −79.13 → **38.07** | −74.42 (same) |
| 151348 | 0 / 50998 | ValueError (same) | 88.19 → **30.15** |
| 175037 | 21002 / 0 | 88.37 → **23.97** | ValueError (same) |
| 145316 | 18294 / 11493 | 70.34 → 63.66 | ValueError (same) |
| 106371 | 29041 / 0 | −84.85 → 69.77 | 71.77 (same) |
| 189047, 164164, 138142 | 0 / 0 | bit-identical | bit-identical |

On **16 random control cases** (usable, not reviewed, not in the annotation sets, not named in the
repo; seed 99): **11 have nothing removed and are bit-identical on both legs**; 5 have voxels removed,
all on one side: 143237 R (77062 voxels; ValueError before and after), 182153 R (11620; ValueError
both), 146537 R (376; 22.87 → 24.19), **189052 R (10799; 45.33 → 66.68)** and **118355 R (3363;
72.94 → 87.81)**. The last two look *worse* and were checked: in both, the removed voxels are a sliver
of the **left** leg's tibia crossing the midline (189052: x 256–278, the right tibia at x 365–474,
~66 mm away; 118355: x 256–271 vs 310–380) — they cannot be the right leg's bone. So the new values
are the right legs' own bones read for the first time, and what is extreme about them is some other
defect (#7's knee crop is the leading suspect, unverified). **Not quoted as validation:** this shows
the step removes only other legs' bone; it does not show the own-leg values are right.

**Blast radius:** 5 of 16 random controls (31%) have tibia/fibula voxels across the split — consistent
with `tibia:at_split` firing on 10% of clean legs — so this moves a large share of NMDID tibial
torsions. **Do not pool NMDID tibial torsion rows across this change.** The mechanical-axis deviation
and HKA angle (which read tibia/fibula through the same halves) can move too; the tibia length can.
New CT golden `tibial_torsion_ct_left_own_bones` = 48.03 pins the fixture's own-leg value;
`tibial_torsion_ct_left` (66.84, bare library path) is kept as the mixture's regression anchor.

**#10 keeps the old array length where it was valid** (`max(shape[0], shape[2])`): `np.argsort`
is not stable, so with tied maximum diameters the chosen layer depends on the array length (the
navigator review measured ties resolving differently in ~half of random trials at a changed length).

**A risk of #1 to check in the next NMDID run before quoting it** (navigator review, not proven):
a slice holding the head disc (small, implausible) and a shaft + trochanter component (large,
plausible) used to select the head, whose superior layer then tripped the 10 mm
`MURPHY_NECK_BASE_MIN_HEAD_DISTANCE_MM` guard (a NaN). It now selects the large component, and its top
becomes the Murphy level — a plausible-looking number where there used to be a failure. Review the
legs whose femoral torsion went from NaN to a value.

The MRI side of #1/#2 is **deliberately not changed**: the review's evidence is CT-only, and the
same rule on Augsburg/NaKo would need its own blast-radius measurement.

**Held-out annotation for group B (set up 2026-11-16):** 40 random usable cases (80 legs), split into
set A (choose) and set B (quote), excluding the 84 reviewed cases, are being annotated by the user
with five points per leg (three on the lesser trochanter, two on the posterior tibial plateau). The
draw, protocol and Slicer helper are in [`nmdid_annotation/`](nmdid_annotation/README.md).

**Group B on the held-out annotation (2026-11-17/18; [`nmdid_annotation/results.md`](nmdid_annotation/results.md)).**
**#7 shipped:** the knee crop ends at `max(fibula top, tibia top + C.CT_KNEE_CROP_BELOW_TIBIA_TOP_MM)`
(15 mm, chosen on set A from a 0–60 mm grid; the review's ~20 mm was *worse* there). Quoted on set B
it is roughly **neutral** (median 1.98° → 2.04°, p90 9.18° → 8.33°, legs > 10° 4 → 4, one failure
rescued, one already-unusable leg worse) — no harm, not a demonstrated improvement; 14 of 39 legs
move, so **do not pool** NMDID tibial torsion / MAD / HKA rows across it. No golden moved (the
fixture's fibula top is already deep enough). **#4 and #6 left unchanged:** on set A the search
found every base, so neither bound bit; set B (quote only) shows 5 of 37 Murphy failures, only one
with its LT under 40 mm. They need a sample drawn from failing legs of the next run.

**Still open:** group B — #4 the 40 mm lower bound, #6 a fixed-mm hip crop (and with it the rest of
#3), #13/#14 `clean_leg`; and group C — #5, the femur-aligned frame for the Murphy search.
**Do not pool** NMDID CT femoral torsion or CE rows across the group-A fixes, nor tibial torsion,
tibia length, MAD or HKA rows across #9 / #7.

**The re-run at `69272ce` (2026-11-20; `results/nmdid_69272ce/`, code = `8b6b4be` + two sbatch-only
commits).** It carries group A, #9 and #7. A first attempt (`40e3092`, partition moved to `c23ms`
and `--mem=80G` dropped) wrote no rows: the c23ms default (~2.5 GB/core, 40 GB per 16-worker task)
is below what a worker needs (one case measured at 5.0 GB peak RSS, 61 s, locally), so workers were
OOM-killed and every task hit its 4 h limit. The run at `69272ce` requests 6 GB per CPU. Paired
against `nmdid_d0f233f`, same 2948 rows (1474 cases × 2 legs):

| measurement | values old → new | NaN → value | value → NaN | moved | moved > 5 | median \|move\| |
|---|---|---|---|---|---|---|
| femoral torsion | 2515 → 2492 | 32 | 55 | 822 | 25 | 1.23° |
| tibial torsion | 2691 → 2711 | 22 | 2 | 863 | 415 | 4.41° |
| tibia length | 2876 → 2876 | 0 | 0 | 155 | 138 | 25.8 mm |
| MAD | 2707 → 2718 | 11 | 0 | 910 | 162 | 1.70 mm |
| HKA | 2707 → 2718 | 11 | 0 | 910 | 76 | 0.51° |
| CE | 2850 → 2838 | 0 | 12 | 0 | 0 | — |
| CCD, CCD projected, femur length, femoral offset, acetabular version | identical | | | 0 | | |

- **Untouched measurements are bit-identical**, as the fixes predict (none of them reads those paths).
- **CE:** the 12 lost values are exactly the 12 legs that carried `center_edge_not_above_head` at
  `d0f233f` (#11; the flag now cannot fire). CE sd 11.2° → 9.1°, median unchanged.
- **Tibia length moves on 155 legs, all of which carried `tibia:at_split` at `d0f233f`** (of 595
  such legs; 150 get shorter, median −25.8 mm, extreme 683 → 348 mm): this is #9 removing the other
  leg's tibia, which had stretched the length. Implausible lengths (< 250 or > 500 mm) 125 → 119.
  #9's blast-radius note above anticipated this ("the tibia length can"); it is now measured.
- **Tibial torsion / condylar QC:** `tibial_condylar_line_short` 305 → 178,
  `tibial_condylar_landmark_failed` 38 → 6, `tibia:at_split` 595 → 357. Within-case agreement
  improves but stays poor: median |L − R| 7.25° → 6.20°, L/R correlation 0.06 → 0.17 (n ≈ 1300
  cases). The sd barely moves (24.8° → 24.5°), so **still do not quote NMDID tibial torsion as
  validation**. HKA median |L − R| 3.01° → 2.73°, MAD 11.7 → 10.7 mm.
- **Femoral torsion (#1/#2): net −23 values.** Of the 55 lost, 25 now fail `base_at_head_level`,
  23 `trochanter_implausible`, 5 `shaft_not_found`, 2 `trochanter_no_components`; their old values
  were spread wide (sd 31.5°, −73° to 83°; 32 of 55 inside −10…45°, against 89% of the cohort). Of
  the **32 rescued** (the navigator's #1 risk above), 22 fall inside −10…45° (69%), 3 above 45°,
  2 below −45°, and 14 still carry a Murphy flag. Neither group is shown right or wrong without
  annotation. 25 kept values move by > 5°, among them four fold-seam jumps near ±90°
  (154351 L 75.7 → −62.7, 169793 R −78.5 → 37.9) and three large corrections
  (162068 L 46.1 → 0.3, 191707 R −58.3 → −11.6, 174045 R −42.3 → −4.4). Median |L − R|
  10.5° → 9.9°. `murphy_landmark_failed` 337 → 370 legs; at `69272ce` the reasons are
  `trochanter_implausible` 172, `base_at_head_level` 96, `trochanter_no_components` 68,
  `shaft_not_found` 24. 456 legs have no femoral torsion.
- **The failing pool for #4/#6 now exists:** the 360 legs with a `murphy_landmark_failed` reason at
  `69272ce` are the population to draw the held-out choose/quote sample from (excluding the reviewed
  cases and annotation sets A/B).

Numbers from a scratchpad comparison of the two runs' shards (not a committed script); the shards
themselves are the reproducible record.

After the NMDID re-run at `6cec5b1` (`results/nmdid_6cec5b1/`, superseded by `nmdid_d0f233f`, same
values), four subagents reviewed 84 outlier cases visually and re-ran their landmarks exactly as
`scripts/process_nmdid.py` prepares the legs. The data-side causes (field of view, pose, crossed legs,
dislocations, mislabelled arms) are now **flagged** — see
[`qc_gates.md`](qc_gates.md#nmdid-extent-and-plausibility-flags-2026-11-13). The **code defects** below
are **not fixed**. Each was re-read in the code at `d0f233f`; line numbers are as of that commit.

**Fixing any of them moves measured values**, so each fix needs a golden re-capture
([`golden_recaptures.md`](golden_recaptures.md)), a new NMDID run, and a do-not-pool note.
Thresholds the reviewers suggested (lesser-trochanter bound ~30 mm, tilt 20°, head radius 15–40 mm)
were **read off the reviewed cases** — do not ship them without choosing them on held-out data
(CLAUDE.md, "a parameter is never chosen against the data it will then be quoted against").

The review's scripts, renders and per-case tables were in this session's scratchpad on the cluster and
are not in the repo. Case ids below are enough to reproduce: `scripts/process_nmdid.py`'s `load_case` +
`split_legs` + `split_ct_image` give exactly the production legs.

## Femoral torsion (CT Murphy): the lesser-trochanter search, `morphometry/femur.py`

The most important group: on a 44-leg sample of `murphy_landmark_failed` legs, most masks are sound
and the search misses. `base_at_head_level` failures are almost all search defects (8 of 10 sound);
`shaft_not_found` is mostly a consequence of an earlier miss; `trochanter_implausible` is mixed;
`trochanter_no_components` and `ValueError` are mostly correct refusals (bad mask, FOV, missing femur).
Cohort counts at `6cec5b1`: trochanter_implausible 143, base_at_head_level 132, shaft_not_found 33,
trochanter_no_components 19, ValueError 10; CT femoral torsion is NaN on 433 of 2948 legs.

1. **Smaller component taken (line ~815):** `smaller_component = min(connected_components, ...)`
   is chosen even when the plausible candidate is the larger one. In 9 of 10 traced legs the
   "trochanter" was a 1–84-voxel speck 15–24 mm from the head. Cases: 125709 R, 131956 L, 111791 L,
   130790 R, 161675 L.
2. **Speck guard is MRI-only (line ~787):** components under 10 voxels are skipped only when
   `isotropic=True`; CT passes `False`, so 1-voxel specks count.
3. **Exactly two components required (line ~784):** `len(connected_components) == 2`. The hip crop is
   30% of the visible femur (`_ct_proximal_landmarks`, around line 1490), so on a full femur it pulls the
   distal shaft into the medial sagittal slices and the true lesser-trochanter slices read as three
   components (head + LT at 42–54 mm + shaft) and are skipped. Cases: 111791 L, 130790 R, 161675 L,
   181824 R.
4. **Lower distance bound 40 mm (line ~772):** `75 > distance_world > 40`; on four sound legs the LT
   sits at 36.0–39.8 mm (125709 L, 139552 R, 131956 L). The fix is not "30" — choose it on held-out data.
5. **Pose:** the sagittal-slice scan assumes neutral hip ab/adduction and flexion; on the frequent
   abducted / adducted / flexed post-mortem legs it cuts the neck obliquely (105669, 139618, 160816 L,
   176386 R, 181483 L). After a miss the selected slice is lateral and the shaft search only steps
   further lateral, giving `shaft_not_found`. The structural fix is a femur-aligned frame (rotate
   coordinates so the shaft is vertical — consistent with "rotate coordinates, not the image").
6. **Crop as a fraction of the visible femur:** on a truncated femur (150555) the 30% crop is ~54 mm
   and ends above the LT; on a full femur it is too long (defect 3). A fixed-mm crop below the head
   addresses both.

A what-if with 2 + 3 + a lower bound gave bases 29–48 mm below the head on 9 sound legs (mask-only,
not visually confirmed); 139618 R and 181483 L still failed.

## Tibial torsion

7. **Knee crop ends at the fibula top (`morphometry/image_io.py:552`, `split_ct_image`):**
   `knee_end = min z of fibula`. At 3 mm slices this leaves 2–6 tibia slices in the outliers
   (median 3) against 4–9 in controls (median 6); the reference layer is a partial plateau or the
   eminence, the notch search fails, and the line is short or random. Behind 9 of 16 sampled
   |TT| > 70° legs (106172 R, 106371, 122783 R, 138142 R, 164164 R, 188320 R, 189047 L) and several
   failures (122783 L, 141066 L, 188197 R, 145316 R). These are the legs `tibial_condylar_line_short`
   catches. Suggested: end at max(fibula top, tibia top + ~20 mm). **Fixed 2026-11-18 at 15 mm**,
   chosen on held-out set A, where ~20 mm was worse; see the group-B paragraph above.
8. **Inverted knee crop:** when a mislabelled fibula (arm bone) sits above the patella,
   `knee_end < knee_start` and the crop is empty/inverted, failing later with a raw IndexError
   (140223, 149024 R). Raise a named `ValueError` when the crop end is not below its start.
9. **Ankle centroids over all components (`morphometry/tibia.py:52-63`, `get_distal_reference_line`):**
   the tibia and fibula centroids average every voxel of the label on the slice, including the other
   leg's fragments. 188320 L: −79.1° → 37.9° using largest components only. Also legs crossing at the
   ankle (151348, 175037 L, 145316 L). A fibula area of 0 gives a NaN centroid.
10. **Array sized on the wrong axis (`morphometry/tibia.py:22`):** `np.zeros(segmentation_mask.shape[0])`
    for a loop over `shape[2]`; on an empty tibia the layer comes out as 255 and line 58 raises
    IndexError.

## Center-edge angle, `morphometry/measurements/hip.py`

11. **Edge below the head accepted (`_lateral_acetabular_edge_point`, line ~881; angle at ~1006/1012):**
    the band only bounds the search from above, so an edge at or below the head centre is accepted,
    and `calculate_angle_between_vectors` is unsigned (arccos), so an uncovered head reads as a large
    angle (dislocations 112453 R, 131186 R, 148766 R, 151561 L, 151687 L: CE 108–165°). Now flagged by
    `center_edge_not_above_head`; the measurement should refuse instead. Separately, the edge rule
    (most inferior voxel of the most lateral column) lands only ~10 mm above the centre on some sound
    hips (107488 R, CE 73°).

## Error handling

12. **Raw IndexError / ValueError on empty sections (`morphometry/utils.py:167`, `:327`, `:367`).**
    `process_nmdid.py` catches IndexError, but `morphometry/docker/compute_torsion.py` catches only
    `(RuntimeError, AssertionError, ValueError)`, so an IndexError there could abort the torsion
    container instead of writing one NaN. **Inferred from the code, not reproduced.**

## Script-side (not library)

13. **`clean_leg` keeps arms that reach below the pelvis top** (`scripts/process_nmdid.py`): it drops
    only components lying *entirely* above the pelvis, so an arm beside the thigh survives labelled
    femur/tibia (131874 L, 172742, 174848 — on 174848 L the head fit lands on the humerus, r = 129 mm).
14. **Femur specks under 10% of the bone are kept** (the `qc_flags` 10% speck rule only governs the
    `pieces` flag): a femur sliver at the split column seeds the CT head sphere fit (124799 L r = 80 mm,
    124837 L r = 214 km, 151446 L). Now flagged by `femoral_head_radius_implausible`; `clean_leg` could
    drop them.

## Input defect: misplaced lower-extremity series (2026-11-30)

Not a library defect — the NMDID **build** (`workspace_simon/nmdid/build_nifti_dataset.py`) stitched
the torso and lower-extremity series by DICOM header position, but the two series carry different
FrameOfReferenceUIDs (1470 of 1471 surveyed cases), and in ~4% of cases the scanner's z origin moved
between stations: the legs sit hundreds of mm too high, on top of the torso (case-172742: −520 mm,
case-174848: −572 mm, up to ~−1160 mm). Found from the outliers 172742 / 174848 (the clean_leg R13
cases, femur ~100–150k voxels each — the "second femur" was the other station's legs).

Full-cohort survey (bone-mask registration of the two series, 1475 cases; scripts, table, contact
sheets in `workspace_simon/nmdid/seam_survey/`, local copy `results/stitching/`): 1362 cases match
within 3 mm of the header placement (median Dice 0.81). Of 80 with a shift > 10 mm, visual review
gave **41 clean re-stitches** (later 40: see 102902 below), 18 contorted bodies that the user then reviewed (9 stitched right —
several with fractured, mangled or flexed legs that need their own verdict — and 9 failed), 6 with no
credible match, 14 small shifts that are matcher noise (header right), 1 broken
image (186684). 35 of the 41 were flagged `redundant` by the build and so `review` in
`cohort_status.csv` — **which `process_nmdid.py` keeps** — and 5 (138124, 131874, 171975, 168286,
187122) were flagged nothing and built as `usable`. Correction (same day): a sixth, 102902, was first
listed here — its survey shift came from a second 80-slice reconstruction in the series folder that the
build never reads; its built volume was right. The 49 cases with a reviewed shift were rebuilt into
`workspace_simon/nmdid/nifti_restitched/` and await re-segmentation.

**Do not pool, and do not quote, NMDID rows of these cases from any run up to and including
`69272ce`:** every measurement on them was taken on a volume with a second pair of legs on the torso.
Until they are rebuilt (the build now has a seam-registration step; reviewed decisions in
`workspace_simon/nmdid/seam_overrides.csv`) and re-segmented, exclude every case the build flagged
`redundant`, plus the five above, from NMDID figures. Dice does not separate right from wrong
matches, so no measured shift is used without a visual check.

**Re-segmented and re-measured (2026-12-07).** The 49 rebuilt volumes were segmented with the cohort
run's model and settings (Dataset045_LegCT, ResEnc-L, folds 0–4, `checkpoint_best`; cluster job
6217488, `~/Batchscripts/predict_nmdid_restitched.sh` → `workspace_simon/nmdid/segmentations_restitched/`;
`segmentations/` untouched) and measured with **the `69272ce` code** in a detached worktree (job
6319400, `~/Batchscripts/nmdid_morph_restitched.sh` → `results/nmdid_69272ce_restitched/`), so the
new rows are drop-in replacements for the stale ones. The cluster checkout itself was already on
`main`, which lacks the group-A / #9 / #7 fixes, and was deliberately not used.

- **Segmentation check** (femur top within the hip's z-range, tibia top 0–150 mm into the femur, on the
  two largest 3-D components; the same check passes on 12 random usable reference cases): 46 of 49
  pass. **144968** — not in the user's review list — is a segmentation failure: both femoral shafts
  are largely labelled tibia (stitch itself correct). **128873** (extreme pose; one femur largely
  tibia) and **186189** fail, consistent with the user's flexed/mangled notes. Arms labelled as
  femur/tibia above the hip occur in 28 of 49 (4 of 12 in the reference sample — model behaviour,
  defect #13, more frequent in these bodies).
- **Recovered measurements** (98 legs, stale → rebuilt): femoral torsion 13 → 70 valid, tibial
  torsion / MAD / HKA 33 → 86, CE 54 → 95, acetabular version 42 → 78, tibia length 69 → 97. On the
  82 legs without a review note the medians sit with the rest of the cohort (femoral torsion 21.7°
  vs 22.4°, CCD 143.1° vs 143.5°, femur length 458 vs 446 mm, CE 31.3° vs 28.9°) but every spread
  is wider and femoral torsion succeeds less often (75.6% vs 87.9%): these are the contorted bodies
  the build had flagged `redundant`. Do not read the rebuilt subgroup as a validation of anything.
- **Corrected table:** `results/nmdid_69272ce/morphometry_seam_corrected.csv` (gitignored; the
  original shards are untouched) = the `69272ce` rows minus the 49 rebuilt and 16 excluded cases,
  plus the 49 rebuilt cases' new rows; 1458 cases, 2916 rows. Column `seam` (`header` /
  `header_reviewed` / `rebuilt`) and `review_note` (the user's anatomy verdicts — 101742 fractured,
  128873 / 147511 flexed, 174363 / 186189 / 198802 mangled, 199307 fractured — plus 144968's
  segmentation failure). The 16 `exclude` cases have no row: their legs cannot be placed. Whether
  the noted cases enter NMDID figures is the user's decision, not yet taken; quote figures from this
  table only with that filter stated.
