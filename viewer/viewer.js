/**
 * NaKo landmark viewer UI. It unlocks the encrypted site with a password, loads one case at a
 * time from `data/case_NN.js`, and draws the bone surfaces with the model's landmarks, lines,
 * planes and angles for the five hip parameters.
 *
 * Classic script (it must work from `file://`). It depends on the globals `THREE` (r147),
 * `THREE.OrbitControls` and `NakoCore` (core.js), and it defines `window.NAKO_VIEWER` before the
 * data scripts call it.
 *
 * Every geometric quantity is in RAS millimetres, as exported. Anatomical directions (patient
 * R/A/S) and the image index axes come from each payload's `frame`, never from assumptions, so the
 * views and the orientation marker are correct whatever the convention.
 * The password-derived key lives only in memory. Nothing is written to any browser storage.
 */
(function () {
  'use strict';

  const C = globalThis.NakoCore;
  const T = globalThis.THREE;

  /** The five parameters, in panel order, with their display label, unit and overlay colour. */
  const PARAMS = [
    { key: 'CCD', label: 'CCD angle', unit: '°', color: 0xff9f1c },
    { key: 'torsion', label: 'Femoral torsion', unit: '°', color: 0xe05cf0 },
    { key: 'AAV', label: 'Acetabular anteversion', unit: '°', color: 0x4cd07d },
    { key: 'CE', label: 'Centre-edge angle', unit: '°', color: 0x33c3f0 },
    { key: 'offset', label: 'Femoral offset', unit: ' mm', color: 0xf2e94e },
  ];

  /** Patient sides as named in the payload, with their short labels. */
  const SIDES = { patient_right: 'R', patient_left: 'L' };

  /**
   * Plain-language explanation of each construction, for radiologist readers. Each one describes
   * the model's construction as implemented, in two sentences.
   */
  const EXPLANATIONS = {
    CCD: 'The neck axis runs from the femoral head centre (the centre of a sphere fitted to the head) ' +
      'to the neck centre, the centroid of the femur voxels in a shell between 1 and 1.2 head radii on ' +
      'the distal-lateral side of the head; the shaft axis runs from the femur centroid five slices above ' +
      'the distal end of the femur in the image to the tip of the greater trochanter (the smaller part on ' +
      'the first axial slice, from the top, where the femur splits in two). CCD is the 3-D angle between ' +
      'these two axes, taken as the obtuse angle (at least 90°), with no projection onto any plane.',
    torsion: 'The neck axis runs from the femoral head centre to the neck base, the femur centroid on the ' +
      'first axial slice above the lesser trochanter, and the reference is the line through both femoral ' +
      'head centres (or the image x-axis, if a side\'s landmarks failed or the two head centres ' +
      'coincide axially). Both lines are projected into ' +
      'the axial plane, so heights are ignored, and the signed angle between them is the torsion, ' +
      'positive for antetorsion.',
    AAV: 'On one axial slice at the mean height of the two femoral head centres, the anterior and ' +
      'posterior rim points are the most lateral acetabulum voxels in front of and behind the head ' +
      'centre. AAV is the angle between the line joining these two rim points and the perpendicular to ' +
      'the line through both head centres.',
    CE: 'In the coronal projection, which ignores the anteroposterior position, the lateral acetabular ' +
      'edge is the most inferior voxel of the most lateral acetabulum column, searched within the band ' +
      'from 1.1 head radii above the head centre downwards; the edge is located in this projection ' +
      'only and has no anteroposterior position, so it is drawn in the coronal plane through the head ' +
      'centre. CE is the angle at the head centre ' +
      'between the vertical reference (the perpendicular to the line through both head centres) and ' +
      'the line to that edge.',
    offset: 'The head centre and the shaft axis (as for CCD: from the femur centroid five slices above ' +
      'its distal end to the greater-trochanter tip) are projected onto the coronal plane, ignoring ' +
      'the anteroposterior position. The offset is the perpendicular distance, in millimetres, from the ' +
      'head centre to the shaft axis in that projection.',
  };

  /** Hover names of the exported landmarks. */
  const POINT_NAMES = {
    head_center: 'femoral head centre',
    neck_center: 'neck centre (centroid of the neck shell)',
    shaft_low: 'shaft axis, distal point (femur centroid 5 slices above its distal end)',
    shaft_high: 'shaft axis, proximal point (greater-trochanter tip)',
    neck_base: 'neck base (femur centroid on the first slice above the lesser trochanter)',
    other_head_center: 'other femoral head centre',
    rim_posterior: 'posterior acetabular rim point',
    rim_anterior: 'anterior acetabular rim point',
    lateral_edge: 'lateral acetabular edge (coronal projection; no AP position)',
    reference_tip: 'tip of the vertical reference ray',
    band_top: 'top of the edge-search band (1.1 head radii above the head centre)',
  };

  const BONES = [
    { key: 'femur', color: 0xe8dfcf },
    { key: 'acetabulum', color: 0xc9a27e },
    { key: 'cartilage', color: 0x5b9bd5 },
  ];

  const DEFAULT_OVERLAY_OPACITY = 0.35;
  const R_SPHERE = 2.2, R_SMALL = 1.3, R_ROD = 0.65, R_THIN = 0.35;

  /** Mutable viewer state; nothing in here is persisted anywhere. */
  const state = {
    meta: null, key: null, cases: [], blobs: {}, waiting: {},
    current: -1, payload: null, side: 'both', on: {}, userOpacity: null,
    three: null, overlays: {}, bones: {}, pickables: [], loadToken: 0,
  };

  // ---------------------------------------------------------------- data registration

  window.NAKO_VIEWER = {
    /**
     * Called by each `data/case_NN.js`: store the case's encrypted blob.
     * @param {string} name File name without extension, e.g. `case_01` (also the blob's AAD).
     * @param {string} blob Base64 AES-GCM blob.
     * @returns {void}
     */
    register(name, blob) {
      state.blobs[name] = blob;
      const w = state.waiting[name];
      if (w) { delete state.waiting[name]; w.resolve(blob); }
    },
    /**
     * Called by `data/index.js`: store the site's KDF parameters, check token and encrypted case list.
     * @param {{version:number, kdf:string, iterations:number, salt:string, check:string, cases:string}} meta
     * @returns {void}
     */
    index(meta) { state.meta = meta; },
  };

  /**
   * Load `data/<name>.js` with a classic script tag (works on `file://`) and resolve with its blob.
   * @param {string} name Case file name, e.g. `case_03`.
   * @returns {Promise<string>} The encrypted blob it registered.
   */
  function loadBlob(name) {
    if (state.blobs[name]) return Promise.resolve(state.blobs[name]);
    return new Promise((resolve, reject) => {
      state.waiting[name] = { resolve };
      const s = document.createElement('script');
      s.src = `data/${name}.js`;
      s.onload = () => {
        if (state.waiting[name]) { delete state.waiting[name]; reject(new Error(`data/${name}.js registered nothing`)); }
      };
      s.onerror = () => { delete state.waiting[name]; reject(new Error(`data/${name}.js could not be loaded`)); };
      document.body.appendChild(s);
    });
  }

  // ---------------------------------------------------------------- small vector helpers

  /** @param {number[]} a @param {number[]} b @returns {number[]} a + b */
  const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  /** @param {number[]} a @param {number[]} b @returns {number[]} a − b */
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  /** @param {number[]} a @param {number} s @returns {number[]} s·a */
  const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
  /** @param {number[]} a @param {number[]} b @returns {number} a·b */
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  /** @param {number[]} a @param {number[]} b @returns {number[]} a × b */
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  /** @param {number[]} a @returns {number[]} a / |a| (or a if |a| = 0) */
  const unit = (a) => { const n = Math.hypot(a[0], a[1], a[2]); return n > 0 ? mul(a, 1 / n) : a; };
  /** @param {number[]} a @returns {THREE.Vector3} */
  const v3 = (a) => new T.Vector3(a[0], a[1], a[2]);
  /** @param {number[]} a @param {number[]} b @returns {number[]} the midpoint of a and b */
  const mid = (a, b) => mul(add(a, b), 0.5);

  /**
   * Points of the line through `a` and `b`, extended by `before` mm behind `a` and `after` mm past `b`.
   * @param {number[]} a First point.
   * @param {number[]} b Second point.
   * @param {number} before Extension behind `a` (mm).
   * @param {number} after Extension past `b` (mm).
   * @returns {number[][]} `[start, end]`.
   */
  function extend(a, b, before, after) {
    const d = unit(sub(b, a));
    return [sub(a, mul(d, before)), add(b, mul(d, after))];
  }

  /**
   * Patient-lateral unit direction of a side, from the payload frame.
   * @param {object} frame Payload `frame`.
   * @param {string} side `patient_right` or `patient_left`.
   * @returns {number[]} Patient R for the right side, patient L (−R) for the left.
   */
  function lateralDir(frame, side) {
    return side === 'patient_right' ? frame.patient.R : mul(frame.patient.R, -1);
  }

  // ---------------------------------------------------------------- three.js primitives

  /**
   * Opaque overlay material.
   * @param {number} color Hex colour.
   * @returns {THREE.MeshLambertMaterial}
   */
  function solid(color) {
    return new T.MeshLambertMaterial({ color, emissive: color, emissiveIntensity: 0.35 });
  }

  /**
   * A landmark sphere that shows `name` on hover.
   * @param {number[]} p Centre (mm).
   * @param {number} color Hex colour.
   * @param {string} name Hover text.
   * @param {number} [radius=R_SPHERE] Radius (mm).
   * @returns {THREE.Mesh}
   */
  function sphere(p, color, name, radius = R_SPHERE) {
    const m = new T.Mesh(new T.SphereGeometry(radius, 20, 14), solid(color));
    m.position.copy(v3(p));
    m.userData.label = name;
    state.pickables.push(m);
    return m;
  }

  /**
   * A cylinder ("rod") from `a` to `b`, used for lines so they stay visible at any zoom.
   * @param {number[]} a Start (mm).
   * @param {number[]} b End (mm).
   * @param {number} color Hex colour.
   * @param {number} [radius=R_ROD] Radius (mm).
   * @returns {THREE.Mesh}
   */
  function rod(a, b, color, radius = R_ROD) {
    const d = sub(b, a);
    const len = Math.hypot(d[0], d[1], d[2]) || 1e-6;
    const m = new T.Mesh(new T.CylinderGeometry(radius, radius, len, 10, 1), solid(color));
    m.position.copy(v3(mid(a, b)));
    m.quaternion.setFromUnitVectors(new T.Vector3(0, 1, 0), v3(unit(d)));
    return m;
  }

  /**
   * A dashed line from `a` to `b`, made of short rods.
   * @param {number[]} a Start (mm).
   * @param {number[]} b End (mm).
   * @param {number} color Hex colour.
   * @param {number} [radius=R_THIN] Radius (mm).
   * @param {number} [dash=2.5] Dash length (mm).
   * @param {number} [gap=1.8] Gap length (mm).
   * @returns {THREE.Group}
   */
  function dashed(a, b, color, radius = R_THIN, dash = 2.5, gap = 1.8) {
    const g = new T.Group();
    const d = sub(b, a);
    const len = Math.hypot(d[0], d[1], d[2]);
    const u = unit(d);
    for (let s = 0; s < len; s += dash + gap) {
      g.add(rod(add(a, mul(u, s)), add(a, mul(u, Math.min(s + dash, len))), color, radius));
    }
    return g;
  }

  /**
   * An angle arc at `center` from direction `from` to direction `to` (via `NakoCore.arcPoints`).
   * @param {number[]} center Vertex of the angle.
   * @param {number[]} from First leg direction.
   * @param {number[]} to Second leg direction.
   * @param {number} radius Arc radius (mm).
   * @param {number} color Hex colour.
   * @returns {{mesh: THREE.Mesh, labelAt: number[]}} The tube and a label anchor just outside the arc middle.
   */
  function arc(center, from, to, radius, color) {
    const pts = C.arcPoints(center, from, to, radius, 32);
    const curve = new T.CatmullRomCurve3(pts.map(v3));
    const mesh = new T.Mesh(new T.TubeGeometry(curve, 48, R_ROD * 0.8, 8, false), solid(color));
    const m = pts[16];
    return { mesh, labelAt: add(center, mul(sub(m, center), 1.55)) };
  }

  /**
   * A semi-transparent square plane with an outline.
   * @param {number[]} center Plane centre (mm).
   * @param {number[]} normal Plane normal.
   * @param {number} size Edge length (mm).
   * @param {number} color Hex colour.
   * @returns {THREE.Group}
   */
  function planeMesh(center, normal, size, color) {
    const g = new T.Group();
    const geo = new T.PlaneGeometry(size, size);
    g.add(new T.Mesh(geo, new T.MeshBasicMaterial({
      color, transparent: true, opacity: 0.07, side: T.DoubleSide, depthWrite: false })));
    g.add(new T.LineSegments(new T.EdgesGeometry(geo), new T.LineBasicMaterial({ color, transparent: true, opacity: 0.45 })));
    g.position.copy(v3(center));
    g.quaternion.setFromUnitVectors(new T.Vector3(0, 0, 1), v3(unit(normal)));
    return g;
  }

  /**
   * A text label that always faces the camera and is never hidden by geometry.
   * @param {string} text Label text.
   * @param {number[]} p Anchor (mm).
   * @param {number} color Hex text colour.
   * @param {number} [height=6] World height of the label (mm).
   * @returns {THREE.Sprite}
   */
  function textSprite(text, p, color, height = 6) {
    const px = 48;
    const cv = document.createElement('canvas');
    const ctx = cv.getContext('2d');
    ctx.font = `600 ${px}px system-ui, sans-serif`;
    const w = Math.ceil(ctx.measureText(text).width) + 24;
    cv.width = w; cv.height = px + 20;
    ctx.font = `600 ${px}px system-ui, sans-serif`;
    ctx.fillStyle = 'rgba(12,13,15,0.78)';
    ctx.fillRect(0, 0, cv.width, cv.height);
    ctx.fillStyle = '#' + color.toString(16).padStart(6, '0');
    ctx.textBaseline = 'middle';
    ctx.fillText(text, 12, cv.height / 2 + 2);
    const tex = new T.CanvasTexture(cv);
    tex.minFilter = T.LinearFilter;
    const sp = new T.Sprite(new T.SpriteMaterial({ map: tex, depthTest: false, depthWrite: false }));
    sp.scale.set(height * cv.width / cv.height, height, 1);
    sp.position.copy(v3(p));
    sp.renderOrder = 10;
    return sp;
  }

  /**
   * Format a value for the panel and labels (one decimal), or an em dash for a failed measurement.
   * @param {?number} v Value or null.
   * @param {string} unitText Unit suffix.
   * @param {boolean} [signed=false] Prefix positive values with `+`.
   * @returns {string}
   */
  function fmt(v, unitText, signed = false) {
    if (v === null || v === undefined || Number.isNaN(v)) return '—';
    return (signed && v > 0 ? '+' : '') + v.toFixed(1) + unitText;
  }

  // ---------------------------------------------------------------- per-parameter overlays

  /**
   * Add the landmark spheres of a side to a group.
   * @param {THREE.Group} g Target group.
   * @param {object} pts Named points of the side.
   * @param {string[]} names Point names to draw.
   * @param {number} color Hex colour.
   * @param {string} prefix Hover prefix (side and parameter).
   * @returns {void}
   */
  function addPoints(g, pts, names, color, prefix) {
    names.forEach((n) => {
      if (pts[n]) g.add(sphere(pts[n], color, `${prefix}: ${POINT_NAMES[n] || n}`, n === 'other_head_center' ? R_SMALL : R_SPHERE));
    });
  }

  /**
   * Draw a 3-D point together with its projection onto a plane, joined by a dashed drop line.
   * @param {THREE.Group} g Target group.
   * @param {number[]} p The 3-D point.
   * @param {number[]} q Its projection.
   * @param {number} color Hex colour.
   * @param {string} name Hover name of the projected point.
   * @returns {void}
   */
  function addProjection(g, p, q, color, name) {
    if (Math.hypot(...sub(p, q)) < 0.5) return;
    g.add(dashed(p, q, color, R_THIN * 0.8));
    g.add(sphere(q, color, name, R_SMALL));
  }

  /**
   * CCD: neck axis and shaft axis in 3-D, with the angle arc at the head centre.
   * @param {object} s Side record `{value, points}`.
   * @param {object} frame Payload frame.
   * @param {string} side Patient side key.
   * @param {object} P Parameter descriptor.
   * @returns {THREE.Group}
   */
  function buildCCD(s, frame, side, P) {
    const g = new T.Group();
    const p = s.points, c = P.color, pre = `patient ${SIDES[side]} · CCD`;
    addPoints(g, p, ['head_center', 'neck_center', 'shaft_low', 'shaft_high'], c, pre);
    const [n0, n1] = extend(p.head_center, p.neck_center, 6, 18);
    g.add(rod(n0, n1, c));
    const [s0, s1] = extend(p.shaft_low, p.shaft_high, 6, 22);
    g.add(rod(s0, s1, c));
    // The CCD angle is between two axes that need not intersect; show it at the head centre between
    // the neck direction and a parallel of the shaft axis, oriented to give the reported (obtuse) angle.
    const neck = sub(p.neck_center, p.head_center);
    let shaft = sub(p.shaft_high, p.shaft_low);
    if (Math.abs(C.angleDeg(neck, shaft) - s.value) > Math.abs(C.angleDeg(neck, mul(shaft, -1)) - s.value)) shaft = mul(shaft, -1);
    g.add(dashed(p.head_center, add(p.head_center, mul(unit(shaft), 26)), c));
    const a = arc(p.head_center, neck, shaft, 14, c);
    g.add(a.mesh);
    g.add(textSprite(fmt(s.value, '°'), a.labelAt, c));
    return g;
  }

  /**
   * Femoral torsion: the head line (or image x-axis fallback) and the neck axis, both projected into
   * the axial plane through the mean head-centre height, with the signed angle.
   * `other_head_center` is needed only for the `head_line` reference: with the `x_axis` fallback the
   * other side usually failed and the export cannot supply it.
   * @param {object} s Side record.
   * @param {object} frame Payload frame.
   * @param {string} side Patient side key.
   * @param {object} P Parameter descriptor.
   * @param {string} reference `head_line` or `x_axis`.
   * @param {number[]} origin A point of the axial plane (mean of the available head centres).
   * @returns {THREE.Group}
   * @throws {Error} If the `head_line` reference is requested without `other_head_center`.
   */
  function buildTorsion(s, frame, side, P, reference, origin) {
    const g = new T.Group();
    const p = s.points, c = P.color, pre = `patient ${SIDES[side]} · torsion`;
    const n = frame.index_axes.z;
    const pr = (q) => C.projectOntoPlane(q, origin, n);
    const hp = pr(p.head_center), nb = pr(p.neck_base);
    addPoints(g, p, ['head_center', 'neck_base'], c, pre);
    addProjection(g, p.head_center, hp, c, `${pre}: femoral head centre, projected into the axial plane`);
    addProjection(g, p.neck_base, nb, c, `${pre}: neck base, projected into the axial plane`);
    const lat = lateralDir(frame, side);
    let refDir;
    if (reference === 'x_axis') {
      refDir = unit(sub(pr(add(hp, frame.index_axes.x)), hp));
      if (dot(refDir, lat) < 0) refDir = mul(refDir, -1);
      g.add(rod(sub(hp, mul(refDir, 45)), add(hp, mul(refDir, 45)), c, R_ROD * 0.8));
      g.add(textSprite('fallback: image x-axis', add(hp, mul(refDir, 50)), c, 5));
    } else {
      if (!p.other_head_center) throw new Error('head_line reference without other_head_center');
      const oh = pr(p.other_head_center);
      refDir = unit(sub(hp, oh));
      const [a, b] = extend(oh, hp, 10, 30);
      g.add(rod(a, b, c, R_ROD * 0.8));
    }
    const neckDir = sub(nb, hp);
    const [a, b] = extend(hp, nb, 8, 16);
    g.add(rod(a, b, c));
    const ar = arc(hp, refDir, neckDir, 16, c);
    g.add(ar.mesh);
    g.add(textSprite(fmt(s.value, '°', true), ar.labelAt, c));
    return g;
  }

  /**
   * AAV: head line, rim line p2→p1, the perpendicular to the head line through p1 and the arc, all in
   * the axial slice through the rim points. Without `other_head_center` (the other side failed) only
   * the rim line and the value are drawn, since the head line and its perpendicular are undefined.
   * @param {object} s Side record.
   * @param {object} frame Payload frame.
   * @param {string} side Patient side key.
   * @param {object} P Parameter descriptor.
   * @returns {THREE.Group}
   */
  function buildAAV(s, frame, side, P) {
    const g = new T.Group();
    const p = s.points, c = P.color, pre = `patient ${SIDES[side]} · AAV`;
    const n = frame.index_axes.z;
    const pr = (q) => C.projectOntoPlane(q, p.rim_posterior, n);
    const p1 = pr(p.rim_posterior), p2 = pr(p.rim_anterior), hp = pr(p.head_center);
    addPoints(g, p, ['head_center', 'rim_posterior', 'rim_anterior', 'other_head_center'], c, pre);
    addProjection(g, p.head_center, hp, c, `${pre}: femoral head centre, projected into the slice`);
    const [r0, r1] = extend(p2, p1, 8, 8);
    g.add(rod(r0, r1, c));
    if (!p.other_head_center) {
      g.add(textSprite(fmt(s.value, '°'), add(mid(p1, p2), mul(unit(lateralDir(frame, side)), 12)), c));
      return g;
    }
    const oh = pr(p.other_head_center);
    const [h0, h1] = extend(oh, hp, 10, 30);
    g.add(rod(h0, h1, c, R_THIN));
    let perp = unit(cross(n, sub(hp, oh)));
    const rim = sub(p2, p1);
    if (dot(perp, rim) < 0) perp = mul(perp, -1);
    const len = Math.hypot(...rim) + 8;
    g.add(dashed(sub(p1, mul(perp, 6)), add(p1, mul(perp, len)), c, R_ROD * 0.7));
    const ar = arc(p1, perp, rim, 22, c);
    g.add(ar.mesh);
    g.add(textSprite(fmt(s.value, '°'), ar.labelAt, c));
    return g;
  }

  /**
   * CE: coronal plane through the head centre, the line through both head centres (projected into
   * that plane, where CE is measured), the vertical reference ray perpendicular to it, the ray to the
   * lateral edge, the arc, and the top of the edge-search band as a short dashed line. The exported
   * edge has no AP position (it is found in the coronal projection), so it already lies in the head's
   * coronal plane. Without `other_head_center` the head line is omitted and the rest is drawn.
   * @param {object} s Side record.
   * @param {object} frame Payload frame.
   * @param {string} side Patient side key.
   * @param {object} P Parameter descriptor.
   * @returns {THREE.Group}
   */
  function buildCE(s, frame, side, P) {
    const g = new T.Group();
    const p = s.points, c = P.color, pre = `patient ${SIDES[side]} · CE`;
    const n = frame.index_axes.y;
    const pr = (q) => C.projectOntoPlane(q, p.head_center, n);
    const h = p.head_center, ep = p.lateral_edge, rt = pr(p.reference_tip), bt = pr(p.band_top);
    g.add(planeMesh(h, n, 70, c));
    addPoints(g, p, ['head_center', 'lateral_edge', 'other_head_center'], c, pre);
    if (p.other_head_center) {
      // the head line as the measurement sees it: both centres projected into this coronal plane
      const oh = pr(p.other_head_center);
      addProjection(g, p.other_head_center, oh, c, `${pre}: other femoral head centre, projected into the plane`);
      const [h0, h1] = extend(oh, h, 10, 30);
      g.add(rod(h0, h1, c, R_THIN));
    }
    g.add(sphere(rt, c, `${pre}: ${POINT_NAMES.reference_tip}`, R_SMALL));
    g.add(rod(h, rt, c));
    const [e0, e1] = extend(h, ep, 0, 8);
    g.add(rod(e0, e1, c));
    const ar = arc(h, sub(rt, h), sub(ep, h), 13, c);
    g.add(ar.mesh);
    g.add(textSprite(fmt(s.value, '°'), ar.labelAt, c));
    const lat = unit(sub(pr(add(bt, lateralDir(frame, side))), bt));
    g.add(dashed(sub(bt, mul(lat, 6)), add(bt, mul(lat, 16)), c, R_THIN));
    g.add(sphere(bt, c, `${pre}: ${POINT_NAMES.band_top}`, R_SMALL * 0.8));
    return g;
  }

  /**
   * Offset: coronal plane through the head centre, the projected and extended shaft axis, and the
   * perpendicular from the projected head centre to it, with the distance.
   * @param {object} s Side record.
   * @param {object} frame Payload frame.
   * @param {string} side Patient side key.
   * @param {object} P Parameter descriptor.
   * @returns {THREE.Group}
   */
  function buildOffset(s, frame, side, P) {
    const g = new T.Group();
    const p = s.points, c = P.color, pre = `patient ${SIDES[side]} · offset`;
    const n = frame.index_axes.y;
    const pr = (q) => C.projectOntoPlane(q, p.head_center, n);
    const hp = pr(p.head_center), a = pr(p.shaft_low), b = pr(p.shaft_high);
    addPoints(g, p, ['head_center', 'shaft_low', 'shaft_high'], c, pre);
    addProjection(g, p.shaft_low, a, c, `${pre}: shaft axis distal point, projected`);
    addProjection(g, p.shaft_high, b, c, `${pre}: shaft axis proximal point, projected`);
    const d = unit(sub(b, a));
    const foot = add(a, mul(d, dot(sub(hp, a), d)));
    const past = Math.max(25, dot(sub(foot, b), d) + 15);
    const [s0, s1] = extend(a, b, 6, past);
    g.add(rod(s0, s1, c));
    g.add(rod(hp, foot, c));
    g.add(sphere(foot, c, `${pre}: foot of the perpendicular on the projected shaft axis`, R_SMALL));
    g.add(planeMesh(mid(hp, foot), n, 90, c));
    g.add(textSprite(fmt(s.value, ' mm'), add(mid(hp, foot), mul(unit(frame.patient.S), 7)), c));
    return g;
  }

  /**
   * Mean of the head centres available in a parameter's measured sides: each side's `head_center`
   * plus any `other_head_center` it carries. With both sides measured each centre is counted twice,
   * which leaves the mean unchanged; with one side failed it is that side's own centre (and the
   * other one, if exported).
   * @param {object[]} pointSets The `points` objects of the measured sides.
   * @returns {?number[]} The mean point, or null when no head centre is available.
   */
  function headCentreMean(pointSets) {
    const pts = [];
    pointSets.forEach((p) => {
      if (p.head_center) pts.push(p.head_center);
      if (p.other_head_center) pts.push(p.other_head_center);
    });
    if (!pts.length) return null;
    return mul(pts.reduce((a, b) => add(a, b), [0, 0, 0]), 1 / pts.length);
  }

  /**
   * Build all overlays of a payload: per parameter a shared group (planes common to both sides) and
   * one group per measured side. Failed sides get no group.
   * @param {object} payload Decrypted case payload.
   * @returns {Object<string, {shared: THREE.Group, sides: Object<string, THREE.Group>}>}
   */
  function buildOverlays(payload) {
    const out = {};
    const frame = payload.frame;
    PARAMS.forEach((P) => {
      const rec = payload.parameters[P.key] || {};
      const entry = { shared: new T.Group(), sides: {} };
      const measured = Object.keys(SIDES).filter((k) => rec[k] && rec[k].points && rec[k].value !== null && rec[k].value !== undefined);
      // Mean of the head centres that exist (a failed side contributes none).
      const centre = headCentreMean(measured.map((k) => rec[k].points));
      measured.forEach((side) => {
        const s = rec[side];
        try {
          let g;
          if (P.key === 'CCD') g = buildCCD(s, frame, side, P);
          else if (P.key === 'torsion') g = buildTorsion(s, frame, side, P, rec.reference, centre);
          else if (P.key === 'AAV') g = buildAAV(s, frame, side, P);
          else if (P.key === 'CE') g = buildCE(s, frame, side, P);
          else g = buildOffset(s, frame, side, P);
          entry.sides[side] = g;
        } catch (e) {
          // One malformed overlay must not take the whole case down; skip it and say so.
          console.warn(`NaKo viewer: skipped the ${P.key} overlay of ${side}: ${e.message}`);
        }
      });
      // Shared axial planes: torsion at the mean head-centre height, AAV at the rim slice.
      try {
        if (centre && P.key === 'torsion') {
          entry.shared.add(planeMesh(centre, frame.index_axes.z, 150, P.color));
        } else if (centre && P.key === 'AAV') {
          const c = C.projectOntoPlane(centre, rec[measured[0]].points.rim_posterior, frame.index_axes.z);
          entry.shared.add(planeMesh(c, frame.index_axes.z, 150, P.color));
        }
      } catch (e) {
        console.warn(`NaKo viewer: skipped the ${P.key} plane: ${e.message}`);
      }
      out[P.key] = entry;
    });
    return out;
  }

  // ---------------------------------------------------------------- scene management

  /**
   * Create the renderer, scene, cameras, lights, orientation-marker scene and render loop.
   * @returns {void}
   */
  function initThree() {
    const view = document.getElementById('view');
    const renderer = new T.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.autoClear = false;
    view.insertBefore(renderer.domElement, view.firstChild);
    const scene = new T.Scene();
    scene.background = new T.Color(0x0f1113);
    const camera = new T.PerspectiveCamera(35, 1, 1, 5000);
    scene.add(camera);
    scene.add(new T.AmbientLight(0xffffff, 0.45));
    const key = new T.DirectionalLight(0xffffff, 0.75);
    key.position.set(0.3, 0.5, 1);
    camera.add(key);
    const root = new T.Group();
    scene.add(root);
    const marker = { scene: new T.Scene(), camera: new T.PerspectiveCamera(40, 1, 0.1, 100), group: null };
    state.three = { renderer, scene, camera, root, controls: null, marker, center: [0, 0, 0], dist: 400, up: null };
    const resize = () => {
      const w = view.clientWidth, h = view.clientHeight;
      renderer.setSize(w, h);
      camera.aspect = w / Math.max(h, 1);
      camera.updateProjectionMatrix();
    };
    new ResizeObserver(resize).observe(view);
    resize();
    renderer.domElement.addEventListener('pointermove', onHover);
    renderer.domElement.addEventListener('pointerleave', () => { document.getElementById('tooltip').hidden = true; });
    const loop = () => {
      requestAnimationFrame(loop);
      render();
    };
    loop();
  }

  /**
   * Render the main view, then the orientation marker into the lower-left corner.
   * @returns {void}
   */
  function render() {
    const t = state.three;
    const { renderer, scene, camera, marker } = t;
    if (t.controls) t.controls.update();
    const size = renderer.getSize(new T.Vector2());
    renderer.setViewport(0, 0, size.x, size.y);
    renderer.setScissorTest(false);
    renderer.clear();
    renderer.render(scene, camera);
    if (marker.group && t.controls) {
      const m = 130;
      const dir = camera.position.clone().sub(t.controls.target).normalize();
      marker.camera.position.copy(dir.multiplyScalar(6.5));
      marker.camera.up.copy(camera.up);
      marker.camera.lookAt(0, 0, 0);
      renderer.clearDepth();
      renderer.setScissorTest(true);
      renderer.setScissor(8, 8, m, m);
      renderer.setViewport(8, 8, m, m);
      renderer.render(marker.scene, marker.camera);
      renderer.setScissorTest(false);
    }
  }

  /**
   * (Re)build the orientation marker from the payload's patient directions: arrows to R, A and S
   * and letters R/L, A/P, S/I at both ends.
   * @param {object} frame Payload frame.
   * @returns {void}
   */
  function buildMarker(frame) {
    const mk = state.three.marker;
    if (mk.group) mk.scene.remove(mk.group);
    const g = new T.Group();
    const axes = [['R', 'L', frame.patient.R, 0xe05555], ['A', 'P', frame.patient.A, 0x55c070], ['S', 'I', frame.patient.S, 0x5599ee]];
    axes.forEach(([pos, neg, d, col]) => {
      const u = unit(d);
      g.add(new T.ArrowHelper(v3(u), new T.Vector3(0, 0, 0), 1.2, col, 0.32, 0.2));
      g.add(new T.Line(new T.BufferGeometry().setFromPoints([new T.Vector3(0, 0, 0), v3(mul(u, -1.2))]),
        new T.LineBasicMaterial({ color: col, transparent: true, opacity: 0.4 })));
      g.add(textSprite(pos, mul(u, 1.75), col, 0.85));
      g.add(textSprite(neg, mul(u, -1.75), 0xb8b6ae, 0.7));
    });
    mk.group = g;
    mk.scene.add(g);
  }

  /**
   * Create OrbitControls whose up axis is the patient superior direction. OrbitControls fixes its
   * up vector at construction, so it is rebuilt when a payload's S differs.
   * @param {number[]} S Patient superior direction.
   * @returns {void}
   */
  function ensureControls(S) {
    const t = state.three;
    const key = S.join(',');
    if (t.controls && t.up === key) return;
    if (t.controls) t.controls.dispose();
    t.camera.up.copy(v3(unit(S)));
    t.controls = new T.OrbitControls(t.camera, t.renderer.domElement);
    t.controls.enableDamping = true;
    t.controls.dampingFactor = 0.12;
    t.up = key;
  }

  /**
   * Point the camera at the scene centre from an anatomical direction.
   * @param {string} name `anterior`, `superior`, `lateral-r`, `lateral-l` or `reset`.
   * @returns {void}
   */
  function setView(name) {
    const t = state.three;
    if (!state.payload || !t.controls) return;
    const f = state.payload.frame.patient;
    const dirs = {
      anterior: f.A,
      reset: f.A,
      // Slightly posterior of straight above, so the screen-up direction is anterior.
      superior: add(f.S, mul(f.A, -0.01)),
      'lateral-r': f.R,
      'lateral-l': mul(f.R, -1),
    };
    const d = unit(dirs[name] || f.A);
    t.controls.target.copy(v3(t.center));
    t.camera.position.copy(v3(add(t.center, mul(d, t.dist))));
    t.camera.lookAt(t.controls.target);
    t.controls.update();
  }

  /**
   * Replace the scene content with a decrypted case: bone meshes, overlays and camera framing.
   * @param {object} payload Decrypted case payload.
   * @returns {void}
   */
  function showPayload(payload) {
    const t = state.three;
    t.root.traverse((o) => {
      if (o.geometry) o.geometry.dispose();
      if (o.material) { if (o.material.map) o.material.map.dispose(); o.material.dispose(); }
    });
    t.root.clear();
    state.pickables = [];
    state.bones = {};
    const box = new T.Box3();
    BONES.forEach((B) => {
      const enc = payload.meshes && payload.meshes[B.key];
      if (!enc) return;
      const m = C.decodeMesh(enc);
      const geo = new T.BufferGeometry();
      geo.setAttribute('position', new T.BufferAttribute(m.positions, 3));
      geo.setIndex(new T.BufferAttribute(m.indices, 1));
      geo.computeVertexNormals();
      geo.computeBoundingBox();
      box.union(geo.boundingBox);
      const mesh = new T.Mesh(geo, new T.MeshPhongMaterial({ color: B.color, shininess: 12, transparent: true, side: T.DoubleSide }));
      mesh.renderOrder = 1;
      state.bones[B.key] = mesh;
      t.root.add(mesh);
    });
    state.overlays = buildOverlays(payload);
    Object.values(state.overlays).forEach((e) => {
      t.root.add(e.shared);
      Object.values(e.sides).forEach((g) => t.root.add(g));
    });
    const c = box.isEmpty() ? new T.Vector3() : box.getCenter(new T.Vector3());
    const sz = box.isEmpty() ? 200 : box.getSize(new T.Vector3()).length();
    t.center = [c.x, c.y, c.z];
    t.dist = sz * 0.55 / Math.tan((t.camera.fov / 2) * Math.PI / 180);
    t.camera.near = Math.max(0.5, t.dist / 100);
    t.camera.far = t.dist * 10;
    t.camera.updateProjectionMatrix();
    state.payload = payload;
    ensureControls(payload.frame.patient.S);
    buildMarker(payload.frame);
    applyVisibility();
    setView('reset');
  }

  /**
   * Apply the parameter, side and bone toggles and the bone opacity to the scene.
   * Bones become semi-transparent (and stop writing depth) whenever an overlay is on, so
   * landmarks inside the bone stay visible; the opacity slider overrides the default once moved.
   * @returns {void}
   */
  function applyVisibility() {
    const sideOn = (side) => state.side === 'both' || state.side === side;
    let anyOverlay = false;
    Object.entries(state.overlays).forEach(([k, e]) => {
      const on = !!state.on[k];
      anyOverlay = anyOverlay || on;
      e.shared.visible = on;
      Object.entries(e.sides).forEach(([side, g]) => { g.visible = on && sideOn(side); });
    });
    const opacity = state.userOpacity !== null ? state.userOpacity : (anyOverlay ? DEFAULT_OVERLAY_OPACITY : 1);
    BONES.forEach((B) => {
      const m = state.bones[B.key];
      if (!m) return;
      m.visible = document.getElementById(`bone-${B.key}`).checked;
      m.material.opacity = opacity;
      m.material.depthWrite = !anyOverlay && opacity >= 1;
      m.material.needsUpdate = true;
    });
    renderExplanation();
  }

  // ---------------------------------------------------------------- hover

  /**
   * True when an object and all its ancestors are visible (the raycaster ignores visibility).
   * @param {THREE.Object3D} o Object.
   * @returns {boolean}
   */
  function shown(o) {
    for (let x = o; x; x = x.parent) if (!x.visible) return false;
    return true;
  }

  /**
   * Show the name of the landmark under the pointer in the tooltip.
   * @param {PointerEvent} ev Pointer event on the canvas.
   * @returns {void}
   */
  function onHover(ev) {
    const t = state.three;
    const tip = document.getElementById('tooltip');
    const rect = t.renderer.domElement.getBoundingClientRect();
    const ndc = new T.Vector2(((ev.clientX - rect.left) / rect.width) * 2 - 1, -((ev.clientY - rect.top) / rect.height) * 2 + 1);
    const ray = new T.Raycaster();
    ray.setFromCamera(ndc, t.camera);
    const hit = ray.intersectObjects(state.pickables.filter(shown), false)[0];
    if (!hit) { tip.hidden = true; return; }
    tip.textContent = hit.object.userData.label;
    tip.style.left = `${ev.clientX - rect.left + 14}px`;
    tip.style.top = `${ev.clientY - rect.top + 10}px`;
    tip.hidden = false;
  }

  // ---------------------------------------------------------------- panels

  /**
   * Build the parameter rows (checkbox, colour swatch, per-side values) for the current case.
   * Values come from the decrypted case list; a failed side shows an em dash. Torsion is shown signed
   * (a leading `+` for antetorsion), matching its 3-D label.
   * @returns {void}
   */
  function renderParameterPanel() {
    const el = document.getElementById('parameters');
    const entry = state.cases[state.current];
    el.textContent = '';
    const h = document.createElement('h2');
    h.textContent = 'Parameters';
    el.appendChild(h);
    PARAMS.forEach((P) => {
      const row = document.createElement('div');
      row.className = 'param-row';
      row.id = `param-row-${P.key}`;
      const lab = document.createElement('label');
      const cb = document.createElement('input');
      cb.type = 'checkbox';
      cb.id = `param-${P.key}`;
      cb.checked = !!state.on[P.key];
      cb.addEventListener('change', () => { state.on[P.key] = cb.checked; applyVisibility(); });
      const sw = document.createElement('span');
      sw.className = 'swatch';
      sw.style.background = '#' + P.color.toString(16).padStart(6, '0');
      lab.append(cb, sw, document.createTextNode(P.label));
      const vals = document.createElement('div');
      vals.className = 'param-values';
      Object.entries(SIDES).forEach(([side, short]) => {
        const v = entry && entry.values && entry.values[P.key] ? entry.values[P.key][side] : null;
        const s = document.createElement('span');
        s.className = 'side';
        s.textContent = `patient ${short}`;
        const val = document.createElement('span');
        // Torsion is signed (positive = antetorsion), so it carries its sign as on the 3-D label.
        val.textContent = fmt(v, P.unit, P.key === 'torsion');
        if (v === null || v === undefined) { val.className = 'failed'; val.title = 'not measured'; }
        vals.append(s, val);
      });
      row.append(lab, vals);
      el.appendChild(row);
    });
  }

  /**
   * Fill the explanation panel with the texts of the parameters that are switched on.
   * @returns {void}
   */
  function renderExplanation() {
    const el = document.getElementById('explanation');
    el.textContent = '';
    const on = PARAMS.filter((P) => state.on[P.key]);
    if (!on.length) {
      const p = document.createElement('p');
      p.className = 'muted';
      p.textContent = 'Tick a parameter to see how the model measures it. Hover a point for its name. ' +
        'Drag to rotate, scroll to zoom, right-drag to pan.';
      el.appendChild(p);
      return;
    }
    on.forEach((P) => {
      const p = document.createElement('p');
      const b = document.createElement('b');
      b.textContent = `${P.label}. `;
      p.append(b, document.createTextNode(EXPLANATIONS[P.key]));
      const tor = state.payload && state.payload.parameters.torsion;
      if (P.key === 'torsion' && tor && tor.reference === 'x_axis') {
        p.append(document.createTextNode(' In this case the head line was unavailable, so the image x-axis is the reference (drawn and labelled as the fallback).'));
      }
      el.appendChild(p);
    });
  }

  /**
   * Show a status message in the top bar.
   * @param {string} text Message ('' clears it).
   * @returns {void}
   */
  function status(text) { document.getElementById('status').textContent = text; }

  /**
   * Select, decrypt and display case `i`. Concurrent selections are resolved in favour of the last.
   * @param {number} i Index into the case list.
   * @returns {Promise<void>}
   */
  async function selectCase(i) {
    if (i < 0 || i >= state.cases.length) return;
    state.current = i;
    const entry = state.cases[i];
    document.getElementById('case-select').value = String(i);
    renderParameterPanel();
    const token = ++state.loadToken;
    status('Loading…');
    try {
      const blob = await loadBlob(entry.file);
      const payload = await C.decryptJson(state.key, blob, entry.file);
      if (token !== state.loadToken) return;
      showPayload(payload);
      document.getElementById('view').dataset.loadedCase = entry.file;
      status('');
    } catch (e) {
      if (token === state.loadToken) status(`Could not load this case: ${e.message}`);
    }
  }

  // ---------------------------------------------------------------- unlock and wiring

  /**
   * Derive the key from the typed password, verify it against the check token and, on success,
   * decrypt the case list and open the viewer. A wrong password leaves the form usable.
   * @param {SubmitEvent} ev Form submit event.
   * @returns {Promise<void>}
   */
  async function onUnlock(ev) {
    ev.preventDefault();
    const err = document.getElementById('password-error');
    const btn = document.getElementById('unlock-button');
    const input = document.getElementById('password');
    err.textContent = '';
    if (!state.meta) { err.textContent = 'Case data not found (data/index.js is missing).'; return; }
    btn.disabled = true;
    btn.textContent = 'Unlocking…';
    try {
      const key = await C.deriveKey(input.value, state.meta.salt, state.meta.iterations);
      const check = await C.decryptText(key, state.meta.check, 'check');
      if (check !== 'nako-viewer-v1' && check !== '"nako-viewer-v1"') throw new C.WrongPasswordError();
      state.cases = await C.decryptJson(key, state.meta.cases, 'index');
      state.key = key;
    } catch (e) {
      err.textContent = e instanceof C.WrongPasswordError ? 'Wrong password. Please try again.' : `Could not unlock: ${e.message}`;
      btn.disabled = false;
      btn.textContent = 'Unlock';
      input.select();
      return;
    }
    input.value = '';
    document.getElementById('lock').hidden = true;
    document.getElementById('app').hidden = false;
    openViewer();
  }

  /**
   * Populate the case picker, wire the controls and show the first case.
   * @returns {void}
   */
  function openViewer() {
    const sel = document.getElementById('case-select');
    state.cases.forEach((c, i) => {
      const o = document.createElement('option');
      o.value = String(i);
      o.textContent = c.case;
      sel.appendChild(o);
    });
    sel.addEventListener('change', () => selectCase(Number(sel.value)));
    document.getElementById('prev-case').addEventListener('click', () => selectCase(state.current - 1));
    document.getElementById('next-case').addEventListener('click', () => selectCase(state.current + 1));
    document.querySelectorAll('input[name="side"]').forEach((r) => r.addEventListener('change', () => {
      state.side = r.value;
      applyVisibility();
    }));
    BONES.forEach((B) => document.getElementById(`bone-${B.key}`).addEventListener('change', applyVisibility));
    const op = document.getElementById('opacity');
    op.addEventListener('input', () => { state.userOpacity = Number(op.value); applyVisibility(); });
    ['anterior', 'superior', 'lateral-r', 'lateral-l', 'reset'].forEach((n) =>
      document.getElementById(`view-${n}`).addEventListener('click', () => setView(n)));
    initThree();
    renderExplanation();
    selectCase(0);
  }

  document.getElementById('unlock-form').addEventListener('submit', onUnlock);
})();
