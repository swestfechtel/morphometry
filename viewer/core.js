/**
 * Pure (DOM-free) core of the NaKo landmark viewer: WebCrypto decryption, mesh decoding and the
 * small vector geometry used for angle overlays. Classic script: attaches to `globalThis.NakoCore`
 * and, under Node, also sets `module.exports`.
 */
(function () {
  'use strict';

  /** Raised when AES-GCM authentication fails (wrong password, wrong AAD or tampered blob). */
  class WrongPasswordError extends Error {
    constructor(message) {
      super(message || 'Wrong password or corrupted data');
      this.name = 'WrongPasswordError';
    }
  }

  /**
   * Decode a base64 string into bytes.
   * @param {string} b64 Standard base64.
   * @returns {Uint8Array} The decoded bytes.
   */
  function b64ToBytes(b64) {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  /**
   * Derive the AES-256-GCM key from a password with PBKDF2-HMAC-SHA-256 (matches crypto.py).
   * @param {string} password The password (UTF-8 encoded).
   * @param {string} saltB64 Base64 salt.
   * @param {number} iterations PBKDF2 iteration count.
   * @returns {Promise<CryptoKey>} Non-extractable AES-GCM decryption key.
   */
  async function deriveKey(password, saltB64, iterations) {
    const subtle = globalThis.crypto.subtle;
    const base = await subtle.importKey('raw', new TextEncoder().encode(password), 'PBKDF2', false, ['deriveKey']);
    return subtle.deriveKey(
      { name: 'PBKDF2', hash: 'SHA-256', salt: b64ToBytes(saltB64), iterations },
      base, { name: 'AES-GCM', length: 256 }, false, ['decrypt']);
  }

  /**
   * Decrypt `base64(iv[12] || ciphertext+tag)` and return the plaintext as a UTF-8 string. Used
   * directly for the password check token, whose plaintext (`CHECK_PLAINTEXT`) is not JSON.
   * @param {CryptoKey} key Key from {@link deriveKey}.
   * @param {string} blobB64 The encrypted blob.
   * @param {string} aad Additional authenticated data (UTF-8) the blob was bound to.
   * @returns {Promise<string>} The decrypted text.
   * @throws {WrongPasswordError} If authentication fails.
   */
  async function decryptText(key, blobB64, aad) {
    const raw = b64ToBytes(blobB64);
    let plain;
    try {
      plain = await globalThis.crypto.subtle.decrypt(
        { name: 'AES-GCM', iv: raw.slice(0, 12), additionalData: new TextEncoder().encode(aad) },
        key, raw.slice(12));
    } catch (e) {
      throw new WrongPasswordError();
    }
    return new TextDecoder().decode(plain);
  }

  /**
   * Decrypt `base64(iv[12] || ciphertext+tag)` and parse the plaintext as JSON.
   * @param {CryptoKey} key Key from {@link deriveKey}.
   * @param {string} blobB64 The encrypted blob.
   * @param {string} aad Additional authenticated data (UTF-8) the blob was bound to.
   * @returns {Promise<object>} The parsed JSON.
   * @throws {WrongPasswordError} If authentication fails.
   */
  async function decryptJson(key, blobB64, aad) {
    return JSON.parse(await decryptText(key, blobB64, aad));
  }

  /**
   * Decode a mesh produced by `encode_mesh`: vertex = min + q * scale per axis.
   * @param {{min:number[], scale:number[], positions:string, indices:string}} enc Encoded mesh.
   * @returns {{positions: Float32Array, indices: Uint32Array}} Vertex positions (V*3) and triangle indices (F*3).
   */
  function decodeMesh(enc) {
    const pb = b64ToBytes(enc.positions);
    const ib = b64ToBytes(enc.indices);
    // Copy into fresh aligned buffers; DataView keeps the little-endian layout explicit.
    const pv = new DataView(pb.buffer, pb.byteOffset, pb.byteLength);
    const positions = new Float32Array(pb.byteLength / 2);
    for (let i = 0; i < positions.length; i++) {
      const k = i % 3;
      positions[i] = enc.min[k] + pv.getUint16(2 * i, true) * enc.scale[k];
    }
    const iv = new DataView(ib.buffer, ib.byteOffset, ib.byteLength);
    const indices = new Uint32Array(ib.byteLength / 4);
    for (let i = 0; i < indices.length; i++) indices[i] = iv.getUint32(4 * i, true);
    return { positions, indices };
  }

  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const norm = (a) => Math.sqrt(dot(a, a));
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];

  /**
   * Angle between two vectors.
   * @param {number[]} u First vector.
   * @param {number[]} v Second vector.
   * @returns {number} Angle in degrees, in [0, 180].
   */
  function angleDeg(u, v) {
    const c = Math.min(1, Math.max(-1, dot(u, v) / (norm(u) * norm(v))));
    return Math.acos(c) * 180 / Math.PI;
  }

  /**
   * Orthogonally project a point onto a plane.
   * @param {number[]} p Point.
   * @param {number[]} planePoint Any point on the plane.
   * @param {number[]} normal Plane normal (need not be unit length).
   * @returns {number[]} The projected point.
   */
  function projectOntoPlane(p, planePoint, normal) {
    const t = dot(sub(p, planePoint), normal) / dot(normal, normal);
    return [p[0] - t * normal[0], p[1] - t * normal[1], p[2] - t * normal[2]];
  }

  /**
   * Sample a circular arc about `center` in the plane spanned by `from` and `to`, sweeping the
   * shorter way from the `from` direction to the `to` direction.
   * @param {number[]} center Arc centre.
   * @param {number[]} from Direction of the first endpoint (not necessarily unit).
   * @param {number[]} to Direction of the last endpoint (not necessarily unit).
   * @param {number} radius Arc radius.
   * @param {number} [n=32] Number of segments; n+1 points are returned.
   * @returns {number[][]} Points from `center + radius*from_hat` to `center + radius*to_hat`.
   */
  function arcPoints(center, from, to, radius, n = 32) {
    const nf = norm(from);
    const u = from.map((x) => x / nf);
    const d = dot(to, u);
    const wv = [to[0] - d * u[0], to[1] - d * u[1], to[2] - d * u[2]];
    const nw = norm(wv);
    const theta = angleDeg(from, to) * Math.PI / 180;
    // Parallel/antiparallel directions leave the arc's plane undefined. Then w is the zero vector, so
    // every point lies on the line through `center` along `from`: for parallel inputs (theta = 0) all
    // points coincide at center + radius·u; for antiparallel ones (theta = pi) they run straight from
    // center + radius·u through the centre to center − radius·u. No perpendicular is invented.
    const w = nw > 1e-12 ? wv.map((x) => x / nw) : [0, 0, 0];
    const pts = [];
    for (let i = 0; i <= n; i++) {
      const t = theta * i / n;
      const c = Math.cos(t), s = Math.sin(t);
      pts.push([0, 1, 2].map((k) => center[k] + radius * (c * u[k] + s * w[k])));
    }
    return pts;
  }

  const api = { deriveKey, decryptText, decryptJson, WrongPasswordError, decodeMesh, angleDeg, projectOntoPlane, arcPoints };
  globalThis.NakoCore = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})();
