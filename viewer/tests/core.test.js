'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fx = require('./fixture.js');
const C = require('../core.js');

test('decrypts the Python fixture and decodes its mesh', async () => {
  const key = await C.deriveKey(fx.password, fx.saltB64, fx.iterations);
  const obj = await C.decryptJson(key, fx.blobB64, fx.aad);
  assert.equal(obj.hello, 'world');
  assert.equal(obj.n, 3);
  const m = C.decodeMesh(obj.mesh);
  assert.deepEqual(Array.from(m.indices), fx.faces.flat());
  const tol = Math.max(...obj.mesh.scale) / 2 + 1e-6;
  fx.vertices.forEach((v, i) => v.forEach((c, k) =>
    assert.ok(Math.abs(m.positions[3 * i + k] - c) <= tol)));
});

test('wrong password rejects with WrongPasswordError', async () => {
  const key = await C.deriveKey('nope', fx.saltB64, fx.iterations);
  await assert.rejects(C.decryptJson(key, fx.blobB64, fx.aad), C.WrongPasswordError);
});

test('wrong AAD rejects with WrongPasswordError', async () => {
  const key = await C.deriveKey(fx.password, fx.saltB64, fx.iterations);
  await assert.rejects(C.decryptJson(key, fx.blobB64, 'other'), C.WrongPasswordError);
});

test('angleDeg', () => {
  assert.equal(C.angleDeg([1, 0, 0], [0, 1, 0]), 90);
  assert.ok(Math.abs(C.angleDeg([1, 0, 0], [-1, 0, 0]) - 180) < 1e-9);
});

test('projectOntoPlane removes the normal component', () => {
  const p = C.projectOntoPlane([1, 2, 3], [0, 0, 1], [0, 0, 2]);
  assert.deepEqual(p, [1, 2, 1]);
});

test('arcPoints endpoints lie along from and to at radius', () => {
  const c = [1, 1, 1];
  const pts = C.arcPoints(c, [1, 0, 0], [0, 1, 0], 5, 16);
  const near = (a, b) => a.every((x, i) => Math.abs(x - b[i]) < 1e-9);
  assert.equal(pts.length, 17);
  assert.ok(near(pts[0], [6, 1, 1]));
  assert.ok(near(pts[16], [1, 6, 1]));
  pts.forEach(p => assert.ok(Math.abs(Math.hypot(p[0] - 1, p[1] - 1, p[2] - 1) - 5) < 1e-9));
});

test('decryptText returns the raw plaintext (for the non-JSON password check token)', async () => {
  const key = await C.deriveKey(fx.password, fx.saltB64, fx.iterations);
  const text = await C.decryptText(key, fx.blobB64, fx.aad);
  assert.deepEqual(JSON.parse(text), fx.payload);
  const bad = await C.deriveKey('nope', fx.saltB64, fx.iterations);
  await assert.rejects(C.decryptText(bad, fx.blobB64, fx.aad), C.WrongPasswordError);
});
