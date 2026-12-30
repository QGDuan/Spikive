'use strict';
// Standalone loader for this source branch. The browser worker is unmodified.
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const { createHash } = require('node:crypto');
const { inflateSync } = require('node:zlib');
const registry = require('./versions/models.json');
const spec = registry.versions[0];
assert.equal(registry.versions.length, 1);
assert.equal(spec.name, 'V0.1');
assert.equal(spec.decoder, 'v0.1');
const worker = require('./outputs/gsn-v01-direct-release/ray/worker29.js');
const root = path.resolve(process.env.SPIKIVE_ROOT || __dirname);
const data = path.resolve(process.env.SPIKIVE_DATA || path.join(root, 'data'), 'spikive-0');
const json = file => JSON.parse(fs.readFileSync(file, 'utf8'));
const sha = buf => createHash('sha256').update(buf).digest('hex');
function tensor(file, Type, hash, length) {
  const bytes = fs.readFileSync(file);
  assert.equal(bytes.length, length * Type.BYTES_PER_ELEMENT, path.basename(file));
  assert.equal(sha(bytes), hash, path.basename(file));
  return new Type(bytes.buffer, bytes.byteOffset, length);
}
function physical(scene) {
  if (!/^[a-z0-9_-]+$/i.test(scene)) throw new Error('Invalid scene ID');
  const dir = path.join(data, 'training', scene);
  const meta = json(path.join(dir, 'base.json'));
  const n = meta.n;
  assert.equal(meta.scene, scene);
  assert(Number.isSafeInteger(n) && n > 0 && n < 1048576);
  const xyz = tensor(path.join(dir, 'xyz.f32'), Float32Array, meta.xyz, n * 3);
  const f = tensor(path.join(dir, 'f.f32'), Float32Array, meta.f, n * 32);
  const adj = tensor(path.join(dir, 'adj.u32'), Uint32Array, meta.adj, n * 12);
  return { n, xyz, f, adj, meta };
}

const web = path.join(root, 'outputs', registry.release, 'ray');
global.W10read = async function readPacket(d, folder) {
  assert.equal(folder, 'joint01/');
  const buf = Buffer.concat(d.parts.map(name => {
    assert(/^[\w-]+\.bin$/.test(name));
    return fs.readFileSync(path.join(web, folder, name));
  }));
  assert.equal(sha(buf), d.sha);
  assert.equal(buf.length, d.packed);
  return inflateSync(buf, { maxOutputLength: d.raw });
};
async function load(scene) {
  const { n, f, xyz, adj, meta } = physical(scene);
  const src = fs.readFileSync(path.join(web, 'joint01.js'), 'utf8').trim();
  const index = JSON.parse(src.slice(src.indexOf('=')+1).replace(/;$/, ''));
  const desc = index[spec.decoder]?.[scene];
  assert(desc, 'Missing variant in release index');
  assert.equal(desc.version, spec.decoder);
  assert.equal(desc.scene, scene);
  assert.equal(desc.n, n);
  assert.equal(desc.featureSha, meta.f);
  assert.equal(desc.xyzSha, meta.xyz);
  const link = await worker.loadJoint01(desc, () => {});
  if (desc.shared) {
    for (const k of ['xyz','adj','f']) assert.equal(sha(link[k]), meta[k]);
  }

  assert.equal(desc.mode, 'joint01');
  assert(!link.direct01 && link.codes && link.W && link.beta01);
  const net = worker.makePure11({ n, xyz, adj, ...link }, f, 'learned-odds');
  return { net, packet: desc.sha };
}

async function main(args) {
  if (!args.length) {
    console.log(JSON.stringify(spec, null, 2));
    return;
  }
  if (args.length !== 2 || !/^\d+$/.test(args[1])) {
    throw new Error('Usage: node model.cjs SCENE SEED');
  }
  const [scene, id] = args;
  const { net, packet } = await load(scene);
  const seed = Number(id);
  assert(Number.isSafeInteger(seed) && seed >= 0 && seed < net.n);
  const out = net.predict(seed);
  console.log(JSON.stringify({ name:spec.name, scene, seed, packet, count:out.ids.length,
    idsSha256:sha(out.ids), waves:out.waves, events:out.events }));
}
module.exports = { load, spec };
if (require.main === module) main(process.argv.slice(2)).catch(e => {console.error(e);process.exitCode=1;});
