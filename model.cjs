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
assert.equal(spec.name, 'V0.3');
assert.equal(spec.decoder, 'v0.3');
const worker = require('./outputs/gsn-v02-budget-release/ray/worker29.js');
const {predictMany29}=require('./outputs/gsn-v02-budget-release/ray/multi29.js');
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
async function load(scene, basis = 'w14') {
  const { n, f, xyz, adj, meta } = physical(scene);
  const catalog = json(path.join(root, 'outputs', 'spikive-w14-budget', 'catalog.json'));
  const {resolve} = require('./outputs/spikive-w14-budget/code/budget14.js');
  const desc = resolve(catalog[scene],spec.decoder,'matched',basis);
  assert.equal(desc.version, spec.decoder);
  assert.equal(desc.scene, scene);
  assert.equal(desc.n, n);
  assert.equal(desc.featureSha, meta.f);
  assert.equal(desc.xyzSha, meta.xyz);
  assert.equal(desc.adjSha, meta.adj);
  const link = await worker.loadJoint01(desc, () => {});
  if (desc.shared) for (const k of ['xyz','adj','f']) assert.equal(sha(link[k]), meta[k]);
  const w = link.budget;
  assert.equal(w.slice(5,8).some(Boolean),spec.joint);
  assert.equal(w.slice(40).some(Boolean),spec.mlp);
  assert.equal(w.slice(8,40).some((x,k)=>k%4===2 && !!x),spec.attention);
  const net = worker.makePure11({ n, xyz, adj, ...link }, f, 'learned-odds');
  function predict(prompts) {
    if(!Array.isArray(prompts)||!prompts.length||!prompts.some(x=>x.label===1)||
       !prompts.every(({id,label})=>Number.isSafeInteger(id)&&id>=0&&id<n&&(label===1||label===0))){
      throw new RangeError('Expected one or more signed 3D seeds, including a positive seed');
    }
    return predictMany29(net,prompts);
  }
  return { net, packet:desc.sha, graph:desc.graph.sha, parameters:desc.param.sha, predict };
}
async function main(args) {
  if (!args.length) return console.log(JSON.stringify(spec, null, 2));
  if (args.length < 2 || args.length > 3 || !/^\d+(?:,[+-]?\d+)*$/.test(args[1])) {
    throw new Error('Usage: node model.cjs SCENE SEED[,+SEED,-SEED] [w14|clean]');
  }
  const [scene, ids, basis='w14'] = args;
  const {packet,predict} = await load(scene,basis);
  const clicks = ids.split(',').map(value=>({id:Math.abs(Number(value)),label:Number(!value.startsWith('-'))}));
  const out = predict(clicks);
  console.log(JSON.stringify({ name:spec.name, scene, clicks, basis, packet, count:out.ids.length,
    idsSha256:sha(out.ids), waves:out.waves, events:out.events }));
}
module.exports = { load, spec };
if (require.main === module) main(process.argv.slice(2)).catch(e => {console.error(e);process.exitCode=1;});
