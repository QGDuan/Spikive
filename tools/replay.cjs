'use strict';
// Verify ordered members AND bitmaps, including the original physical prompt.
const {load,spec} = require('../model.cjs');
const path = require('node:path'), fs = require('node:fs');
const assert = require('node:assert/strict');
const sha = bytes => require('node:crypto').createHash('sha256').update(bytes).digest('hex');
const archive = path.join(process.env.SPIKIVE_ROOT || path.resolve(__dirname, '..'),
  'outputs', 'spikive-01-direct', 'runtime');
const arm = spec.raw_score_key || spec.name;
async function sceneTest(scene) {
  const {net,packet} = await load(scene);
  const ref = JSON.parse(fs.readFileSync(path.join(archive,scene+'.json')));
  assert.equal(ref.scene,scene);
  assert.equal(ref.n,net.n);
  assert.equal(ref.arms[arm].packet,packet);
  const rows = ref.rows.filter(r=>r.arm===arm);
  assert(rows.length);
  for (const r of rows) {
    const y = net.predict(r.seed);
    const mask = Buffer.alloc(Math.ceil(net.n/8));
    for(const j of y.ids) mask[j>>3] |= 128>>(j&7);
    assert.equal(y.ids[0],r.seed);
    assert.equal(r.selected,y.ids.length);
    assert.equal(r.sha,sha(y.ids));
    assert.equal(r.member,sha(mask));
    for(const [key,value] of Object.entries(y.events)) assert.equal(value,r[key],key);
  }
  return rows.length;
}
(async()=>{
  const selected=process.argv.slice(2);
  const scenes=selected.length ? selected : fs.readdirSync(archive)
    .filter(s=>/^[\w-]+\.json$/.test(s)).map(f=>f.slice(0,-5)).sort();
  let count=0;
  for(const s of scenes) {
    count+=await sceneTest(s);
    global.gc?.();
  }
  if(!selected.length){assert.equal(scenes.length,28);assert.equal(count,465);}
  console.log(JSON.stringify({branch:spec.name,scenes:scenes.length,clicks:count,ordered:true,bitmaps:true,events:true}));
})().catch(e=>{console.error(e);process.exitCode=1;});
