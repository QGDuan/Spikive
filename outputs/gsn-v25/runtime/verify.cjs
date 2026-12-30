'use strict';
// Offline reproducibility audit only. The runtime has no dependency on these records.
const path=require('node:path'),crypto=require('node:crypto'),assert=require('node:assert/strict');
const {openField}=require('./spikive.cjs');
const k=process.argv[2],rec=require('../metrics/events/'+k+'_F25.json');
const f=openField(path.join(__dirname,'fields/'+k+'.gsn'),path.join(__dirname,'../../gsn-v14/ply/',rec.scene,rec.teacher+'.ply'));
for (const r of rec.out){
 const a=f.click(r.seed);
 assert.equal(crypto.createHash('sha256').update(a.ids).digest('hex'),r.ids);
 assert.deepEqual(a.waves,r.waves);assert.deepEqual(a.events,r.ev)
}
console.log(k,rec.out.length,'ok');
