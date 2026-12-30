'use strict';
// Change units of the ENTIRE resting potential and the current ceiling. The
// extracted coordinates B or W alone do not have a privileged physical unit.
const fs=require('node:fs'),assert=require('node:assert/strict'),p=require('node:path');
const entry=require.resolve('../code/gate19.cjs'),orig=fs.readFileSync(entry,'utf8');
const anchor='  const mod={exports:{}};';
assert.equal(orig.split(anchor).length,2);
const hook=`  edit('const ceiling=base+Math.max(0,gain+deltaG);','const ceiling=2*base+2*Math.max(0,gain+deltaG);');
  edit('ceiling>0 ? -base/ceiling','ceiling>0 ? -2*base/ceiling');`;
const factory={exports:{}};
new Function('module','require',orig.replace(anchor,hook+'\n'+anchor))(factory,require('node:module').createRequire(entry));
const {field,sha}=require('../code/field19.cjs');
require.cache[entry].exports.patch=factory.exports.patch;
const {m,make}=field(process.argv[2]),net=make(m.methods.U19);
const ref=JSON.parse(fs.readFileSync(p.join(__dirname,'../metrics/proof/'+m.scene+'_'+m.teacher+'_U19.json')));
let fired=0,touched=0,stops=0;
for(const row of ref.trace.rec){
  const out=net.predict(row.seed);
  assert.equal(sha(out.ids),row.sha);
  for(const k of ['same','cross','stop','wait','events','touched','terminal','aliases'])assert.equal(out.events?.[k],row[k]);
  fired+=row.same+row.cross;touched+=row.touched;stops+=row.stop
}
net.validate();
fs.writeFileSync(process.argv[2]+'/check.json',JSON.stringify({scene:m.scene,teacher:m.teacher,clicks:ref.trace.rec.length,touched,stops,fired}));

