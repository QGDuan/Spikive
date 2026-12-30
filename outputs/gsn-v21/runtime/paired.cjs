'use strict';
// Two decoders alive together in one process, same weight bytes and exact same rays.
// Alternate AB/BA at each click. No mask is supplied to either engine.
const fs=require('node:fs'),assert=require('node:assert/strict');
const dirs=process.argv[2],spec=JSON.parse(fs.readFileSync(dirs+'/paired.json'));
const original=require('./once.cjs').open,native=require('./native.cjs').open;
const engines={},init=spec.swap?['native','original']:['original','native'];
for (const id of init) engines[id]=(id==='original'?original:native)(dirs,'U21');
const rows=[];
for(let pass=0;pass<2;pass++){
  for(let i=0;i<spec.rays.length;i++){
    const q=spec.rays[i],order=!!((i+pass+spec.swap)&1);
    const a=order?'native':'original',b=order?'original':'native';
    const x=engines[a].query(q),y=engines[b].query(q);
    for(const k of ['seed','ids_sha','count','events','waves'])assert.deepEqual(x[k],y[k]);
    rows.push({pass,idx:i,first:a,[a]:x,[b]:y});
  }
}
for(const k of init)engines[k].verify();
fs.writeFileSync(dirs+'/paired-output.json',JSON.stringify(rows))
