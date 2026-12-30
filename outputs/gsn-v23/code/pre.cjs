'use strict';
const dir=process.argv[2],fs=require('node:fs'),assert=require('node:assert/strict');
const {field}=require('./field22.cjs');
const {m,make}=field(dir),u=make(m.methods.U22);
const fd=fs.openSync(dir+'/before','wx'),q=fs.openSync(dir+'/contact','wx');
let totals=[];
for(const s of m.train){
  const a=u.net.predict(s),j=a.ids,seen=u.net.contact(s);
  assert(j[0]===s);assert.equal(j.length,a.events.same+a.events.cross+a.events.terminal+1);
  fs.writeFileSync(fd,Buffer.from(j.buffer,j.byteOffset,j.byteLength));fs.writeFileSync(q,seen);
  totals.push({n:j.length,contact:a.events.touched+1,waves:a.waves,relay:a.events.relayed22||0,revoke:a.events.revoked22||0})
}
fs.closeSync(fd);fs.closeSync(q);u.validate();fs.writeFileSync(dir+'/summary.json',JSON.stringify(totals));

