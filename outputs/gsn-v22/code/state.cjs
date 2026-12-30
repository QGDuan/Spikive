'use strict';
// Real, uncensored receiver population for each train prompt. No held-out images.
const dir=process.argv[2],fs=require('node:fs'),assert=require('node:assert/strict');
const {field}=require('../../gsn-v20/code/field20.cjs');
const {m,make}=field(dir);
const u=make(m.methods.U20);
const fd=fs.openSync(dir+'/state','wx'),q=fs.openSync(dir+'/contact','wx');
const stamps=new Uint16Array(m.n);
let totals=[];
for(const s of m.train){
  const a=u.net.predict(s);
  const j=a.ids;
  stamps.fill(0);
  let t=0,core=1+a.events.same+a.events.cross;
  assert.equal(core+a.events.terminal,j.length);
  for(let k=0;k<core;k++){
    while(a.waves[t]<=k)t++;
    stamps[j[k]]=t+1;
  }
  for(let k=core;k<j.length;k++)stamps[j[k]]=65535;
  fs.writeFileSync(fd,Buffer.from(stamps.buffer));
  fs.writeFileSync(q,u.net.contact(s));
  totals.push({s,core,steps:t,...a.events});
}
fs.closeSync(q);fs.closeSync(fd);u.validate();
fs.writeFileSync(dir+'/summary.json',JSON.stringify(totals));
