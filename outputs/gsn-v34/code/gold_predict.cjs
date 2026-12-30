'use strict';
const _spRoot = process.env.SPIKIVE_ROOT || require('node:path').resolve(__dirname,'../../..');
const _spData = process.env.SPIKIVE_DATA || _spRoot + '/data';
const fs=require('fs'),path=require('path'),z=require('zlib'),A=require('assert/strict'),sha=x=>require('crypto').createHash('sha256').update(x).digest('hex');
const H=path.resolve(__dirname,'..'),s=process.argv[2],tag='d_'+s,T=(_spData+'/gsn-v34'),f=T+'/fit/'+tag+'/',d=H+'/gold/paired/'+s+'/',old=H+'/../gsn-v33/current/'+tag+'/';
const rd=p=>JSON.parse(fs.readFileSync(p)),lib=require(H+'/../gsn-v14/ray/decode12.js');
function data(p,Type){const v=fs.readFileSync(p);return new Type(v.buffer,v.byteOffset,v.length/Type.BYTES_PER_ELEMENT)}
const mat=(k,Type)=>data(f+k,Type);
const [archive,refit]=rd(H+'/w14/check/'+tag+'.json'),[lift]=rd(H+'/w14/lift_fit/'+tag+'.json');
const n=archive.n,t={n,xyz:mat('xyz',Float32Array),adj:mat('adj',Uint32Array),codes:mat('codes',Uint16Array),W:mat('W',Uint8Array)};
const ref=fs.existsSync(old+'surface.i32')?data(old+'surface.i32',Int32Array):Int32Array.from({length:n},(_,i)=>i);
const keys=fs.existsSync(old+'seed_w14.i32')?data(old+'seed_w14.i32',Int32Array):ref;
const results={};
function output(arm,mode,F,param){
 const src=rd(d+arm+'.json'),hits=src.hit,parent=arm==='v33'?ref:mat('dense.parent',Int32Array),seeds=arm==='v33'?keys:data(H+'/parts/'+tag+'/seed_w14.i32',Int32Array);
 A.equal(parent.length,seeds.length);
 const net=lib.makePure11({...t,weights:param.gate,read14:param.sphere},F,'learned-odds');net.finish();
 if(mode==='base')A.equal(sha(net.d.local),rd(H+'/identity/gsn-v34/'+tag+'.json').live);
 const rows=[],b=Buffer.alloc(Math.ceil(n/8)*hits.length);
 for(const [q,h]of hits.entries()){
  const id=h<0?-1:seeds[h];let mark={q,h,id,n:0};
  if(id>=0){
   const r=net.predict(id),ix=Math.ceil(n/8)*q;A.equal(r.ids[0],id);
   for(const u of r.ids)b[ix+(u>>3)]|=128>>(u&7);
   mark={q,h,id,n:r.ids.length,ids:sha(r.ids),...r.events};
  }
  rows.push(mark)
 }
 const name=arm+'_'+mode,zip=z.deflateSync(b,{level:3});fs.writeFileSync(d+name+'.z',zip);
 results[name]={n,rows,arm,hash:sha(zip),F:sha(F),graph:sha(net.d.local),parent:sha(parent),seeds:sha(seeds),optical:src.sha}
}
output('v33','base',mat('f',Float32Array),archive);
output('v34','base',mat('f',Float32Array),archive);
output('v34','renew',mat('new.f',Float32Array),archive);
output('v34','relift',mat('lift.base',Float32Array),lift);
fs.writeFileSync(d+'lock',JSON.stringify(results));fs.renameSync(d+'lock',d+'sealed.json');console.log(s,results.v34_base.rows.length,'sealed')
