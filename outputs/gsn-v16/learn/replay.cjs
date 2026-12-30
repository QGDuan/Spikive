/* Dev only. Feed learned addresses on the U14 graph with original timing. */
'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const v14=path.resolve(__dirname,'../../gsn-v14');
const sha=a=>crypto.createHash('sha256').update(a).digest('hex');
const [s,t,dir,seeds,...tags]=process.argv.slice(2);
const tag=s+'_'+t;
const lib=require(v14+'/ray/decode12.js');
const target=v14+'/code/web12.cjs',src=fs.readFileSync(target,'utf8')+'\nmodule.exports=base;';
const local={exports:{}};
new Function('module','__dirname','require',src)(local,path.dirname(target),require);
const adj=local.exports(s).graph.adj;
const m=JSON.parse(fs.readFileSync(v14+'/ply/'+s+'/'+t+'.json'));
const data=JSON.parse(fs.readFileSync(seeds));
for(const k of ['scene','teacher','feature_sha','ply_sha','n'])assert.equal(data[k],m[k]);
const n=m.n,xyz=new Float32Array(n*3),f=new Float32Array(n*32);
const raw=fs.readFileSync(v14+'/ply/'+s+'/'+t+'.ply');
for(let i=0;i<n;i++){
 const p=i*440+m.header;
 for(let k=0;k<3;k++)xyz[3*i+k]=raw.readFloatLE(p+4*k);
 for(let k=0;k<32;k++)f[32*i+k]=raw.readFloatLE(p+244+4*k);
}
const tm=JSON.parse(fs.readFileSync(v14+'/models/time12/'+tag+'.json'));
const end=JSON.parse(fs.readFileSync(v14+'/models/end14/'+tag+'.json'));
assert.equal(sha(adj),tm.adj_sha);assert.equal(sha(f),m.feature_sha);
assert.equal(sha(xyz),tm.xyz_sha);assert.equal(m.feature_sha,tm.feature_sha);
assert.equal(m.feature_sha,end.feature);assert.equal(end.adj,tm.adj_sha);
for(let i=0;i<f.length;i+=32){
 let l=0;for(let k=0;k<32;k++)l+=f[i+k]**2;
 if(l>0){const r=1/Math.sqrt(l);for(let k=0;k<32;k++)f[i+k]*=r}
}
for(const key of tags){
 const b=fs.readFileSync(dir+'/'+key+'.idx'),codes=new Uint16Array(b.buffer,b.byteOffset,b.byteLength/2);
 const W=new Uint8Array(fs.readFileSync(dir+'/'+key+'.gain'));
 const model=lib.makePure11({n,adj,xyz,codes,W,weights:tm.w,read14:end.sphere},f,'learned-odds');
 const dest=fs.openSync(dir+'/'+key+'.bin','w'),stats=[];
 for(const {seed} of data.rows) {
   const begin=performance.now(),p=model.predict(seed),ms=performance.now()-begin;
   const {ids,waves,events}=p;
   if(seed>=0)assert.equal(seed,ids[0]);
   fs.writeFileSync(dest,ids);
   stats.push({seed,ms,n:ids.length,waves:waves.length,...events});
 }
 fs.closeSync(dest);
 fs.writeFileSync(dir+'/'+key+'.json',JSON.stringify(stats));
}
