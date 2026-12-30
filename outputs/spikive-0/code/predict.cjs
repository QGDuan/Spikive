'use strict';
const _spRoot = process.env.SPIKIVE_ROOT || require('node:path').resolve(__dirname,'../../..');
const _spData = process.env.SPIKIVE_DATA || _spRoot + '/data';
// Execute the same packet loader and event loop shipped in the local workbench.
const fs=require('node:fs'),P=require('node:path'),assert=require('node:assert/strict'),zlib=require('node:zlib');
const N=P.resolve(__dirname,'..'),S=P.resolve(N,'../gsn-v0-1-release/ray'),E=(_spData+'/spikive-0');
const read=x=>fs.readFileSync(x),sha=x=>require('node:crypto').createHash('sha256').update(x).digest('hex'),json=x=>JSON.parse(read(x));
const lib=require(S+'/worker29.js'),worker=sha(read(S+'/worker29.js'));
const packs=JSON.parse(read(S+'/joint01.js').toString().trim().split('=',2)[1].slice(0,-1));
const seeds=Object.fromEntries(['main','confirm','clock'].map(k=>[k,json(N+'/judge/seeds/'+k+'.json')]));
const old=read(N+'/judge/orders.csv').toString().trim().split(/\r?\n/).slice(1).map(r=>r.split(','));
const all=Object.keys(seeds.main).sort();assert.equal(all.length,28);
global.W10read=async (d,folder)=>{
 const compressed=Buffer.concat(d.parts.map(k=>read(P.join(S,folder,k))));
 assert.equal(sha(compressed),d.sha);assert.equal(compressed.length,d.packed);
 return zlib.inflateSync(compressed)
};
function file(p,T,h){
 const b=read(p);assert.equal(sha(b),h,p);
 return new T(b.buffer,b.byteOffset,b.length/T.BYTES_PER_ELEMENT)
}
async function run(s){
 const p=E+'/training/'+s+'/',base=json(p+'base.json'),{n,weights,read14}=base;
 const f=file(p+'f.f32',Float32Array,base.f),adj=file(p+'adj.u32',Uint32Array,base.adj),xyz=file(p+'xyz.f32',Float32Array,base.xyz);
 const out=E+'/results/'+s,record={scene:s,n,worker,base,arms:{},rows:[]};
 fs.mkdirSync(out,{recursive:true});
 async function predict(arm){
   let payload,link,packet=null;
   if(arm==='V0.1'||arm==='V0.1-M'){
     const ab=arm==='V0.1'?'U':'M';
     const desc=packs[arm.toLowerCase()][s],r=json(N+'/fit/'+ab+'/'+s+'.json');
     assert.deepEqual(desc,json(N+'/net/'+ab+'/'+s+'.json'));
     assert.equal(desc.featureSha,base.f);assert.equal(desc.xyzSha,base.xyz);
     assert.equal(desc.n,n);assert.equal(desc.scene,s);assert.equal(desc.version,arm.toLowerCase());
     packet=desc.sha;link=await lib.loadJoint01(desc,()=>{});
     if(desc.shared)for(const k of ['xyz','adj','f'])assert.equal(sha(link[k]),base[k]);
     assert.equal(sha(link.W),r.W);assert.equal(sha(link.codes),r.codes);
     assert.deepEqual(link.weights,r.weights);assert.deepEqual(Array.from(link.beta01),r.beta01);
   }else{
     const q=E+(arm==='V0.0'?'/with-mask/':'/init/')+s+'/',source=json(q+'meta.json');
     const r=arm==='Direct'?json(N+'/fit/C/'+s+'.json'):null;
     const codes=file(q+'codes.u16',Uint16Array,source.codes);
     const W=file((r?E+'/fit/C/'+s+'/':q)+'W.u8',Uint8Array,r?r.W:source.W);
     link={codes,W,weights:r?r.weights:weights,read14,beta01:r?r.beta01:null};
     if(r){assert.equal(r.codes,source.codes);assert.equal(r.W0,source.W)}
   }
   assert.deepEqual(link.read14,read14);
   const net=lib.makePure11({n,xyz,adj,...link},f,'learned-odds');
   record.arms[arm]={codes:sha(link.codes),W:sha(link.W),packet,stats:net.stats};
   for(const [batch,byScene] of Object.entries(seeds)){
     const chunks=[];
     for(const [i,seed]of byScene[s].entries()){
       const u=process.cpuUsage(),t=performance.now(),y=net.predict(seed),ms=performance.now()-t,du=process.cpuUsage(u);
       const mask=Buffer.alloc(Math.ceil(n/8));for(const j of y.ids)mask[j>>3]|=128>>(j&7);
       assert.equal(y.ids[0],seed);assert.equal(y.events.same+y.events.cross+y.events.terminal+1,y.ids.length);
       const r={batch,scene:s,i,seed,arm,selected:y.ids.length,sha:sha(y.ids),member:sha(mask),ms,cpu_ms:(du.system+du.user)/1000,propagate_ms:y.propagateMs,anchor_ms:y.anchorMs,waves:y.waves.length,...y.events};
       if(arm==='V0.0'){
         const expected=old.find(a=>a[0]===batch&&a[1]===s&&+a[2]===i);
         assert.equal(+expected[3],seed);assert.equal(expected[5],r.sha,s+':'+batch+':'+i);assert.equal(expected[6],r.member)
       }
       record.rows.push(r);chunks.push(mask)
     }
     if(arm!=='V0.0')fs.writeFileSync(P.join(out,batch+'.'+arm+'.bin'),Buffer.concat(chunks))
   }
 }
 // Rotate order to balance warm-up costs.
 const arms=['V0.0','V0.1','V0.1-M','Init','Direct'];
 for(let j=0;j<5;j++){await predict(arms[(all.indexOf(s)+j)%5]);global.gc?.()}
 const path=N+'/runtime/'+s+'.json';fs.mkdirSync(P.dirname(path),{recursive:true});
 fs.writeFileSync(path+'.tmp',JSON.stringify(record,null,1));fs.renameSync(path+'.tmp',path);
 console.log(s,record.rows.length)
}
(async()=>{for(const s of process.argv.slice(2)){assert(all.includes(s));await run(s);global.gc?.()}})().catch(e=>{console.error(e);process.exitCode=1});
