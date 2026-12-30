'use strict';
const _spRoot = process.env.SPIKIVE_ROOT || require('node:path').resolve(__dirname,'../../..');
const _spData = process.env.SPIKIVE_DATA || _spRoot + '/data';
// Execute the same packet loader and event loop shipped in the local workbench.
const fs=require('node:fs'),P=require('node:path'),assert=require('node:assert/strict'),zlib=require('node:zlib');
const C=P.resolve(__dirname,'..'),N=P.resolve(C,'../spikive-0'),S=P.resolve(C,'../gsn-v01-direct-release/ray'),D=process.env.SPIKIVE_DATA||(_spData),E=D+'/spikive-0';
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
 const out=D+'/spikive-01-direct/responses/'+s,record={scene:s,n,worker,arms:{},rows:[]};
 const original=json(N+'/runtime/'+s+'.json');
 fs.mkdirSync(out,{recursive:true});
 async function predict(arm){
   let link,packet=null;
   if(arm==='V0.0'){
     const q=E+'/with-mask/'+s+'/',source=json(q+'meta.json');
     link={codes:file(q+'codes.u16',Uint16Array,source.codes),W:file(q+'W.u8',Uint8Array,source.W),weights,read14};
   }else{
     const desc=packs[arm.toLowerCase()][s];
     assert.equal(desc.featureSha,base.f);assert.equal(desc.xyzSha,base.xyz);
     assert.equal(desc.n,n);assert.equal(desc.scene,s);assert.equal(desc.version,arm.toLowerCase());
     packet=desc.sha;link=await lib.loadJoint01(desc,()=>{});
     if(desc.shared)for(const k of ['xyz','adj','f'])assert.equal(sha(link[k]),base[k]);
     if(arm==='V0.1-M'){
       assert.equal(desc.adjSha,base.adj);
       assert.deepEqual(desc,json(C+'/net/'+s+'.json'));
       assert(!link.codes&&!link.W&&link.direct01);
       for(const [k,v] of Object.entries(link.direct01))assert.equal(sha(v),desc.fields[k])
     }else{
       const ab=arm==='V0.1'?'U':'M';
       assert.deepEqual(desc,{...json(N+'/net/'+ab+'/'+s+'.json'),version:arm.toLowerCase()})
     }
   }
   const net=link.direct01?lib.makeDirect01({n,xyz,adj,...link},f):lib.makePure11({n,xyz,adj,...link},f,'learned-odds');
   record.arms[arm]={packet,stats:net.stats};
   for(const [batch,byScene] of Object.entries(seeds)){
     const chunks=[];
     for(const [i,seed]of byScene[s].entries()){
       const u=process.cpuUsage(),t=performance.now(),y=net.predict(seed),ms=performance.now()-t,du=process.cpuUsage(u);
       const mask=Buffer.alloc(Math.ceil(n/8));for(const j of y.ids)mask[j>>3]|=128>>(j&7);
       assert.equal(y.ids[0],seed);assert.equal(y.events.same+y.events.cross+y.events.terminal+1,y.ids.length);
       const r={batch,scene:s,i,seed,arm,selected:y.ids.length,sha:sha(y.ids),member:sha(mask),ms,cpu_ms:(du.system+du.user)/1000,propagate_ms:y.propagateMs,anchor_ms:y.anchorMs,waves:y.waves.length,...y.events};
       if(arm!=='V0.1-M'){
         const legacy=arm==='V0.0-WB'?'V0.1-M':arm;
         const expected=original.rows.find(v=>v.arm===legacy&&v.batch===batch&&v.i===i);
         for(const k of ['seed','member','sha','selected'])assert.equal(r[k],expected[k],s+' '+k)
       }else{
         assert.equal(r.first,y.waves[1]-1);
         assert.equal(r.selected+r.stop+r.wait,n);assert.equal(r.touched,n-1);
         if(!i)assert.equal(r.sha,sha(net.predict(seed).ids))
       }
       record.rows.push(r);chunks.push(mask)
     }
     if(arm==='V0.1-M')fs.writeFileSync(P.join(out,batch+'.bin'),Buffer.concat(chunks))
   }
 }
 const arms=['V0.0','V0.1','V0.0-WB','V0.1-M'];
 for(let j=0;j<arms.length;j++){await predict(arms[(all.indexOf(s)+j)%arms.length]);global.gc?.()}
 const path=C+'/runtime/'+s+'.json';fs.mkdirSync(P.dirname(path),{recursive:true});
 fs.writeFileSync(path+'.tmp',JSON.stringify(record,null,1));fs.renameSync(path+'.tmp',path);
 console.log(s,record.rows.length)
}
(async()=>{for(const s of process.argv.slice(2)){assert(all.includes(s));await run(s);global.gc?.()}})().catch(e=>{console.error(e);process.exitCode=1});
