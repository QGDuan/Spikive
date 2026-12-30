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
const out=P.join(D,'spikive-01-direct','diagnostic','replay');
function bits(ids,n){const m=Buffer.alloc(Math.ceil(n/8));for(const j of ids)m[j>>3]|=128>>(j&7); return m}
async function run(s){
 const p=E+'/training/'+s+'/',base=json(p+'base.json'),{n}=base;
 const f=file(p+'f.f32',Float32Array,base.f),adj=file(p+'adj.u32',Uint32Array,base.adj),xyz=file(p+'xyz.f32',Float32Array,base.xyz);
 const original=json(C+'/runtime/'+s+'.json');
 assert.equal(original.worker,worker);
 const desc=packs['v0.1-m'][s];
 assert.deepEqual(desc,json(C+'/net/'+s+'.json'));
 assert.equal(desc.featureSha,base.f);assert.equal(desc.xyzSha,base.xyz);assert.equal(desc.adjSha,base.adj);
 const link=await lib.loadJoint01(desc,()=>{});
 const d=link.direct01;
 for(const [k,v]of Object.entries(d))assert.equal(sha(v),desc.fields[k]);
 if(desc.shared)for(const k of ['xyz','adj','f'])assert.equal(sha(link[k]),base[k]);
 const noHistory={...d,params:d.params.slice()};
 assert(d.params[2]>0);noHistory.params[2]=0;
 for(let k=0;k<d.params.length;k++)if(k!==2)assert.equal(noHistory.params[k],d.params[k]);
 const full=lib.makeDirect01({n,xyz,adj,direct01:d},f),zero=lib.makeDirect01({n,xyz,adj,direct01:noHistory},f);
 const outdir=P.join(out,s);fs.mkdirSync(outdir,{recursive:true});
 const log=[];
 for(const [batch,byScene]of Object.entries(seeds)){
    const blocks={first:[],rho0:[],full:[]};
    for(const [i,seed] of byScene[s].entries()){
       const r=full.predict(seed),z=zero.predict(seed);
       const old=original.rows.find(v=>v.arm==='V0.1-M'&&v.batch===batch&&v.i===i);
       assert.equal(r.ids[0],seed);assert.equal(old.seed,seed);
       assert.equal(sha(r.ids),old.sha);assert.equal(old.selected,r.ids.length);
       for(const [k,v]of Object.entries(r.events))assert.equal(v,old[k]);
       const cnt=r.events.first+1,cut=r.ids.subarray(0,cnt);
       assert.equal(cnt,r.waves[1]);assert.equal(cnt,z.events.first+1);
       assert.equal(sha(cut),sha(z.ids.subarray(0,cnt)));assert.equal(z.events.cross,0);
       const u=bits(cut,n),a=bits(r.ids,n),b=bits(z.ids,n);
       assert.equal(sha(a),old.member);
       for(let k=0;k<a.length;k++)assert.equal(u[k]&a[k]&b[k],u[k]);
       if(!r.events.cross)assert.equal(sha(z.ids),sha(r.ids));
       blocks.full.push(a);blocks.rho0.push(b);blocks.first.push(u);
       log.push({batch,scene:s,i,seed,n,worker,packet:desc.sha,rho:d.params[2],first:cnt,full:r.ids.length,rho0:z.ids.length,cross:r.events.cross,full_sha:sha(a),prefix_sha:sha(u),zero_sha:sha(b)});
    }
    for(const [k,v]of Object.entries(blocks))fs.writeFileSync(P.join(outdir,batch+'.'+k+'.bin'),Buffer.concat(v));
 }
 assert.equal(sha(d.params),desc.fields.params);
 fs.writeFileSync(P.join(outdir,'record.json'),JSON.stringify(log,null,1));
 console.log(s,log.length)
}
(async()=>{for(const s of process.argv.slice(2)){await run(s);global.gc?.()}})().catch(e=>{console.error(e);process.exitCode=1});
