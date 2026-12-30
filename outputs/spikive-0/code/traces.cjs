'use strict';
const _spRoot = process.env.SPIKIVE_ROOT || require('node:path').resolve(__dirname,'../../..');
const _spData = process.env.SPIKIVE_DATA || _spRoot + '/data';
// Insert read-only probes into the released W14 function. No thresholds or routing are changed.
const fs=require('fs'),P=require('path'),sha=a=>require('crypto').createHash('sha256').update(a).digest('hex'),assert=require('node:assert/strict');
const N=P.resolve(__dirname,'..'),O=P.dirname(N),E=(_spData+'/spikive-0'),base=O+'/gsn-v33s-release/ray/worker29.js';
const json=f=>JSON.parse(fs.readFileSync(f)),arm=process.argv[2];
assert(['U','M'].includes(arm));
function file(p,T,h){
 const b=fs.readFileSync(p);
 if(h)assert.equal(sha(b),h);
 return new T(b.buffer,b.byteOffset,b.length/T.BYTES_PER_ELEMENT)
}
let src=fs.readFileSync(base,'utf8');
for(let [before,after] of [
 ['post[c]=1','post[c]=1;rec.winners=Array.from(winners);rec.scores=Array.from(scores)'],
 ['const events=gate.stats();','rec.candidates=readout14.slice(0,num14);rec.z=z;rec.cut=cut;const events=gate.stats();'],
 ['let state;','if(rec.chosen[j]){rec.edges.push(id,j,t,k-row[id],w);rec.post[j]=post[codes[j]];rec.p[j]=cached[j];rec.h[j]=memory14[j]};let state;'],
]){assert.equal(src.split(before).length,2);src=src.replace(before,after)}
let rec={};const mod={exports:{}};Function('rec','module',src)(rec,mod);
const W14=mod.exports;
function run(s){
 const out=E+'/trace/'+arm+'/'+s,dir=E+'/training/'+s,pre=E+(arm==='U'?'/init/':'/with-mask/')+s;
 if(fs.existsSync(out+'/meta.json'))return;
 const st=performance.now(),m=json(dir+'/base.json'),bank=json(pre+'/meta.json');
 const n=m.n;assert.equal(n,bank.n);
 const xyz=file(dir+'/xyz.f32',Float32Array,m.xyz),adj=file(dir+'/adj.u32',Uint32Array,m.adj),f=file(dir+'/f.f32',Float32Array,m.f);
 const W=file(pre+'/W.u8',Uint8Array,bank.W),codes=file(pre+'/codes.u16',Uint16Array,bank.codes);
 const net=W14.makePure11({n,xyz,adj,codes,W,weights:m.weights,read14:m.read14},f,'learned-odds');
 const starts=json(N+'/inputs/'+s+'.json').anchors;
 const rows=[],incoming=[],srcs=[];
 rec.chosen=new Uint8Array(n);rec.post=new Float64Array(n);rec.p=rec.post.slice();rec.h=rec.p.slice();
 for(let i=0;i<starts.length;i++){
    const seed=starts[i];rec.chosen.fill(0);rec.edges=[];rec.scores=rec.winners=[0,0,0];
    const r=net.predict(seed),m=rec.candidates.length;
    const lim=Math.min(m,1024);
    const src=[seed,rec.z,rec.cut,...rec.winners,...rec.scores,m,r.ids.length];
    srcs.push(...src);
    if(!m)continue;
    const picked=Array.from({length:lim},(_,j)=>rec.candidates[Math.floor((j+.5)*m/lim)]);
    for(let j of picked)rec.chosen[j]=1;
    const check=net.predict(seed);assert.equal(sha(check.ids),sha(r.ids));
    const refs=new Map(picked.map(j=>[j,[]]));
    for(let k=0;k<rec.edges.length;k+=5){
       let [from,j,t,a,w]=rec.edges.slice(k,k+5);
       refs.get(j).push([from,t,a,w]);
    }
    const fired=new Set(r.ids.subarray(0,r.ids.length-r.events.terminal));
    for(let j of picked){
      const list=refs.get(j);assert(list.length);
      let last=list.at(-1)[1];
      for(let [from,time,k,w] of list)incoming.push(from,last-time,k,w);
      rows.push(i,j,list.length,rec.post[j],rec.p[j],rec.h[j],+fired.has(j),last);
    }
 }
 fs.mkdirSync(out,{recursive:true});const hs={};
 for(const [name,a]of Object.entries({rows:new Float64Array(rows),arrivals:new Int32Array(incoming),sources:new Float64Array(srcs)})){
   fs.writeFileSync(out+'/'+name,a);hs[name]=sha(a)
 }
 const summary={scene:s,arm,n,samples:rows.length/8,events:incoming.length/4,starts,base:sha(fs.readFileSync(base)),hs,stats:net.stats,ms:performance.now()-st};
 fs.writeFileSync(out+'/meta.json',JSON.stringify(summary,null,1));
 console.log(s,summary.samples,summary.events,Math.round(summary.ms));
}
const todo=process.argv.slice(3);
for(let s of (todo.length?todo:fs.readdirSync(N+'/inputs').map(x=>x.slice(0,-5)))){
 run(s);if(global.gc)global.gc()
}
