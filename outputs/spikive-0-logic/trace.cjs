'use strict';
const _spRoot = process.env.SPIKIVE_ROOT || require('node:path').resolve(__dirname,'../..');
const _spData = process.env.SPIKIVE_DATA || _spRoot + '/data';
// Replay only. Observe released decoder in memory. No edits to web assets or trained weights.
const fs=require('node:fs'),P=require('node:path'),assert=require('node:assert/strict'),zlib=require('node:zlib');
const N=P.resolve(__dirname,'../spikive-0'),S=P.resolve(N,'../gsn-v0-1-release/ray'),E=(_spData+'/spikive-0');
const read=x=>fs.readFileSync(x),sha=x=>require('node:crypto').createHash('sha256').update(x).digest('hex'),json=x=>JSON.parse(read(x));
const worker=sha(read(S+'/worker29.js'));
const packs=JSON.parse(read(S+'/joint01.js').toString().trim().split('=',2)[1].slice(0,-1));
global.W10read=async(d,folder)=>{
 const buf=Buffer.concat(d.parts.map(k=>read(P.join(S,folder,k))));
 assert.equal(sha(buf),d.sha);assert.equal(buf.length,d.packed);return zlib.inflateSync(buf)
};
function file(p,T,h){
 const b=read(p);assert.equal(sha(b),h,p);return new T(b.buffer,b.byteOffset,b.length/T.BYTES_PER_ELEMENT)
}
const o={},mod={exports:{}};
let src=read(S+'/worker29.js').toString();
function at(a,addition){assert.equal(src.split(a).length,2);src=src.replace(a,a+'\n'+addition)}
at('need[j]=required(p,cs,delta);',`
o.first[j]=o.sender;o.p[j]=p;o.arrive[j]=t;o.B[j]=bias+prior*(2*p-1)+pair*cs+delta;o.D[j]=delta;o.need[j]=need[j];
`);
at('now[j]+=sh*(1+Math.max(-1,Math.min(1,ce)))*.5;',`
if(o.watch.has(j)){
 const hit={sender:o.sender,t,sh,ce,now:now[j],history:old[j],potential:o.B[j]+gain*(now[j]+old[j])/(1+now[j]+old[j])};
 o.watch.get(j).push(hit);
 if(j===o.probe)o.currents.push(hit)
}
`);
at('let state;','o.sender=id;');
at('if(!state)continue;',`
o.fire[j]=t;o.by[j]=id;o.type[j]=state;
`);
at('const events=gate.stats();',`
o.context={z,cut};o.support=post[codes[o.probe]];o.rawdot=dot(seed,o.probe);o.posterior=o.arrive[o.probe]?cached[o.probe]:null;
`);
Function('o','module',src)(o,mod);
const lib=mod.exports;
async function replay(s,seed,probe,watches=[]){
 const baseDir=E+'/training/'+s+'/',r=json(N+'/runtime/'+s+'.json'),{n,base}=r;
 assert.equal(r.worker,worker);
 const f=file(baseDir+'f.f32',Float32Array,base.f),adj=file(baseDir+'adj.u32',Uint32Array,base.adj),xyz=file(baseDir+'xyz.f32',Float32Array,base.xyz);
 const out=[];
 for(const arm of ['V0.0','V0.1','V0.1-M']){
  const bank=E+(arm==='V0.1'?'/init/':'/with-mask/')+s+'/',h=json(bank+'meta.json');
  const codes=file(bank+'codes.u16',Uint16Array,h.codes),init=file(bank+'W.u8',Uint8Array,h.W);
  const z=arm==='V0.0'?{codes,W:init,weights:base.weights,read14:base.read14}:await lib.loadJoint01(packs[arm.toLowerCase()][s],()=>{});
  assert.equal(sha(z.codes),h.codes);assert.equal(sha(z.W),r.arms[arm].W);
  for(const k of ['first','p','B','D','need','arrive','fire','by','type'])o[k]=new Float64Array(n);
  o.probe=probe;o.currents=[];o.watch=new Map([probe,...watches].map(j=>[j,[]]));
  const net=lib.makePure11({n,xyz,adj,...z},f,'learned-odds');
  const y=net.predict(seed),g=r.rows.find(x=>x.batch==='main'&&x.arm===arm&&x.seed===seed);
  assert.equal(sha(y.ids),g.sha);for(const k of ['touched','same','cross','terminal','wait','stop'])assert.equal(y.events[k],g[k]);
  const a=codes[seed],b=codes[probe],pair=w=>[w[a*2048+b],w[b*2048+a]];
  const path=[];
  if(o.fire[probe])for(let j=probe;j!==seed;j=o.by[j]){
    assert(o.fire[j]>o.fire[o.by[j]]);
    path.unshift({id:j,addr:codes[j],tick:o.fire[j],sender:o.by[j],senderAddr:codes[o.by[j]],gate:o.type[j],B:o.B[j],need:o.need[j]})
  }
  const stats={n:0,touched:0,fire:0,blocked:0,selected:0};
  for(let j=0;j<n;j++)if(codes[j]===b){stats.n++;stats.touched+=+(o.arrive[j]>0);stats.fire+=+(o.fire[j]>0);stats.blocked+=+(o.need[j]<0)}
  for(const j of y.ids)stats.selected+=+(codes[j]===b);
  const watch=Array.from(o.watch,([j,v])=>({j,code:codes[j],firstSender:o.arrive[j]?o.first[j]:null,parts:o.arrive[j]?[z.weights[0],z.weights[1]*(2*o.p[j]-1),o.B[j]-o.D[j]-z.weights[0]-z.weights[1]*(2*o.p[j]-1),o.D[j]]:null,arrive:o.arrive[j],fire:o.fire[j],selected:y.ids.includes(j),posterior:o.arrive[j]?o.p[j]:null,
    B:o.arrive[j]?o.B[j]:null,upper:o.arrive[j]?o.B[j]+z.weights[3]:null,delta:o.arrive[j]?o.D[j]:null,need:o.arrive[j]?o.need[j]:null,events:v}));
  const detail={watch,Wstart:pair(init),W:pair(z.W),code:[a,b],seed,probe,cos:o.rawdot,context:o.context,posterior:o.posterior,support:o.support,
   arrive:o.arrive[probe]||null,fire:o.fire[probe]||null,selected:y.ids.includes(probe),B:o.arrive[probe]?o.B[probe]:null,
   delta:o.arrive[probe]?o.D[probe]:null,need:o.arrive[probe]?o.need[probe]:null,weights:z.weights,currents:o.currents,path,probeGroup:stats};
  out.push({scene:s,arm,sha:g.sha,selected:y.ids.length,touched:y.events.touched,same:y.events.same,cross:y.events.cross,terminal:y.events.terminal,detail});
  console.log(s,arm,'pair',a,b,'W',pair(init),pair(z.W),'arrive fire selected',detail.arrive,detail.fire,detail.selected,'B,delta,G,need',detail.B,detail.delta,z.weights[3],detail.need,'group',JSON.stringify(stats))
 }
 return out
}
(async()=>{
 const horse=await replay('horse',161587,37451),kitchen=await replay('d_kitchen',97734,14804);
 const watch=kitchen[2].detail.path.slice(0,-1).map(p=>p.id);
 const cases=[...horse,...await replay('d_kitchen',97734,14804,watch)];
 fs.writeFileSync(P.join(__dirname,'trace.json'),JSON.stringify({worker,cases},null,2)+'\n')
})().catch(e=>{console.error(e);process.exitCode=1})
