'use strict';
const _spRoot = process.env.SPIKIVE_ROOT || require('node:path').resolve(__dirname,'../../..');
const _spData = process.env.SPIKIVE_DATA || _spRoot + '/data';
// A within-click diagnostic. No retraining, no reference image or mask input.
const fs=require('node:fs'),P=require('node:path'),assert=require('node:assert/strict');
const N=P.resolve(__dirname,'..'),S=P.resolve(N,'../gsn-v0-1-release/ray'),E=(_spData+'/spikive-0');
const read=x=>fs.readFileSync(x),sha=x=>require('node:crypto').createHash('sha256').update(x).digest('hex'),json=x=>JSON.parse(read(x));
const scene='d_kitchen',runtime=json(N+'/runtime/'+scene+'.json'),base=runtime.base,{n,read14}=base;
const src=read(S+'/worker29.js').toString();
let patched=src;
function hook(a,b){assert.equal(patched.split(a).length,2);patched=patched.replace(a,b)}
hook('need[j]=required(p,cs,delta);', 'need[j]=required(p,cs,delta); obs.bias[j]=bias+prior*(2*p-1)+pair*cs+delta;obs.arr[j]=t;obs.delta[j]=delta;');
hook('if(!state)continue;', 'if(!state)continue;obs.fired[j]=t;');
const obs={bias:new Float64Array(n),arr:new Uint32Array(n),fired:new Uint32Array(n),delta:new Float64Array(n)};
const mod={exports:{}};Function('obs','module',patched)(obs,mod);
const file=(path,T,h)=>{const b=read(path);assert.equal(sha(b),h);return new T(b.buffer,b.byteOffset,b.length/T.BYTES_PER_ELEMENT)};
const f=file(E+'/training/'+scene+'/f.f32',Float32Array,base.f),xyz=file(E+'/training/'+scene+'/xyz.f32',Float32Array,base.xyz),adj=file(E+'/training/'+scene+'/adj.u32',Uint32Array,base.adj);
const rows=[],members=[];
const panel=JSON.parse(read(N+'/qa/part-prompts.json'));assert.equal(panel.length,18);

for(const b of ['M','U']){
 const r=json(N+'/fit/'+b+'/'+scene+'.json');
 const q=E+(b==='M'?'/with-mask/':'/init/')+scene+'/',prior=b==='M'?'V0.0':'Init',joint=b==='M'?'V0.1-M':'V0.1';
 const c=file(q+'codes.u16',Uint16Array,r.codes),w0=file(q+'W.u8',Uint8Array,r.W0),w1=file(E+'/fit/'+b+'/'+scene+'/W.u8',Uint8Array,r.W);
 const old=base.weights,learn=r.weights;
 // Hold all other parameters to their jointly fitted values when restoring one group.
 for(const [name,W,weights,beta01]of [
   ['before',w0,old,null],['joint',w1,learn,r.beta01],['restore_W',w0,learn,r.beta01],
   ['restore_B',w1,[...old.slice(0,3),...learn.slice(3)],null],['restore_G_rho',w1,[...learn.slice(0,3),...old.slice(3)],r.beta01],
   ['restore_intercept',w1,[old[0],...learn.slice(1)],r.beta01],['omit_channel',w1,learn,null]]){
   const net=mod.exports.makePure11({n,xyz,adj,codes:c,W,weights,read14,beta01},f);
   for(const {batch,i,part} of panel){
     const found=arm=>runtime.rows.find(x=>x.arm===arm&&x.batch===batch&&x.i===i);
     const seed=found(prior).seed;
     for(const v of Object.values(obs))v.fill(0);
     const y=net.predict(seed);if(['before','joint'].includes(name))assert.equal(sha(y.ids),found(name==='before'?prior:joint).sha);
     const ids=[];for(let j=0;j<n;j++)if(obs.arr[j]!==0)ids.push(j);
     const mask=Buffer.alloc(Math.ceil(n/8));for(const j of y.ids)mask[j>>3]|=128>>(j&7);
     members.push(mask);
     const unreachable=ids.filter(j=>obs.bias[j]+weights[3]<=0).length;
     assert.equal(unreachable,y.events.stop+y.events.terminalStop);
     assert.equal(ids.length,y.events.touched);
     const fire=ids.filter(j=>obs.fired[j]>0).length;
     assert.equal(fire,y.events.same+y.events.cross);
     rows.push({branch:b,batch,i,part,seed,intervention:name,member:sha(mask),selected:y.ids.length,fire,terminal:y.events.terminal,touched:ids.length,unreachable,
       immediate:ids.filter(j=>obs.bias[j]>=0).length,late:ids.filter(j=>obs.fired[j]>obs.arr[j]).length,same:y.events.same,cross:y.events.cross,
       waves:y.waves.length,intercept:weights[0],prior_gain:weights[1],cosine:weights[2],gain:weights[3],rho:weights[4]})
   }
 }
}
fs.writeFileSync(N+'/qa/threshold.csv',[Object.keys(rows[0]).join(','),...rows.map(x=>Object.values(x).join(','))].join('\n')+'\n');

fs.writeFileSync(E+'/work/threshold.bin',Buffer.concat(members));
