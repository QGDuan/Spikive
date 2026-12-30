'use strict';
// Runtime accepts a single frozen field, a single geometry and just query coordinates.
const fs=require('fs'),path=require('path'),assert=require('node:assert/strict'),sha=x=>require('crypto').createHash('sha256').update(x).digest('hex');
const core=require('./core.cjs'),picker=require('../work/picker.node');
const at=process.argv[2],request=JSON.parse(fs.readFileSync(at+'/request.json'));
const load=(k,T)=>{const b=fs.readFileSync(at+'/'+k);assert.equal(sha(b),request.sha[k]);return new T(b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength))};
const geo=load('geo',Float32Array),f=load('f',Float32Array),adj=load('adj',Uint32Array);
const n=geo.length/10,xyz=new Float32Array(n*3);
for(let i=0;i<n;i++)for(let j=0;j<3;j++)xyz[3*i+j]=geo[10*i+j];
const tree=picker.prepare(Buffer.from(geo.buffer));
for(let i=0;i<f.length;i+=32){
 let w=0;for(let j=i;j<i+32;j++)w+=f[j]**2;
 if(w>0){w=1/Math.sqrt(w);for(let j=i;j<i+32;j++)f[j]*=w}
}
const seeds=request.queries.map(({q,view,x,y})=>{
  const c=request.cameras[view];
  assert(c && Number.isInteger(x) && Number.isInteger(y) && 0<=x && x<c.size[0] && 0<=y && y<c.size[1]);
  const frame=Float64Array.from([...c.R,...c.T,...c.K,x,y]);
  const [seed,peak]=picker.pick(tree,frame,false);
  return {q,view,x,y,seed,peak};
});
for(const arm of request.arms) {
 const direct=arm==='Direct24',codes=direct?null:load('codes',Uint16Array),W=direct?null:load(arm,Uint8Array);
 const net=core.makePure11({n,xyz,adj,codes,W,direct,weights:request.weights,read14:request.terminal},f);
 const records=[];
 for(const item of seeds){
  const a=net.predict(item.seed);
  if(item.seed>=0)assert.equal(1+a.events.same+a.events.cross+a.events.terminal,a.ids.length);
  fs.writeFileSync(path.join(at,arm+'_'+item.q+'.bin'),a.ids);
  records.push({...item,n:a.ids.length,ids:sha(a.ids),events:a.events||{},waves:a.waves});
 }
 fs.writeFileSync(path.join(at,arm+'.json'),JSON.stringify(records));
}
