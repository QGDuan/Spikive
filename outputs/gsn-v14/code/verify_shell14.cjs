'use strict';
const vm=require('node:vm'),fs=require('node:fs'),path=require('node:path'),a=require('node:assert/strict'),ray=path.join(__dirname,'../ray/');
const realm={Math};vm.createContext(realm);
for(const filename of ['synapse10.js','surface14.js'])vm.runInContext(fs.readFileSync(ray+filename,'utf8').split('function initSurface14')[0],realm);
const {Y10,kernelSH14,rgbSH14}=realm;
const lib=require(ray+'decode12.js'),m=require(ray+'data10/manifest.json'),z=require('node:zlib');
const read=k=>lib.decodeArrays(m[k],new Uint8Array(z.inflateSync(Buffer.concat(m[k].parts.map(x=>fs.readFileSync(ray+'data10/'+x))))));
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
let trials=0,max=0,maxRGB=0;
for(const sc of Object.keys(m).filter(x=>x.endsWith('-gs')).map(x=>x.slice(0,-3))){
 const gs=read(sc+'-gs');
 for(const t of ['sam1','sam2','radio','dinov3']){
  const model=lib.poseModel(gs,read(sc+'-'+t+'-pose')),sh=model.sh;
  for(let i=0;i<model.xyz.length/3;i+=7003){
   const c=rgbSH14(sh,i);
   const H=Array.from({length:12},(_,k)=>{
    const j=(i+3*k+37)%(model.xyz.length/3),v=Array.from(model.xyz.subarray(3*j,3*j+3),(x,g)=>x-model.xyz[3*i+g]);
    return [...v.map(x=>x/Math.hypot(...v)),(k+1)/12]
   });
   const [u,v]=kernelSH14(H);
   for(const r of H){
    const p=r.slice(0,3),Y=Y10(...p);
    const k=H.map(x=>(1+dot(p,x))**3),A=dot(u,Y)/dot(v,Y),B=dot(k,H.map(x=>x[3]))/k.reduce((a,b)=>a+b);
    max=Math.max(max,Math.abs(A-B));a(Math.abs(A-B)<1.e-7);
    for(let j=0;j<3;j++){
      let f=sh.dc[3*i+j];
      for(let l=0;l<sh.levels;l++)for(let h=0;h<15;h++)f+=Y[h+1]*sh.books[45*(l*256+sh.codes[sh.levels*i+l])+15*j+h];
      maxRGB=Math.max(maxRGB,Math.abs(f-dot(c[j],Y)));a(Math.abs(f-dot(c[j],Y))<1.e-10)
    }
    trials++
   }
  }
 }
}
console.log(JSON.stringify({trials,max,maxRGB}))
