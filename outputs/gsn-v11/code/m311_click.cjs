// Local ID click. Only adjacency and same-checkpoint descriptors enter pulses.
// A matching point-distilled head, if present, runs only after propagation.
'use strict';
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
const {makePure11}=require('./p11bidirect.js');
const {pooled11}=require('../ray/decode11.js');

const hash=b=>crypto.createHash('sha256').update(b).digest('hex');
const json=p=>JSON.parse(fs.readFileSync(p,'utf8'));
const ab=b=>b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength);
function project4(buffer,input){
 if(buffer.byteLength!==264836||input.length!==32)throw Error('Expected 1536-D V4 readout');
 const hidden=128,d=1536,rows=161;
 const u=new Float32Array(buffer,0,33*hidden);
 const scales=new Float32Array(buffer,4*33*hidden,rows);
 const w=new Int8Array(buffer,4*(33*hidden+rows),rows*d);
 const a=new Float64Array(rows);a[0]=1;a.set(input,1);
 for(let i=0;i<33;i++)for(let j=0;j<hidden;j++)a[j+33]+=a[i]*u[i*hidden+j];
 const y=new Float64Array(d);
 for(let i=0;i<rows;i++){
    if(i>=33&&a[i]<=0)continue;
    for(let j=0;j<d;j++)y[j]+=a[i]*scales[i]*w[i*d+j]
 }
 let l=0;for(const z of y)l+=z*z;
 if(!Number.isFinite(l)||l<=1e-20)throw Error('Degenerate 3D readout');
 return Float32Array.from(y,z=>z/Math.sqrt(l))
}
function name4(feature){
 const folder=path.join(__dirname,'../models/r4sem');
 const words=path.join(__dirname,'../../gsn-v10/code/native10_vocab.json');
 const cfg=json(path.join(folder,'vocabulary.json')),text=fs.readFileSync(path.join(folder,'vocabulary.bin'));
 if(cfg.channels!==1536||cfg.rows!==159||cfg.bytes!==text.length||hash(text)!==cfg.sha||cfg.vocabulary!==hash(fs.readFileSync(words)))throw Error('V4 text bank mismatch');
 const m=new Float32Array(ab(text)),labels=json(words),out=[];
 for(let i=0;i<cfg.rows;i++){
    let dot=0;for(let k=0;k<1536;k++)dot+=m[1536*i+k]*feature[k];
    out.push({key:i+1,cos:dot,zh:labels[i+1].zh,en:labels[i+1].en})
 }
 return out.sort((a,b)=>b.cos-a.cos).slice(0,5)
}
function decode(folder,q,graph,id,trained,inspectControl=false){
 const p=fs.readFileSync(path.join(folder,q.teacher+'.ply')),n=q.n;
 if(hash(p)!==q.ply_sha||p.length!==q.header+n*440||!Number.isInteger(id)||id<0||id>=n)throw Error('Invalid PLY or Gaussian ID');
 const f=new Float32Array(n*32),xyz=new Float32Array(n*3);
 for(let i=0;i<n;i++){
   const pos=q.header+i*440;
   for(let k=0;k<3;k++)xyz[i*3+k]=p.readFloatLE(pos+4*k);
   for(let k=0;k<32;k++)f[i*32+k]=p.readFloatLE(pos+244+4*k)
 }
 if(hash(Buffer.from(f.buffer))!==q.feature_sha)throw Error('Descriptor hash mismatch');
 for(let i=0;i<n;i++){
   let l=0;for(let c=0;c<32;c++)l+=f[32*i+c]**2;
   if(l){l=1/Math.sqrt(l);for(let c=0;c<32;c++)f[32*i+c]*=l}
 }
 const adj=new Uint32Array(ab(fs.readFileSync(graph)));
 const start=performance.now();
 const dec=makePure11({n,xyz,adj},f);
 const buildMs=performance.now()-start;
 const r=dec.predict(id);
 const meta={teacher:q.teacher,scene:q.scene,id,n:r.ids.length,buildMs,propagateMs:r.propagateMs,waves:r.waves.length,ids_sha:hash(r.ids),semantic:null};
 const key=q.scene+'-'+q.teacher;
 if(fs.existsSync(path.join(trained,'index.json'))){
   const h=json(path.join(trained,'index.json'))[key];
   const raw=fs.readFileSync(path.join(trained,key+'.bin'));
   if(!h||h.plySha!==q.ply_sha||h.featureSha!==q.feature_sha||h.sha!==hash(raw)||h.n!==n)throw Error('Wrong semantic head');
   if(h.dimension!==1536||h.hidden!==128||h.align!=='radio_v4_h_3d_siglip2_g')throw Error('Use the V4 1536-D head');
   const t=performance.now(),p=pooled11(f,r.ids);
   if(p.seen){
     const y=project4(ab(raw),p.mean);
     if(inspectControl)meta.control={feature:Array.from(y),mean:Array.from(p.mean)};
     else meta.semantic={alignment:h.align,seen:p.seen,top:name4(y),ms:performance.now()-t}
   }
 }
 return {meta,ids:r.ids}
}
if(require.main===module){
 const [folder,sc,arg,graph,out]=process.argv.slice(2);
 const q=json(path.join(folder,'sam3.json'));
 if(q.teacher!=='sam3'||!q.checkpoint_sha||q.scene!==sc)throw Error('Expected a SAM3 field');
 const {meta,ids}=decode(folder,q,graph,Number(arg),path.join(folder,'semantic'));
 if(out)fs.writeFileSync(out,Buffer.from(ids.buffer,ids.byteOffset,ids.byteLength),{flag:'wx'});
 console.log(JSON.stringify(meta,null,2));
}
module.exports={decode,name4};
