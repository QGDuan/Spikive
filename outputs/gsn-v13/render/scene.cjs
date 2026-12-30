'use strict';
const path=require('node:path'),fs=require('node:fs'),zlib=require('node:zlib'),crypto=require('node:crypto'),assert=require('node:assert/strict');
const ray=process.env.V12||path.resolve(__dirname,'../../gsn-v12/ray');
const cfg=JSON.parse(fs.readFileSync(ray+'/boot12.js','utf8').slice(12,-1)),example=require(ray+'/examples6.json');
const {poseModel,decodeArrays}=require(ray+'/decode12.js');
const sha=v=>crypto.createHash('sha256').update(v).digest('hex');
function read(name){
 const m=cfg.packs[name],a=Buffer.concat(m.parts.map(p=>fs.readFileSync(ray+'/data10/'+p)));
 assert.equal(sha(a),m.sha);return decodeArrays(m,new Uint8Array(zlib.inflateSync(a)))
}
function scene(sc,teacher,view=example[sc][0].src){
 const camera=cfg.catalog[sc].find(c=>c.view===view); const {R,T}=camera;
 const model=poseModel(read(sc+'-gs'),read(sc+'-'+teacher+'-pose')),{xyz,tangent}=model,n=xyz.length/3;
 const vertices=new Float32Array(n*3),axes=new Float32Array(n*6);
 for(let i=0;i<n;i++)for(let a=0;a<3;a++){
   const p=3*i,q=3*a;
   vertices[p+a]=R[q]*xyz[p]+R[q+1]*xyz[p+1]+R[q+2]*xyz[p+2]+T[a]
   for(let k=i*6;k<i*6+6;k+=3)axes[k+a]=R[q]*tangent[k]+R[q+1]*tangent[k+1]+R[q+2]*tangent[k+2];
 }
 const [w,h]=camera.size,[fx,fy,cx,cy]=camera.K;
 const depth=[];
 for(let k=0;k<vertices.length;k+=3*Math.max(1,Math.floor(vertices.length/30000))){
  const z=vertices[k+2];
  if(z>0&&Math.abs(fx*vertices[k]/z+cx-w/2)<w*.38&&Math.abs(fy*vertices[k+1]/z+cy-h/2)<h*.38)depth.push(z)
 }
 const z=depth.sort((a,b)=>a-b)[depth.length>>1]||1;
 return {sc,teacher,view,model,vertices,axes,camera,frame:{x:0,y:0,z,d:z},buckets:new Int32Array(65536),nextDepth:new Int32Array(n)}
}
function pose(base,w=952,h=630,yaw=0,pitch=0,size=3,zoom=1,xx=0,yy=0,ids=null){
 const {camera}=base;
 const focal=camera.K[0]*Math.min(w/camera.size[0],h/camera.size[1])*zoom;
 const len=w*h,accum=new Float32Array(4*len),dominant=new Float32Array(len),raster=new Uint8ClampedArray(4*len),idbuf=new Int32Array(len);
 return {...base,w,h,yaw,pitch,size,focal,dx0:w*(.5+xx),dy0:h*(.5+yy),accum,dominant,raster,idbuf,isolated:!!ids,ids}
}
module.exports={scene,pose,sha,ray,cfg,example};
