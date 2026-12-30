'use strict';
const fs=require('fs'),path=require('path'),zlib=require('zlib');
const W10=require('../ray/w10splat.js');
const src=process.argv[2],v=path.resolve(__dirname,'../'),prev=path.resolve(v,'../gsn-v9/ray/'),T='/dev/shm/gsn10/ray',base=T+'/'+src;
const cams=require('../ray/cameras9.json');
const {decodeArrays,decodeModel,poseModel,corrected}=Function(fs.readFileSync(path.join(__dirname,'w10arrays.js'),'utf8')+'\nreturn {decodeArrays,decodeModel,poseModel,corrected}')();
const text=fs.readFileSync(prev+'/play9.js','utf8');
const oldFn=Function('op','const {yaw,pitch,frame,isolated,model,vertices,axes,buckets,nextDepth,dominant,accum,idbuf,raster}=op,orbiting=false,bell=Float32Array.from({length:2305},(_,i)=>Math.exp(-i/512));'+text.slice(text.indexOf('function drawSplats('),text.indexOf('function plot(){'))+';drawSplats(op.w,op.h,op.focal,op.dx0,op.dy0,op.size)');
function load(dir,tag){
 const m=JSON.parse(fs.readFileSync(dir+'/'+tag+'.json'));
 return decodeArrays(m,zlib.inflateSync(Buffer.concat(m.parts.map(p=>fs.readFileSync(dir+'/'+p)))))
}
function full(sc){
 const get=k=>new Float32Array(Uint8Array.from(fs.readFileSync(base+'/'+sc+'-full-'+k)).buffer);
 return {xyz:get('xyz'),tangent:get('tangent'),opacity:Uint8Array.from(get('alpha'),x=>Math.round(x*255)),sh:{dc:get('dc'),books:get('books'),levels:1}}
}
function old(sc){
 const g=load(prev+'/data9',sc),a=load(prev+'/data9',sc+'-shape'),n=g.order.length;
 const shape=new Uint8Array(6*n);
 for(let j=0;j<n;j++){
  const x=a.axes[j];
  shape[j]=a.size[j];shape[n+j]=(x>>>20)&63;shape[2*n+j]=Math.round((x>>>26)*255/63);
  shape[3*n+j]=x&255;shape[4*n+j]=Math.round(((x>>>8)&63)*255/63);shape[5*n+j]=4*((x>>>14)&63)
 }
 const m=decodeModel({...g,range:a.range,shape,dcrange:[0,1/255],dc:g.rgb,shbooks:new Uint16Array(),shcodes:new Uint8Array()});
 for(let j=0;j<n;j++){
  const i=g.order[j],k=6*i,code=a.axes[j],range=a.range;
  const az=(code&255)*Math.PI/128,theta=(code>>>8&63)*Math.PI/126,turn=(code>>>14&63)*Math.PI/64;
  const r=Math.exp(range[0]+a.size[j]*range[1]),q=r*Math.exp(-(code>>>20&63)*range[2]);
  const cp=Math.cos(az),sp=Math.sin(az),ct=Math.cos(theta),st=Math.sin(theta),c=Math.cos(turn),s=Math.sin(turn);
  m.tangent[k]=r*(-c*sp-s*cp*ct);m.tangent[k+1]=r*(c*cp-s*sp*ct);m.tangent[k+2]=r*s*st;
  m.tangent[k+3]=q*(s*sp-c*cp*ct);m.tangent[k+4]=q*(-s*cp-c*sp*ct);m.tangent[k+5]=q*c*st
 }
 return m
}
function compute(sc,c,g,name,map,photo,method='new'){
 const {R,T:trans,K,size}=c,[w,h]=size,{xyz,tangent}=g,n=xyz.length/3;
 const vertices=new Float32Array(n*3),axes=new Float32Array(n*6);
 const depth=[];
 for(let i=0;i<n;i++){
  const j=3*i,x=xyz[j],y=xyz[j+1],z=xyz[j+2];
  for(let a=0;a<3;a++)vertices[j+a]=R[3*a]*x+R[3*a+1]*y+R[3*a+2]*z+trans[a];
  for(let q=6*i;q<=6*i+3;q+=3)for(let a=0;a<3;a++)axes[q+a]=R[3*a]*tangent[q]+R[3*a+1]*tangent[q+1]+R[3*a+2]*tangent[q+2]
 }
 for(let k=0;k<vertices.length;k+=3*Math.max(1,Math.floor(vertices.length/30000))){
  const z=vertices[k+2];if(z>0&&Math.abs(K[0]*vertices[k]/z)<w*.38&&Math.abs(K[1]*vertices[k+1]/z)<h*.38)depth.push(z)
 }
 const d=depth.sort((a,b)=>a-b)[depth.length>>1]||1;
 const raster=new Uint8ClampedArray(w*h*4),idbuf=new Int32Array(w*h);
 const op={w,h,focal:K[0],dx0:w/2-(method==='half'?.5:0),dy0:h/2-(method==='half'?.5:0),size:3,frame:{x:0,y:0,z:d,d},yaw:0,pitch:0,model:g,isolated:false,vertices,axes,buckets:new Int32Array(65536),nextDepth:new Int32Array(n),dominant:new Float32Array(w*h),accum:new Float32Array(w*h*4),idbuf,raster,camera:c};
 const start=performance.now();
 if(method==='new')W10.draw(op);else oldFn(op);
 const ms=performance.now()-start;
 let err=0,eq=0,hits=0,cov=0;
 for(let i=0;i<idbuf.length;i++){
  if(map[i]>=0){hits++;eq+=+(idbuf[i]===map[i])}
  cov+=+(raster[4*i+3]>127);
  for(let j=0;j<3;j++)err+=(raster[4*i+j]*raster[4*i+3]/255-photo[3*i+j])**2
 }
 const row={scene:sc,view:c.view,src,method:name,psnr:10*Math.log10(255*255*3*w*h/err),coverage:cov/(w*h),ms,pick_agreement:eq/hits};
 console.log(JSON.stringify(row))
}
function run(sc){
 if(src==='independent'){
  const geometry=load(T+'/safe',sc+'-gs'),base=load(T+'/safe',sc+'-rays');
  for(const teacher of ['sam1','sam2','dinov3','radio']){
   const patch=load(T+'/delta',sc+'-'+teacher),g=poseModel(geometry,patch);
   for(const c of cams[sc]){
    const pixels=fs.readFileSync(T+'/'+sc+'_'+c.view+'.rgb');
    const k='pick'+c.view;
    compute(sc,c,g,teacher,corrected(base[k],k,patch,true),pixels)
   }
  }
  return
 }
 const prior=old(sc),p=decodeModel(load(base,sc+'-gs')),q=full(sc),rays=load(base,sc+'-rays');
 for(const c of cams[sc]){
  const photo=fs.readFileSync(T+'/'+sc+'_'+c.view+'.rgb'),map=rays['pick'+c.view];
  const eval0=(m,n,method)=>compute(sc,c,m,n,map,photo,method);
  if(src==='v8'){
   eval0(prior,'v9','old');
   eval0(prior,'half','half');
   eval0(prior,'intersection');
   eval0({...p,sh:{...p.sh,levels:0}},'unclipped_dc')
  }
  eval0(p,'packed');eval0(q,'raw')
 }
}
for(const sc of process.argv.slice(3))run(sc)
