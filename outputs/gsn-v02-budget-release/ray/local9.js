'use strict';
// Local-only PLY path. Reuse the original PLY Studio reader and B/W propagation.
// This worker never sends file bytes off the device.
importScripts('vendor/ply.js');
let cloud;
const clamp=(lo,x,hi)=>Math.max(lo,Math.min(x,hi));
function median(a,p=.5){return a.sort((x,y)=>x-y)[Math.min(a.length-1,Math.floor(a.length*p))]}
function readXYZ(c,n){
 let x=new Float32Array(n*3);
 if(!c.x||!c.y||!c.z)throw Error('缺少 x / y / z 坐标');
 for(let i=0;i<n;i++){x[3*i]=c.x[i];x[3*i+1]=c.y[i];x[3*i+2]=c.z[i]}
 if(!x.every(Number.isFinite))throw Error('点坐标中包含非有限数值。请先检查原始文件。');return x
}
function loadWeights(c,n){
 if(!(c.gsn_count&&c.gsn_bias))return null;
 let row=new Int32Array(n+1);
 for(let i=0;i<n;i++){let k=c.gsn_count[i];if(k<0||k>256||!Number.isInteger(k)||!Number.isFinite(c.gsn_bias[i])||row[i]+k>24000000)throw Error('GSN 行数据异常');row[i+1]=row[i]+k}
 let dst=new Int32Array(row[n]),W=new Float32Array(row[n]);
 for(let i=0;i<n;i++)for(let j=0;j<c.gsn_count[i];j++){
   let q=c['gsn_dst_'+j]?.[i],w=c['gsn_w_'+j]?.[i];
   if(!(Number.isInteger(q)&&q>=0&&q<n&&Number.isFinite(w)))throw Error('GSN 边索引或权重异常');
   dst[row[i]+j]=q;W[row[i]+j]=w
 }
 return {pulse_row:row,pulse_dst:dst,pulse_W:W,pulse_Bn:c.gsn_bias}
}
class Neurons{
 constructor(meta){
  Object.assign(this,meta);this.queue=new Int32Array(this.N);
  // Local import may carry older, floating-point GSN weights.
  if(this.custom||this.pulse_row){
   this.seen=new Int32Array(this.N);
   this.u=new Float64Array(this.N);
   this.last=new Int32Array(this.N);
   this.buf=new Int32Array(this.N);
  }
 }
 position(i){return Array.from(this.xyz.subarray(3*i,3*i+3))}
 query(seed,mode,scale=1){
  if(!(Number.isInteger(seed)&&seed>=0&&seed<this.N))throw Error('无有效命中');
  if(mode!=='pulse')return grow(this,seed,mode);
  const t0=performance.now(),sel=this.seen;sel.fill(0);
  const row=this[mode+'_row'],dst=this[mode+'_dst'],W=this[mode+'_W'],B=this[mode+'_Bn'];
  if(!row)throw Error('没有对应模型');
  let q=this.queue,u=this.u,last=this.last,touched=this.buf;
  let first=0,end=1,t=0,ends=[1],reads=0;
  u.fill(0);last.fill(0);
  q[0]=seed;sel[seed]=1;
  while(first<end){
   let stop=end,count=0;++t;
   for(;first<stop;first++){
     let j=q[first];reads+=row[j+1]-row[j];
     for(let k=row[j];k<row[j+1];k++){
      const i=dst[k];if(sel[i])continue;
      if(last[i]!==t){u[i]=0;last[i]=t;touched[count++]=i}
      u[i]+=W[k]
     }
   }
   for(let l=0;l<count;l++){let i=touched[l];if(u[i]+B[i]>=0){sel[i]=t+1;q[end++]=i}}
   if(end>stop)ends.push(end)
  }
  return {seed,ids:q.slice(0,end),mode,ends,reads,dt:performance.now()-t0}
 }
}
function index(d,h){
 const n=d.N,xyz=d.xyz,L=1<<Math.min(25,Math.ceil(Math.log2(Math.max(n*2,64)))),table=new Int32Array(L).fill(-1),next=new Int32Array(n);
 function key(x,y,z){return (Math.imul(x,73856093)^Math.imul(y,19349663)^Math.imul(z,83492791))&(L-1)}
 for(let i=0;i<n;i++){
   let k=key(Math.floor(xyz[3*i]/h),Math.floor(xyz[3*i+1]/h),Math.floor(xyz[3*i+2]/h));next[i]=table[k];table[k]=i
 }
 return {h,table,next,key}
}
function grow(d,seed,mode){
 let begin=performance.now(),q=d.queue,sel=d.seen,xyz=d.xyz,col=d.rgb,ff=d.feat;
 if(!d.gap){
   let near=[],n=d.N;
   for(let k=0;k<Math.min(n,64);k++){
     let j=Math.floor((k+.4)*n/Math.min(n,64))*3,u=xyz[j],v=xyz[j+1],w=xyz[j+2],best=Infinity;
     for(let i=0;i<3*n;i+=3){let r=(xyz[i]-u)**2+(xyz[i+1]-v)**2+(xyz[i+2]-w)**2;if(r>0&&r<best)best=r}
     if(Number.isFinite(best))near.push(Math.sqrt(best))
   }
   d.gap=median(near,.72)||d.radius*.01
 }
 const h=d.gap*3.5;
 if(d.grid?.h!==h)d.grid=index(d,h);
 let {table,next,key}=d.grid;
 let cut=.85,h2=h*h;
 function sim(i,j){
   if(mode==='space')return 1;
   if(mode==='colour'){i*=3;j*=3;return 1-Math.hypot(col[i]-col[j],col[i+1]-col[j+1],col[i+2]-col[j+2])/441.67}
   let a=0,b=0,c=0;for(let f of ff){a+=f[i]*f[i];b+=f[j]*f[j];c+=f[i]*f[j]}
   return c/Math.sqrt(a*b+1e-16)
 }
 sel.fill(0);sel[seed]=1;q[0]=seed;
 let i=0,end=1,ends=[1],reads=0,rank=1;
 // Estimate local spacing around the query as well. A sparse seed may sit many
 // global median spacings from its nearest neighbor. Only the seed gets this correction.
 let smallest=[Infinity,Infinity,Infinity,Infinity,Infinity,Infinity],extra=[];
 if(d.N>6){
   let k=3*seed;
   for(let j=0;j<xyz.length;j+=3)if(j!==k){
     let r=(xyz[j]-xyz[k])**2+(xyz[j+1]-xyz[k+1])**2+(xyz[j+2]-xyz[k+2])**2;
     if(r>=smallest[5])continue;
     for(let a=0;a<6;a++)if(r<smallest[a]){smallest.splice(a,0,r);smallest.pop();break}
   }
   let local=Math.min(h2*25,smallest[5]*(35/32)**2);
   if(local>h2)for(let j=0;j<xyz.length;j+=3){
      let r=(xyz[j]-xyz[k])**2+(xyz[j+1]-xyz[k+1])**2+(xyz[j+2]-xyz[k+2])**2;
      if(r>h2&&r<=local&&sim(j/3,seed)>=cut)extra.push(j/3)
   }
 }

 while(i<end){
  let until=end;rank++;if(until===1)for(let r of extra){q[end++]=r;sel[r]=rank}
  while(i<until){
   let j=q[i++],k=3*j,x=xyz[k],y=xyz[k+1],z=xyz[k+2],xx=Math.floor(x/h),yy=Math.floor(y/h),zz=Math.floor(z/h);
   for(let u=xx-1;u<=xx+1;u++)for(let v=yy-1;v<=yy+1;v++)for(let w=zz-1;w<=zz+1;w++){
     for(let r=table[key(u,v,w)];r>=0;r=next[r]){
      if(++reads>90000000)throw Error('点过于密集，请先做空间降采样');
      if(sel[r])continue;
      if((xyz[3*r]-x)**2+(xyz[3*r+1]-y)**2+(xyz[3*r+2]-z)**2>h2)continue;
      if(sim(r,j)<cut||sim(r,seed)<cut-.09)continue;
      q[end++]=r;sel[r]=rank
     }
   }
  }
  if(end>until)ends.push(end)
 }
 return {seed,ids:q.slice(0,end),mode,ends,reads,dt:performance.now()-begin}
}
function tags(c,header,n){
 const raw=c.semantic_class||c.class_id||c.semantic_label||c.label;
 if(!raw)return {};
 const ids=new Set();
 for(const k of raw){
  if(!Number.isInteger(k))return {};
  if(k>=0&&(k||!c.semantic_class))ids.add(k);
  if(ids.size>255)return {};
 }
 if(!ids.size)return {};
 const comments=new Map();
 for(const [,id,name]of header.matchAll(/^comment class (\d+) (.+)$/gm))comments.set(+id,name.trim().slice(0,80));
 const keys=Array.from(ids).sort((a,b)=>a-b),keep=!ids.has(0)&&keys.at(-1)<256;
 const remap=new Map(keys.map((k,i)=>[k,keep?k:i+1]));
 const groups=keys.map(k=>[remap.get(k),comments.get(k)||'',k]);
 return {labels:Uint8Array.from(raw,k=>remap.get(k)||0),groups};
}
async function open(file,known){
 if(!file||!file.size||!file.name.toLowerCase().endsWith('.ply'))throw Error('请选择一个 PLY 文件');
 if(known?.length&&globalThis.crypto?.subtle){
  const sha=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',await file.arrayBuffer())),x=>x.toString(16).padStart(2,'0')).join('');
  const match=known.find(v=>v.sha===sha);
  if(match){postMessage({type:'known',...match});return}
 }
 const prefix=await file.slice(0,65536).text(),h=prefix.split(/end_header\r?\n/)[0];
 const num=Number(h.match(/^element vertex (\d+)/m)?.[1]);
 if(!h.startsWith('ply')||!num||prefix.length===h.length)throw Error('无效的 PLY 文件头');
 if(num>2500000||file.size>640*1048576)throw Error('请导入 250 万点、640 MB 以内的 PLY');
 if(/property\s+\w+\s+(?:__proto__|constructor|prototype)\s/.test(h))throw Error('不支持此属性');
 const {cols:c,num:n,header}=await GSNImport.decode(file);
 const xyz=readXYZ(c,n),weights=loadWeights(c,n),rgb=new Uint8Array(3*n),opacity=new Uint8Array(n).fill(255);
 let cols=['red','green','blue'].map(k=>c['original_'+k]||c[k]);
 const plain=cols.every(Boolean),coef=[c.f_dc_0,c.f_dc_1,c.f_dc_2].every(Boolean);
 if(coef)cols=[c.f_dc_0,c.f_dc_1,c.f_dc_2];
 const unit=plain&&!coef&&cols.every(a=>a.every(v=>v<=1));
 const feats=[];for(let j=0;j<256&&c['semantic_'+j];j++)feats.push(c['semantic_'+j]);
 const step=Math.max(1,Math.floor(n/16000)),a=[[],[],[]];
 for(let i=0;i<n;i+=step)for(let j=0;j<3;j++)a[j].push(xyz[3*i+j]);
 const o=a.map(col=>median(col)),dist=[];
 const rows=!!(c.rot_0&&c.rot_1&&c.rot_2&&c.rot_3&&c.scale_0&&c.scale_1);
 const tangent=new Float32Array(6*n);
 for(let i=0;i<n;i+=step)dist.push(Math.hypot(xyz[3*i]-o[0],xyz[3*i+1]-o[1],xyz[3*i+2]-o[2]));
 const radius=median(dist,.98)||dist.at(-1)||1;
 if(!Number.isFinite(radius)||radius>1e20)throw Error('坐标范围无效');
 const base=radius/Math.sqrt(n)*1.24;
 for(let i=0;i<n;i++){
  for(let j=0;j<3;j++)rgb[3*i+j]=clamp(0,Math.round(coef?255*(.5+.28209479*cols[j][i]):plain?cols[j][i]*(unit?255:1):[155,194,217][j]),255);
  if(c.opacity)opacity[i]=Math.round(255/(1+Math.exp(-c.opacity[i])));
  const k=i*6;
  if(!rows){tangent[k]=tangent[k+4]=base;continue}
  let r=c.rot_0[i],x=c.rot_1[i],y=c.rot_2[i],z=c.rot_3[i],f=1/(Math.hypot(r,x,y,z)||1);
  r*=f;x*=f;y*=f;z*=f;
  const u=Math.exp(c.scale_0[i]),v=Math.exp(c.scale_1[i]);
  tangent[k]=u*(1-2*(y*y+z*z));tangent[k+1]=2*u*(x*y+r*z);tangent[k+2]=2*u*(x*z-r*y);
  tangent[k+3]=2*v*(x*y-r*z);tangent[k+4]=v*(1-2*(x*x+z*z));tangent[k+5]=2*v*(y*z+r*x);
 }
 if(!tangent.every(Number.isFinite))throw Error('高斯方向或尺度异常');
 cloud=new Neurons({N:n,custom:true,xyz,rgb,feat:feats,radius,...weights});
 const cam={view:1,R:[1,0,0,0,-1,0,0,0,-1],T:[-o[0],o[1],radius*3.2+o[2]],K:[920,920,512,384],size:[1024,768]};
 const mode=weights?'pulse':feats.length?'feature':plain||coef?'colour':'space';
 const originalIds=c.gaussian_id?Uint32Array.from(c.gaussian_id):undefined;
 const cls=tags(c,header,n);
 const transfers=[tangent.buffer,opacity.buffer];
 let sh;
 if(rows&&coef&&Array.from({length:45},(_,j)=>c['f_rest_'+j]).every(Boolean)){
  const dc=new Float32Array(3*n),books=new Float32Array(45*n);
  for(let j=0;j<45;j++){
   const src=c['f_rest_'+j];
   for(let i=0;i<n;i++)books[i*45+j]=src[i]
  }
  for(let j=0;j<3;j++)for(let i=0;i<n;i++)dc[i*3+j]=.5+.2820947918*cols[j][i];
  if(!dc.every(Number.isFinite)||!books.every(Number.isFinite))throw Error('无效球谐系数');
  sh={dc,books,levels:1};transfers.push(dc.buffer,books.buffer)
 }
 postMessage({type:'local',model:{xyz,rgb,opacity,tangent,iso:!rows,originalIds,sh},...cls,mode,dim:feats.length,cam},transfers);
}
onmessage=async({data:q})=>{
 try{
  if(q.type==='open')await open(q.file,q.known);
  else if(q.type==='click'){
   const res=cloud.query(q.seed,q.teacher);
   postMessage({type:'result',ids:res.ids,waves:res.ends,ms:res.dt,seed:q.seed,teacher:q.teacher},[res.ids.buffer])
  }
 }catch(e){postMessage({type:'error',message:String(e.message||e).slice(0,140)})}
};
