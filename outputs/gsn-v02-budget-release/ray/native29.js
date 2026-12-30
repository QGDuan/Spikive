'use strict';
// Reconstruct the original 48 PLY float32s, verify them, then apply the
// FHGS DC scale and intercept once. No graph, labels or point assignments.
function words29(raw,n){
 if(!(raw instanceof ArrayBuffer)||raw.byteLength!==n*192||n<1||n>=1048576)throw Error('原始颜色长度异常');
 const bytes=new Uint8Array(raw),size=n*48,u=new Uint32Array(size);
 for(let i=0;i<size;i++)u[i]=bytes[i]|bytes[size+i]<<8|bytes[size*2+i]<<16|bytes[size*3+i]<<24;
 return u.buffer
}
function unpackColors29(buffer,n){
 const dc=new Float32Array(buffer,0,n*3);
 for(let i=0;i<dc.length;i++)dc[i]=.5+.28209479177387814*dc[i];
 return {dc,books:new Float32Array(buffer,n*12),levels:1,codes:null}
}
if(typeof module!=='undefined'&&module.exports)module.exports={words29,unpackColors29};
else{
 importScripts('cache12.js');
 self.onmessage=async({data:{scene,m}})=>{
  try{
   if(!/^[a-z0-9]+$/.test(scene)||m.parts.length!==1||m.parts[0]!==scene+'-sam2-'+m.sha.slice(0,20)+'.bin'||m.raw!==m.n*192||m.raw>160e6)throw Error('原始颜色来源无效');
   const start=performance.now(),raw=await W10read(m,'color29/','high');
   const at=performance.now(),data=words29(raw,m.n);
   const sha=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',data)),x=>x.toString(16).padStart(2,'0')).join('');
   if(m.colorSha!==sha)throw Error('原始颜色校验失败');
   const sh=unpackColors29(data,m.n);
   // Transfer a second copy for the isolated rendering worker. The
   // UI copy lives only for this active scene's SH inspector.
   const copy=data.slice(0);
   self.postMessage({sha,sh,copy,download:at-start,total:performance.now()-start},[data,copy])
  }catch(e){self.postMessage({error:e.message})}
 }
}
