'use strict';
// The W14 runtime is imported only for the independent W14 branch. All
// other requests receive the same optical data and row binding.
importScripts('lineage32.js');
let graphMode=null,bound;
const send=(x,t=[])=>self.postMessage(x,t);
function install(network){
 if(graphMode===null){
  graphMode=!!network;
  if(graphMode){
   // Use the original module exports without running the archival loader.
   self.module={exports:{}};
   importScripts('worker29.js');delete self.module;
   importScripts('cache12.js','multi29.js')
  }else importScripts('geometry28.js');
  self.onmessage=handle
 }
 check(graphMode===!!network,'切换分割版本时需要新的模型线程')
}
const digest35=async v=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',v)),x=>x.toString(16).padStart(2,'0')).join('');
// Only two following chunks are prefetched. Never keep a second Blob or
// a duplicate copy of all the packed weights alive while inflating.
async function stream35(m,tag,progress){
 check(m.kind==='deflate'&&m.parts?.length===m.pieces?.length&&m.parts.length>0&&m.parts.length<=32&&m.raw>0&&m.raw<256e6,'W14 分块参数不完整');
 const piece=async i=>{
  const file=m.parts[i];
  check(file===tag+m.sha.slice(0,20)+'-'+i+'.bin'&&/^[a-f0-9]{64}$/.test(m.pieces[i]),'W14 资源路径无效');
  const url='w14d/'+file;
  for(let k=0;k<2;k++){
   const x=await (await W10fetch(url,'auto',!!k)).arrayBuffer();
   if(x.byteLength<=8388608&&await digest35(x)===m.pieces[i]){
    progress(x.byteLength);return new Uint8Array(x)
   }
   const cache=await storage12();
   await cache?.delete(new URL(url,self.location.href).href).catch(()=>{})
  }
  throw Error('W14 权重分块校验失败')
 };
 let next=0,packed=0;const pending=[];
 function fill(){
  while(next<m.parts.length&&pending.length<3)pending.push(piece(next++).catch(error=>({error})))
 }
 const input=new ReadableStream({start:fill,async pull(c){
  if(!pending.length){c.close();return}
  const part=await pending.shift();if(part.error)throw part.error;
  packed+=part.length;c.enqueue(part);fill()
 }});
 const output=new Uint8Array(m.raw),reader=input.pipeThrough(new DecompressionStream('deflate')).getReader();
 let offset=0;
 for(;;){
  const {done,value}=await reader.read();if(done)break;
  output.set(value,offset);offset+=value.length
 }
 check(packed===m.packed&&offset===m.raw,'W14 权重长度不匹配');
 return output
}
async function initGraph(q,m,progress,shown){
 const g=q.network,n=m.n;
 check(g.mode==='physical35'&&g.n===n&&g.xyzSha===m.xyzSha&&g.geometrySha===m.geometrySha&&m.w14Mode==='physical35'&&g.featureSha===g.fSha,'W14 与本场实际高斯不一致');
 if(bound?.sha===g.sha)return {cached:true,...bound};
 check(g.edges?.source===g.sha,'W14 出边权重来源异常');
 let [bytes,edges]=await Promise.all([stream35(g,q.scene+'-',progress),stream35(g.edges,q.scene+'-fixed-',progress)]);
 // The optical payload is required to draw a valid pose. Give that first
 // pose priority over the potentially long graph construction.
 await shown;
 const {xyz,adj,codes,W,f,temporal,end14}=decodeArrays(g,bytes);
 bytes=null;
 const [xSha,fSha]=await Promise.all([digest35(xyz),digest35(f)]);
 check(xSha===g.xyzSha&&fSha===g.fSha&&temporal.length===5&&end14.length===4,'W14 坐标、特征或参数不匹配');
 const weights=Array.from(temporal),read14=Array.from(end14);
 // W is a view over the full raw packet. Copy exactly its 4 MiB.
 const net=makePure11({n,xyz,adj,codes,W:W.slice(),weights,read14},f,'learned-odds');
 check(net.hydrate18(edges),'W14 出边数不匹配');
 check(await digest35(net.d.local)===g.graphSha,'W14 图的权重或顺序不匹配');
 return bound={sha:g.sha,featureSha:g.featureSha,graphSha:g.graphSha,xyz,net,scene:q.scene}
}
function answerGraph(q){
 const {net,xyz,sha}=bound;
 check(q.teacher==='sam2'&&net&&Array.isArray(q.prompts),'请等待 W14 就绪');
 const rows=q.prompts,start=performance.now(),out=predictMany29(net,rows),stop=performance.now();
 const seed=rows.filter(r=>r.label).at(-1).id;
 const pooled=pooled11(net.d.dictionary,out.ids);
 const fan=branch29(net,xyz,seed,out,rows,synapse);
 send({type:'result',ticket:q.ticket,...out,pooled,seed,n:net.n,networkSha:sha,featureSha:bound.featureSha,graphSha:bound.graphSha,teacher:q.teacher,ms:stop-start,
   synapse:fan,synapseMs:performance.now()-stop-pooled.ms},[out.ids.buffer])
}
async function handle({data:q}){
 if(q.type==='park')return;
 try{
  if(q.type==='click'){answerGraph(q);return}
  install(q.network);
  const {teacher:t,scene:sc,cameras}=q;
  check(t==='sam2'&&!q.file&&['load','teacher'].includes(q.type)&&(/^d_[A-Za-z0-9_]+$/.test(sc)),'需要扩展场景的 SAM2 原始几何');
  const start=performance.now(),m=q.manifest[sc+'-sam2'];
  const direct=!!q.network;
  check(m.w14Mode==='physical35'&&m.xyzSha===q.xyzSha&&m.n===q.n,'当前重建与物理点序不一致');
  check(m.teacher===t&&m.source===sc.slice(2)&&m.n>0&&m.n<1048576&&m.raw<256e6);
  const dir=m.series===31?'rgb31/':'data33/';
  check(m.dir===dir&&!(direct&&m.series===31)&&q.geometrySha===m.geometrySha,'光学包与解码版本不一致');
  check(m.parts.length===1&&m.parts[0]===sc+'-'+m.sha.slice(0,16)+'.bin','渲染包不匹配');
  let done=0,signal;
  const progress=bytes=>send({type:'progress',done:done+=bytes,total:(q.displaySha?0:m.packed)+(q.network?.packed||0)+(q.network?.edges?.packed||0)});
  const shown=new Promise(ok=>signal=ok);
  const graph=direct?initGraph(q,m,progress,shown).catch(error=>({error})):null;
  if(q.displaySha){
   check(q.displaySha===m.geometrySha,'缓存的三维重建不匹配');
   signal();
   const ready=await graph;if(ready?.error)throw ready.error;
   const net=ready?.net;
   send({type:'loaded',teacher:t,n:m.n,engine:net?'W14':'Optical',head:net?new ArrayBuffer(0):null,policy:net?.stats,
     reuseOptics:q.displaySha,cached:!!ready?.cached,networkSha:ready?.sha,timing:{appearance:0,total:performance.now()-start}});
   return
  }
  const raw=await W10read(m,dir,'high',progress);
  const a=decodeArrays(m,new Uint8Array(raw)),n=m.n;
  const {xyz,tangent,dc}=a,opacity=a.opacity.slice();
  check(xyz.length===3*n&&tangent.length===6*n&&dc.length===3*n&&opacity.length===n&&a.sh.length===45*n);
  check(await digest35(xyz)===m.xyzSha,'光学坐标摘要不匹配');
  const rgb=new Uint8ClampedArray(3*n);
  for(let k=0;k<rgb.length;k++)rgb[k]=255*dc[k];
  const books=new Float32Array(45*n),half=new Float32Array(65536);
  for(let i=0;i<half.length;i++)half[i]=halfword(i);
  for(let i=0;i<books.length;i++)books[i]=half[a.sh[i]];
  let colorDegree=0;
  for(let i=0;i<books.length&&colorDegree<3;i++)if(books[i])
   colorDegree=Math.max(colorDegree,i%15>=8?3:i%15>=3?2:1);
  const sh={dc,books,levels:1,codes:null};
  const model={xyz,tangent,opacity,rgb:new Uint8Array(rgb.buffer),sh,colorDegree};
  const cam=cameras.find(c=>c.view===q.view14);
  check(!!cam,'当前机位不属于所选场景');
  const initial14=camera14(model,cam);
  const render14={vertices:initial14.vertices.slice(),axes:initial14.axes.slice(),camera:cam,
      model:{opacity:opacity.slice(),sh:{...sh,dc:dc.slice(),books:books.slice()}}};
  const buffers=[xyz.buffer,rgb.buffer,opacity.buffer,tangent.buffer,dc.buffer,books.buffer,initial14.vertices.buffer,initial14.axes.buffer,
                 render14.vertices.buffer,render14.axes.buffer,render14.model.opacity.buffer,render14.model.sh.dc.buffer,render14.model.sh.books.buffer];
  self.postMessage({type:'cloud',teacher:t,owner14:'extra/'+m.geometrySha,geometrySha:m.geometrySha,...model,initial14,render14},buffers);
  signal();
  const picks={};
  for(const c of cameras){
    const v=a['pick'+c.view];check(v instanceof Int32Array&&v.length===c.size[0]*c.size[1]);
    picks[c.view]=v
  }
  const appearance=performance.now()-start;
  const graphReady=await graph;
  if(graphReady?.error)throw graphReady.error;
  const net=graphReady?.net;
  send({type:'loaded',teacher:t,picks,n,engine:net?'W14':'Optical',head:net?new ArrayBuffer(0):null,policy:net?.stats,
    cached:!!graphReady?.cached,networkSha:graphReady?.sha,timing:{appearance,total:performance.now()-start}},Object.values(picks).map(p=>p.buffer))
 }catch(e){send({type:'error',ticket:q.ticket,message:e.message})}
}
self.onmessage=handle;
