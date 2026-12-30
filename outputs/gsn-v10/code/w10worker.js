if(typeof module!=='undefined'&&module.exports)module.exports={decodeArrays,prepare,makeTeacher,Pulses,decodeModel,poseModel,posePicks,synapse};
else{
 importScripts('w10cache.js');
 let common,net,manifest,progress=0,total=0,previous=null;
 // One reversible teacher switch on high-memory desktops. Nothing is prefetched.
 // Count actual backing stores, including unused capacity of typed-array subranges.
 function canHold(value){
  if(!value||!(navigator.deviceMemory>=8))return false;
  const unique=new Set();
  for(const x of [...Object.values(value),...Object.values(value.d),...Object.values(value.patch||{})]){
   if(ArrayBuffer.isView(x)&&x!==common.surface)unique.add(x.buffer)
  }
  let bytes=0;for(const store of unique)bytes+=store.byteLength;
  return bytes<=96*1024*1024
 }
 async function request(path){const r=await fetch(path);check(r.ok,'无法读取 '+path);return r}
 async function load(tag,priority){
  const m=manifest[tag];check(m&&m.n>0&&m.n<1048576&&m.raw<256e6&&m.parts.every(p=>/^[a-z0-9-]+\.bin$/.test(p)));
  const blocks=await Promise.all(m.parts.map(async p=>{
   const b=await(await W10fetch('data10/'+p,priority)).arrayBuffer();
   progress+=b.byteLength;self.postMessage({type:'progress',done:progress,total});return b
  }));
  const blob=new Blob(blocks);check(blob.size===m.packed,'接收的数据不完整');
  if(globalThis.crypto?.subtle&&m.sha){
   const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',await blob.arrayBuffer())),x=>x.toString(16).padStart(2,'0')).join('');
   if(hash!==m.sha){
    const cache=await w10cache;
    for(const p of m.parts)await cache?.delete(new URL('data10/'+p,self.location.href));
    throw Error('资源校验失败，请重试')
   }
  }
  check(typeof DecompressionStream==='function','请使用支持 DecompressionStream 的浏览器');
  const bytes=await new Response(blob.stream().pipeThrough(new DecompressionStream(m.kind))).arrayBuffer();
  return decodeArrays(m,new Uint8Array(bytes))
 }
 async function configure(q){
  const {scene:sc,teacher}=q,first=q.type==='load';
  check(/^[a-z0-9]+$/.test(sc)&&['sam1','sam2','dinov3','radio'].includes(teacher));
  manifest=q.manifest||manifest||await(await request('data10/manifest.json')).json();
  const tag=sc+'-'+teacher,visual=sc+'-gs',geo=sc+'-geo';
  const pose=tag+'-pose',independent=!!manifest[pose];
  if(independent)check(manifest[pose].teacher===teacher&&manifest[tag].teacher===teacher);
  const key=(manifest[pose]?.sha||'')+tag+'@'+manifest[tag].sha+'/'+manifest[tag].graph+'/'+manifest[tag].calibration;
  const cached=!first&&common?.scene===sc&&previous?.key===key?previous:null;
  previous=!first&&canHold(net)?net:null;
  net=null;progress=0;
  total=(cached?0:manifest[tag].packed+(manifest[pose]?.packed||0))+(first?manifest[visual].packed+manifest[geo].packed:0);
  if(!first)check(common?.scene===sc);
  // Base appearance and the selected model's individual geometry have first priority.
  // Only the selected teacher's own fields enter its graph, click kernel and SH moments.
  const baseTask=first?load(visual,'high'):common.base;
  const patchTask=independent?(cached?cached.patch:load(pose,'high')):null;
  const appearance=Promise.all([baseTask,patchTask]).then(([base,patch])=>{
   if(!first&&!independent)return {base,xyz:common.xyz,patch};
   const model=poseModel(base,patch);
   const {xyz,rgb,tangent,opacity,sh}=model,copy=xyz.slice();
   self.postMessage({type:'cloud',teacher,...model},[xyz.buffer,rgb.buffer,tangent.buffer,opacity.buffer,sh.dc.buffer,sh.books.buffer,sh.codes.buffer]);
   return {base,xyz:copy,patch}
  });
  const [gs,geometry,pack,views]=await Promise.all([appearance,first?load(geo,'low'):null,
   cached?null:load(tag,first?'low':'auto'),
   q.cameras||common?.cameras||request('cameras9.json').then(r=>r.json()).then(o=>o[sc])]);
  if(first){
   common=prepare(geometry,gs.base.order,views);common.scene=sc;common.base=gs.base
  }
  common.xyz=gs.xyz;common.policy=manifest[tag].graph;common.calibration=manifest[tag].calibration;
  const t0=performance.now();
  net=cached||makeTeacher(common,pack);net.teacher=teacher;net.key=key;net.patch=gs.patch;
  const picks=posePicks(common,gs.patch);
  self.postMessage({type:'loaded',teacher,cached:!!cached,engine:net.accelerator?'simd':'js',n:common.n,picks,setupMs:performance.now()-t0},Object.values(picks).map(v=>v.buffer))
 }
 self.onmessage=async({data:q})=>{
  try{
   if(q.type==='load'||q.type==='teacher'){await configure(q);return}
   check(net&&net.teacher===q.teacher,'请等候当前模型载入');
   if(q.type==='features'){
    const features=net.d.dictionary.slice();
    self.postMessage({type:'features',teacher:net.teacher,features},[features.buffer]);return
   }
   check(q.type==='click');
   const seed=q.seed;check(Number.isInteger(seed)&&seed>=-1&&seed<net.n);
   const start=performance.now(),out=net.predict(seed),stop=performance.now();
   const fan=seed<0?null:synapse(net,common.xyz,seed,out);
   self.postMessage({type:'result',...out,seed,teacher:q.teacher,ms:stop-start,synapse:fan,synapseMs:performance.now()-stop},[out.ids.buffer])
  }catch(e){self.postMessage({type:'error',message:e.message})}
 }
}
