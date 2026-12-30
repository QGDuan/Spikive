// These arrays hold a model's measured co-firing statistics and leaky membrane coefficients.
// The only shared graph information is geometric connectivity. Cached structures must not hold learned links.
function unpackSynapse12(pack,n,order,meta){
 const K=2048;
 check(pack.cells.length===n&&pack.perm.length===K&&pack.gain.length===K*K&&pack.temporal.length===5);
 const codes=new Uint16Array(n),W=new Uint8Array(K*K),p=pack.perm;
 for(let i=0;i<n;i++)codes[order[i]]=p[pack.cells[i]];
 const table=Uint8Array.from({length:meta.levels+1},(_,i)=>Math.round(255*i/meta.levels));
 for(let i=0;i<K;i++){
  const dest=K*p[i],src=K*i;
  for(let j=0;j<K;j++)W[dest+p[j]]=table[pack.gain[src+j]]
 }
 return {codes,W,weights:Array.from(pack.temporal)};
}
if(typeof module!=='undefined'&&module.exports)module.exports={decodeArrays,prepare,makePure11,features,decodeModel,pooled11,poseModel,posePicks,synapse,vector12,unpackSynapse12,topology12};
else{
 importScripts('cache12.js');
 let common,net,manifest,previous,progress,total;
 const desktop=navigator.deviceMemory>=8;
 const post=(m,t=[])=>self.postMessage(m,t);
 async function load(key,priority){
  const m=manifest[key];check(m&&m.n>0&&m.n<1048576&&m.raw<256e6&&m.parts.every(p=>/^[a-z0-9-]+\.bin$/.test(p)));
  const raw=await W10read(m,'data10/',priority,size=>{progress+=size;post({type:'progress',done:progress,total})});
  return decodeArrays(m,new Uint8Array(raw))
 }
 async function configure(q){
  const {scene,teacher}=q;
  const first=q.type==='load';
  const tag=scene+'-'+teacher,base=scene+'-gs',geo=scene+'-geo',pose=tag+'-pose',syn=tag+'-syn';
  if(q.manifest)manifest=q.manifest;
  const m=manifest[tag],s=manifest[syn];
  check(manifest[pose].teacher===teacher&&m.teacher===teacher&&s.teacher===teacher&&s.featureSha===m.featureSha&&s.n===m.n);
  const key=tag+'@'+m.sha+'/'+s.sha;
  const cached=!first&&!q.file&&common?.scene===scene&&(net?.key===key||previous?.key===key)?(net?.key===key?net:previous):null;
  previous=!first&&desktop&&net?.key?net:null;
  net=null;progress=0;
  const useFile=!!q.file,webFile=useFile&&q.file.size===m.webBytes;
  total=(first?manifest[base].packed+manifest[geo].packed:0)+(cached?0:manifest[pose].packed+s.packed+(webFile?0:m.packed));
  if(!first)check(common?.scene===scene);
  const start=performance.now(),timing={};
  // Begin all resources without sequential cache/network round trips. Decode the appearance before the graph.
  const baseTask=first?load(base,'high'):Promise.resolve(common.base);
  const patchTask=cached?Promise.resolve(cached.patch):load(pose,'high');
  const visual=Promise.all([baseTask,patchTask]).then(([g,patch])=>{
   const t=performance.now(),model=poseModel(g,patch);
   const {xyz,rgb,opacity,tangent,sh}=model,copy=xyz.slice();
   post({type:'cloud',teacher,...model},[xyz.buffer,rgb.buffer,opacity.buffer,tangent.buffer,sh.dc.buffer,sh.codes.buffer,sh.books.buffer]);
   timing.appearance=performance.now()-t;
   return {g,patch,xyz:copy};
  });
  const baseGraph=first?Promise.all([baseTask,load(geo,'auto')]).then(([g,x])=>{
    const t=performance.now();
    const a=prepare(x,g.order,q.cameras);
    a.base=g;a.scene=scene;
    timing.geometry=performance.now()-t;
    return a;
  }):Promise.resolve(common);
  const synapseTask=cached?null:Promise.all([baseTask,load(syn,'auto')]).then(([g,x])=>{
    const t=performance.now(),out=unpackSynapse12(x,m.n,g.order,s);timing.synapse=performance.now()-t;return out
  });
  const ownTask=q.file?native11(q.file,m):null;
  const fieldTask=cached||webFile?null:Promise.all([baseTask,load(tag,'auto')]).then(([g,x])=>{
    const t=performance.now(),rows=useFile?null:vector12(x,m.n,g.order);
    timing.field=performance.now()-t;return {rows,readout:x.readout.slice()}
  });
  const [vis,graph,link,own,pack]=await Promise.all([visual,baseGraph,synapseTask,ownTask,fieldTask]);
  const t=performance.now();
  common=graph;
  common.xyz=own?.xyz||vis.xyz;
  if(cached)net=cached;
  else{
   net=makePure11({n:m.n,xyz:common.xyz,adj:common.adj,topology:common.topology,...link},own?.f||pack.rows.f,'learned-'+s.style);
   net.teacher=teacher;net.key=useFile?null:key;net.patch=vis.patch;
   net.head=own?.readout||pack.readout;net.engine=useFile?'file':pack.rows.path
  }
  check(net.head?.length===264836);
  const head=net.head.slice().buffer,picks=posePicks(common,vis.patch);
  timing.initialize=performance.now()-t;timing.total=performance.now()-start;
  post({type:'loaded',teacher,cached:!!cached,engine:net.engine,policy:net.stats,head,native:useFile,n:m.n,picks,setupMs:timing.initialize,timing,synapseSha:s.sha},[head,...Object.values(picks).map(v=>v.buffer)]);
 }
 self.onmessage=async({data:q})=>{
  try{
   if(q.type==='park'){previous=null;return}
   if(q.type==='load'||q.type==='teacher'){await configure(q);return}
   check(net&&net.teacher===q.teacher,'请等候当前模型载入');
   if(q.type==='features'){const f=net.d.dictionary.slice();post({type:'features',teacher:q.teacher,features:f},[f.buffer]);return}
   check(q.type==='click');
   const seed=q.seed;check(Number.isInteger(seed)&&seed>=-1&&seed<net.n);
   const start=performance.now(),out=net.predict(seed),stop=performance.now();
   const pooled=pooled11(net.d.dictionary,out.ids);
   const fan=seed<0?null:synapse(net,common.xyz,seed,out);
   post({type:'result',...out,pooled,seed,teacher:q.teacher,ms:stop-start,synapse:fan,synapseMs:performance.now()-stop-pooled.ms},[out.ids.buffer])
  }catch(e){post({type:'error',message:e.message})}
 }
}
