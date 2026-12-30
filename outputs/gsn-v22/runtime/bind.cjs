'use strict';
/** A family has one membrane even when the current FHGS state has many
 * physical rows. Emit physical IDs for the picked PLY only, on the same ray.
 * No object names or cached selections enter open() or query(). */
const fs=require('node:fs'),assert=require('node:assert/strict');
const {field,sha}=require('../code/field22.cjs');
const {pixelRay}=require('../../gsn-v19/runtime/camera.cjs');
const native=require('../../gsn-v18/robot/picker.node');
const load=(p)=>JSON.parse(fs.readFileSync(p));
function owner(dir,arm,m) {
  const prefix=dir+'/'+arm,meta=load(prefix+'.json');
  assert.equal(meta.teacher,m.teacher);assert.equal(meta.scene,m.scene);assert.equal(meta.model22,m.model22);
  assert.equal(meta.anchor,m.ply);assert.equal(meta.feature,m.feature);
  const source=fs.readFileSync(prefix+'.ply'),uidBuf=fs.readFileSync(prefix+'.uid');
  assert.equal(sha(source),meta.ply_sha);assert.equal(sha(uidBuf),meta.u16_index);
  const ids=new Int32Array(uidBuf.buffer.slice(uidBuf.byteOffset,uidBuf.byteOffset+uidBuf.byteLength));
  assert.equal(meta.n,ids.length);assert.equal(source.length,meta.header+440*ids.length);
  const head=new Int32Array(m.total).fill(-1),next=new Int32Array(ids.length);
  for(let i=ids.length-1;i>=0;i--){
    const u=ids[i];assert(u>=0&&u<m.total);next[i]=head[u];head[u]=i;
  }
  const tree=native.prepare(source.subarray(meta.header));
  function expand(selection,seed){
    if(seed<0)return {waves:[],ids:new Int32Array()};
    let count=0;
    for(const u of selection.ids)for(let i=head[u];i!==-1;i=next[i])count++;
    const result=new Int32Array(count),waves=[];
    let cap=0,k=0;
    for(const end of selection.waves){
      for(;k<end;k++)for(let i=head[selection.ids[k]];i!==-1;i=next[i])result[cap++]=i;
      if(cap!==(waves.at(-1)||0))waves.push(cap)
    }
    assert.equal(cap,count);const i=result.indexOf(seed);assert(i>=0);result[i]=result[0];result[0]=seed;
    return {waves,ids:result}
  }
  return {meta,tree,ids,expand};
}
function open(dir,method,backend={field}) {
  const {make,m}=backend.field(dir),model=make(m.methods[method]);
  const registry=new Map();
  for(const file of ['../objects/cameras.json','../objects/extra/cameras.json','../objects/extra/input_gap/cameras.json','../confirm/objects/cameras.json','../rate/objects/cameras.json']){
    for(const c of require(file)[m.scene]||[]){
       const r=registry.get(c.view);
       if(r)assert.deepEqual([r.R,r.T,r.K],[c.R,c.T,c.K]);
       registry.set(c.view,c);
    }
  }
  const bytes=fs.readFileSync(dir+'/groupspread.codes');
  assert.equal(sha(bytes),m.packs.groupspread.codes);
  const code=new Uint16Array(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.length));
  model.net.finish();
  for(const s of m.prime||[])model.predict(s);
  return {bind(arm){
      const active=owner(dir,arm,m);
      function query(q){
         if('ids'in q||'seed'in q||'selection'in q||'teacher'in q)throw Error('Supply a ray or one pixel only');
         const cpu=process.cpuUsage(),t0=performance.now(),{frame}=pixelRay(q,registry,false);
         const hit=native.pick(active.tree,frame,false)[0];
         const uid=hit<0?-1:active.ids[hit],t1=performance.now();
         const sel=model.predict(uid),t2=performance.now();
         const result=active.expand(sel,hit),t3=performance.now(),dt=process.cpuUsage(cpu);
         const mother=uid<0?-1:model.parent[uid],address=mother<0?0:code[mother];
         const status=mother<0?'ray_miss':!address?'missing_feature':sel.ids.length<=1?'seed_only':'selection';
         return {hit,uid,mother,address,status,needsAnotherView:status!=='selection',n:result.ids.length,sourceN:sel.ids.length,sourceHash:sha(sel.ids),
           idsHash:sha(result.ids),waves:result.waves,events:sel.events,ray:t1-t0,seg:t2-t1,expand:t3-t2,ms:t3-t0,
           cpu:(dt.user+dt.system)/1000,ids:q.includeIds?Array.from(result.ids):undefined,
           ownerIds:q.includeOwners?Array.from(sel.ids):undefined};
      }
      return {query,meta:{...active.meta,modelC:m.modelC}}
    },verify:model.validate};
}
module.exports={open};
if(require.main===module){
  const [dir,method,arm]=process.argv.slice(2),engine=open(dir,method);
  if(arm==='batch'){
     const rays=load(dir+'/rays.json');
     for(const k of rays.arms){
        const active=engine.bind(k);
        for(const q of rays.warm)active.query(q);
        const rows=rays.test.map(q=>active.query({...q,includeIds:true,includeOwners:true}));
        const body=fs.openSync(dir+'/'+k+'.ids','w');
        for(const r of rows){
           fs.writeFileSync(body,Buffer.from(Int32Array.from(r.ownerIds).buffer));
           fs.writeFileSync(body,Buffer.from(Int32Array.from(r.ids).buffer));
           delete r.ownerIds;delete r.ids;
        }
        fs.closeSync(body);engine.verify();
        fs.writeFileSync(dir+'/'+k+'.answer',JSON.stringify(rows))
     }
  }else{
     const active=engine.bind(arm);
     console.log(JSON.stringify({...active.meta,method}));
     const rl=require('node:readline').createInterface({input:process.stdin});
     rl.on('line',line=>{try{console.log(JSON.stringify(active.query(JSON.parse(line))))}catch(e){console.log(JSON.stringify({error:e.message}))}});
     rl.on('close',engine.verify)
  }
}
