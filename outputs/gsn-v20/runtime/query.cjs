'use strict';
const assert=require('node:assert/strict'),fs=require('node:fs'),zlib=require('node:zlib'),path=require('node:path');
const {pixelRay}=require('../../gsn-v19/runtime/camera.cjs'),{field,sha}=require('../code/field20.cjs');
const native=require('../../gsn-v18/robot/picker.node'),{boot,lib}=require('../../gsn-v18/robot/webfield.cjs');
const root=path.resolve(__dirname,'../../gsn-v18/ray');
const {GSNClassifier18}=require(root+'/inference18.js');
const heads=JSON.parse(fs.readFileSync(root+'/heads18.js','utf8').trim().slice('const Heads18='.length,-1));
function weights(h){
  const buf=Buffer.concat(h.parts.map(k=>fs.readFileSync(root+'/'+k)));assert.equal(sha(buf),h.sha);
  const bytes=zlib.inflateSync(buf);assert.equal(bytes.length,h.raw);
  return bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength)
}
const now=()=>performance.now();
function open(dir,name){
  const begin=now(),{m,make}=field(dir),model=make(m.methods[name]),{net,parent,predict}=model;
  const key=m.scene+'-'+m.teacher,h=heads[key],p=boot.packs[key],v=boot.latent.vocabulary;
  assert(h&&h.field===p.sha&&h.source===m.feature&&h.model===m.teacher&&h.n===m.n);
  const src=fs.readFileSync(dir+'/points.ply');assert.equal(sha(src),m.ply);
  assert.equal(src.length,m.header+m.total*440);
  const tree=native.prepare(src.subarray(m.header));
  const registry=new Map([...boot.catalog[m.scene],...require("../objects/cameras.json")[m.scene],...require("../large/objects/cameras.json")[m.scene]].map(c=>[c.view,c]));
  const marks=new Uint32Array(m.n),ids=new Int32Array(m.n);
  let epoch=0;
  net.finish();
  const cls=GSNClassifier18.bind(weights(h),weights(v),m.n);
  assert.equal(cls.count,0);
  const state={scene:m.scene,teacher:m.teacher,method:name,feature:m.feature,unit:model.unit,head:h.sha,vocabulary:v.sha,
       alignment:m.teacher==='radio'?'radio-native':'radio-aligned',ply:m.ply,n:m.n,physical:m.total,load:now()-begin};
  function query(q){
    const begin=now(),ray=pixelRay(q,registry,false);
    const seed=native.pick(tree,ray.frame,false)[0],hit=now();
    const result=predict(seed),inst=now();
    const out={seed,ids:result.ids,waves:result.waves,events:result.events};
    let n=0;
    if(++epoch===0xffffffff){marks.fill(0);epoch=1}
    for(const i of result.ids){
        const k=parent[i];
        if(marks[k]!==epoch){marks[k]=epoch;ids[n++]=k}
    }
    out.families=n;
    // Each frozen physical family contributes at most one unit feature.
    const pool=lib.pooled11(net.d.dictionary,ids.subarray(0,n));
    const pooled=now();
    out.mean=pool.mean;out.observed=pool.seen;out.prediction=null;out.category=null;
    if(q.semantic!==false&&pool.seen&&pool.mean.some(v=>v!==0)){
        const pred=out.prediction=cls.forward(pool);
        out.category=boot.classes[pred.top[0].key].zh;
    }
    const done=now();
    out.timings={ray:hit-begin,instance:inst-hit,propagation:result.propagateMs,pooling:pooled-inst,
           mlp:out.prediction?.mlpMs||0,linear:out.prediction?.linearMs||0,classification:done-pooled,total:done-begin};
    return out
  }
  return {query,state,check(){model.validate();return cls.count}}
}
module.exports={open};
if(require.main===module){
  const dir=process.argv[2],method=process.argv[3],engine=open(dir,method);
  if(process.argv[4]==='batch'){
      const prompts=JSON.parse(fs.readFileSync(dir+'/rays.json','utf8'));
      const warm=prompts.dev;
      const prev=engine.check();
      const ref=engine.query({...warm[0],semantic:false});assert.equal(engine.check(),prev);
      for(const q of warm)engine.query(q);
      const pass=engine.query(warm[0]);assert.equal(sha(ref.ids),sha(pass.ids));
      const count=engine.check(),rows=[];
      for(const q of prompts.test){
          const cpu=process.cpuUsage(),a=now(),o=engine.query(q),elapsed=now()-a,dt=process.cpuUsage(cpu);
          const pr=o.prediction;
          rows.push({...q,seed:o.seed,n:o.ids.length,families:o.families,observed:o.observed,events:o.events?.events||0,ids:sha(o.ids),mean:sha(o.mean),
             score:pr?sha(pr.scores):'',top:pr?.top.map(k=>k.key)||[],predicted:o.category||'',forward:pr?.call||0,
             ...o.timings,elapsed,cpu:(dt.user+dt.system)/1000});
      }
      assert.equal(engine.check()-count,rows.filter(q=>q.forward>0).length);
      fs.writeFileSync(dir+'/'+method+'.json',JSON.stringify({state:engine.state,rows,count}));
  }else{
      console.error(JSON.stringify(engine.state));
      const reader=require('node:readline').createInterface({input:process.stdin});
      reader.on('line',line=>{
          try{
              const q=JSON.parse(line),out=engine.query(q);
              console.log(JSON.stringify({seed:out.seed,n:out.ids.length,families:out.families,observed:out.observed,
                 category:out.category,top:out.prediction?.top,mean:Array.from(out.mean),ms:out.timings,events:out.events,
                 ids:q.includeIds?Array.from(out.ids):undefined}))
          }catch(err){console.log(JSON.stringify({error:String(err)}))}
      });
      reader.on('close',()=>engine.check());
  }
}
