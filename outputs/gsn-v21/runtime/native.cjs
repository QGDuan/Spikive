'use strict';
// Single-field instance path. No vocabulary, class head, 2D mask, or other teacher.
const fs=require('node:fs'),assert=require('node:assert/strict');
const {field,sha}=require('./nativefield.cjs');
const {pixelRay}=require('../../gsn-v19/runtime/camera.cjs');
const native=require('../../gsn-v18/robot/picker.node');
function open(dir,label) {
  const tick=performance.now(),{m,make}=field(dir),unit=make(m.methods[label]);
  const source=fs.readFileSync(dir+'/points.ply');
  assert.equal(sha(source),m.ply);assert.equal(source.length,m.header+m.total*440);
  const tree=native.prepare(source.subarray(m.header));
  const registry=new Map(require('../objects/cameras.json')[m.scene].map(v=>[v.view,v]));
  unit.net.finish();
  const afterCompile=performance.now();
  // Warm multiple activation sizes using only this branch's training stimuli.
  // Retain no memberships. Costs are charged to startup.
  for(const index of m.prime)unit.predict(index);
  const primeMs=performance.now()-afterCompile;
  const meta={primeMs,scene:m.scene,teacher:m.teacher,feature:m.feature,model:m.model21,ply:m.ply,method:label,load:performance.now()-tick};
  function query(q) {
    if('seed'in q||'ids'in q||'mask'in q||'teacher'in q||'category'in q)throw Error('Only a ray or a calibrated pixel is accepted');
    const cpu=process.cpuUsage(),t0=performance.now();
    const {frame}=pixelRay(q,registry,false);
    const seed=native.pick(tree,frame,false)[0],t1=performance.now();
    const out=unit.predict(seed),t2=performance.now(),dt=process.cpuUsage(cpu);
    return {seed,count:out.ids.length,elapsed:t2-t0,cpu:(dt.user+dt.system)/1000,ray:t1-t0,
        instance:t2-t1,pulse:out.propagateMs,anchor:out.anchorMs,events:out.events,waves:out.waves,ids_sha:sha(out.ids),
        ids:q.includeIds?Array.from(out.ids):undefined};
  }
  return {meta,query,verify:unit.validate}
}
module.exports={open};
if(require.main===module){
  const [dir,label,mode]=process.argv.slice(2);
  const engine=open(dir,label);
  if(mode==='batch'){
    const rays=JSON.parse(fs.readFileSync(dir+'/rays.json'));
    for(const r of rays.warm)engine.query(r);
    const rows=rays.test.map(x=>({...x,...engine.query(x)}));
    engine.verify();
    fs.writeFileSync(dir+'/results.json',JSON.stringify({...engine.meta,rows}))
  }else{
    const rl=require('node:readline').createInterface({input:process.stdin});
    console.log(JSON.stringify(engine.meta));
    rl.on('line',line=>{
       try{console.log(JSON.stringify(engine.query(JSON.parse(line))))}
       catch(e){console.log(JSON.stringify({error:e.message}))}
    }).on('close',engine.verify)
  }
}
