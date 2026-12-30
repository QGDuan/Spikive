/*
   node code/webadapt_benchmark.cjs viewer [code/webadapt_browser.json]
   Measure complete local-inference wall time in headless Chrome. A scene is
   loaded once in a fresh isolated page, independently of the UI's first view.
   This is not an estimate of GPU renderer time, transfer time or accuracy.
*/
const path=require('node:path'),fs=require('node:fs'),url=require('node:url'),os=require('node:os');
const assert=require('node:assert/strict'),{spawnSync}=require('node:child_process');
const {chromium}=require('playwright');
const base=path.resolve(process.argv[2]||path.join(__dirname,'../viewer'));
const modes=['same','adaptive','guarded','consensus','scale'];
const output=process.argv[3];
const milli=x=>Math.round(x*1e3)/1e3;
const quantile=(arr,p)=>{
 const a=[...arr].sort((x,y)=>x-y),i=(a.length-1)*p,j=Math.floor(i),k=Math.ceil(i);
 return a.length?milli(a[j]*(1-i+j)+a[k]*(i-j)):null
};
function summarize(rows){
 const out={};
 for(const mode of modes){
  const sub=rows.filter(r=>r.mode===mode),times=sub.map(x=>x.hot_ms);
  out[mode]={n:sub.length,under_0_1ms:times.filter(t=>t<.1).length,median_ms:quantile(times,.5),p95_ms:quantile(times,.95),
   mean_ms:times.length?milli(times.reduce((a,b)=>a+b,0)/times.length):null,
   secondary:sub.filter(r=>r.trace.second).length,protected:sub.filter(r=>r.protected).length,with_delayed:sub.filter(r=>r.trace.delayed>0).length,
   with_veto:sub.filter(r=>r.trace.blocked>0).length,with_local_veto:sub.filter(r=>!r.trace.second&&r.trace.blocked>0).length}
 }
 return out
}
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.CHROME||'/usr/bin/google-chrome',args:['--disable-gpu']});
 const records=[],scenes=[];
 try{
  // Load exactly the release scripts under local file: origin, suppressing
  // automatic viewer initialization and retained scene/GPU state.
  const page=await browser.newPage({viewport:{width:1260,height:810}});
  await page.addInitScript(()=>window.addEventListener('DOMContentLoaded',event=>event.stopImmediatePropagation()));
  await page.goto(url.pathToFileURL(path.join(base,'index.html')).href);
  assert.equal(await page.evaluate(()=>!!d||!!request),false);
  const names=await page.evaluate(()=>keys);
  let manifest={};
  if(process.env.WEBADAPT_ALL==='1'){
   const source=spawnSync(process.env.PYTHON||'python',[path.join(__dirname,'webadapt_check.py'),'--coords'],{
    input:JSON.stringify(await page.evaluate(()=>catalog)),encoding:'utf8',
    env:{...process.env,OMP_NUM_THREADS:'1',OPENBLAS_NUM_THREADS:'1',CUDA_VISIBLE_DEVICES:'',PYTHONDONTWRITEBYTECODE:'1'}});
   if(source.status!==0)throw Error(source.stderr||source.error);
   manifest=JSON.parse(source.stdout)
  }
  for(const name of names){
   const result=await page.evaluate(async({name,modes,evaluation})=>{
    pieces.clear();
    const tick=performance.now();
    const d=await loadData(name),load_ms=performance.now()-tick;
    const points=d.points.filter(ex=>ex.seed>=0);
    const stats=[],meta=catalog[name];
    for(let k=0;k<12;k++){
     const p=points[k%points.length];
     for(const mode of modes)d.query(p.seed,mode)
    }
    let position=0;
    for(const ex of [...points,...evaluation]){
     if(ex.seed<0)continue;
     if(ex.protocol){
      const v=d.views.findIndex(c=>c.id===ex.view);
      if(v<0||d['pick'+v][ex.y*d.views[v].w+ex.x]!==ex.seed)throw Error('recorded ray miss')
     }
     // Rotate mode order between clicks to distribute time-varying CPU load.
     const seq=modes.slice(position).concat(modes.slice(0,position));
     position=(position+1)%modes.length;
     for(const mode of seq){
      const s=ex.seed,warm=d.query(s,mode),cost=[];
      for(let run=0;run<5;run++){
       const a=d.query(s,mode);
       if(a.ids.length!==warm.ids.length||a.reads!==warm.reads||a.ends.length!==warm.ends.length)throw Error('query drift');
       cost.push(Math.round(1000*a.dt)/1000)
      }
      const hot_ms=cost.slice().sort((a,b)=>a-b)[2];
      stats.push({scene:name,step:meta.step,seed:s,mode,example:ex.i,title:ex.name,size:ex.size||'supplemental',
       protocol:ex.protocol||'preset',click:ex.click,direction:ex.direction,view:ex.view??d.views[0].id,x:ex.x,y:ex.y,n:warm.ids.length,edges:warm.reads,trace:warm.trace,
       counts:warm.counts,protected:warm.protect,hot_ms,samples_ms:cost})
     }
    }
    return {records:stats,scene:{name,variant:meta.variant,step:meta.step,gaussians:d.N,bytes:meta.bytes,sha256:meta.sha,
      examples:d.points.length,missed:d.points.length-points.length,evaluation:evaluation.filter(x=>x.seed>=0).length,evaluation_misses:evaluation.filter(x=>x.seed<0).length,local_load_ms:Math.round(load_ms*10)/10}}
   },{name,modes,evaluation:manifest[name]||[]});
   records.push(...result.records);
   const s=result.scene;
   const preset=result.records.filter(r=>r.protocol==='preset');
   scenes.push({...s,summary:summarize(preset),evaluation_summary:summarize(result.records.filter(r=>r.protocol==='evaluation'))});
   console.info(name,s.step,'presets',s.examples,'missed',s.missed,'local decode p50 ms',modes.map(m=>summarize(preset)[m].median_ms).join(' / '))
  }
  assert.equal(records.length,scenes.reduce((n,s)=>n+s.examples-s.missed+s.evaluation,0)*modes.length);
  const preset=records.filter(r=>r.protocol==='preset'),evaluated=records.filter(r=>r.protocol==='evaluation');
  const report={
   method:'Offline file in headless Chrome, GPU disabled. JS wall clock including observer, synchronous routing, final propagation and ID construction. No painting, progress, table inspection or network. Median of five per click, one warmup, plus twelve prior rounds per mode per scene. Order rotated per preset. Summary percentiles linearly interpolate between per-click medians. Values below the browser clock quantum may round to zero. Distinct from native timing or ground-truth scores.',
   browser:browser.version(),cpu:os.cpus()[0].model,logical_cpus:os.cpus().length,mode_order:modes,
   bytes:scenes.reduce((x,s)=>x+s.bytes,0),summary:summarize(preset),
   evaluation_summary:summarize(evaluated),
   evaluation_by_size:Object.fromEntries(['small','large','dtu'].map(k=>[k,summarize(evaluated.filter(r=>r.size===k))])),
   by_size:Object.fromEntries(['small','large','dtu','supplemental'].map(k=>[k,summarize(preset.filter(r=>r.size===k))])),
   scenes,records
  };
  console.info(JSON.stringify({presets:report.summary,evaluation:report.evaluation_summary}));
  if(output)fs.writeFileSync(output,JSON.stringify(report)+'\n')
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
