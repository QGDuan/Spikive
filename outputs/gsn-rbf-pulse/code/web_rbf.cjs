// Offline UI, solver and basis checks. Run with node code/web_rbf.cjs.
// Set PYTHON, CHROME or NODE_PATH for other installations. Pass the optional
// variables STUDIO_SHOTS and STUDIO_BENCH for screenshots or warm JS timings.
const assert = require('node:assert/strict');
const fs = require('node:fs'), path = require('node:path');
const {pathToFileURL} = require('node:url'), {execFileSync} = require('node:child_process');
let pw;
try{pw = require('playwright')}catch{
 pw = require('playwright')
}
const root = path.resolve(__dirname, '..');
const shots = process.env.STUDIO_SHOTS, bench = process.env.STUDIO_BENCH;
const python = process.env.PYTHON || 'python3';
const scenes = ['scan97','scan24','bonsai','room','lounge','truck','horse','garden'];
function references(){
 const code = String.raw`
import json, csv, os, sys
import numpy as np
from pathlib import Path
from rbf_engine import Packed
from relay_engine import Relay,TESTS
from focus_engine import Focus

base = Path('..')
main = os.environ.get('STUDIO_MODEL','rbf')
def read(tag):
    with (base / 'metrics' / ('scores_'+tag+'.csv')).open(encoding='utf-8-sig') as f:
        return [r for r in csv.DictReader(f) if r['source']=='True']
def probe(field, seed):
    c=field[seed].astype('f8')
    out=[]
    for u,vec in zip((.05,.36,.75,1.4,1.60,1.65),((.7,.9,.2),(.1,.3,-1),(-1,0,.1),(.22,.46,-.2),(.7,-.4,.91),(.6,.8,.9))):
        x,y,z=np.asarray(vec)/np.linalg.norm(vec)
        Y=np.array([.28209479177387814,-.4886025119029199*y,.4886025119029199*z,-.4886025119029199*x,1.0925484305920792*x*y,-1.0925484305920792*y*z,.31539156525252005*(2*z*z-x*x-y*y),-1.0925484305920792*x*z,.5462742152960396*(x*x-y*y)])
        R=np.exp(-.5*((u-np.arange(5)*.36)/.225)**2)
        t=np.clip((1.65-u)/.3,0,1)
        v=np.clip(t*t*(3.-2*t)*(R@c@Y)/R.sum(),0,1)
        out.append((u,[x,y,z],v))
    return out
rows=read('pulse')
names={'pulse':'pulse','near_pulse':'near','shOnly':'L2','shCheck':'check','neural':'pulse_gate','remote':'global'}
for key in ('rbf','focus','relay'):
    if (base/f'metrics/scores_{key}.csv').exists():
        names[key]=key
old={method:read(name) for method,name in names.items()}
group={}
for sc in sorted({r['scene'] for r in rows}):
    engine=Packed(base/'models'/(sc+'_'+main+'.bin'))
    rel=Relay(sc,*TESTS['relay'])
    focus=Focus(sc,main,.85,.50)
    c=np.load(base/'models'/(sc+'_field.npz'))['c']
    samples=[]
    for i,r in enumerate(rows):
        if r['scene']!=sc:continue
        s=int(r['seed'])
        item={k:int(r[k]) for k in ['seed','src','x','y','click','idx']}
        item.update(direction=r['direction'],size=r['size'])
        if s>=0:
            ids,ends,reads=engine.click(s)
            ids2,ends2,reads2=rel.click(s)
            ids3,ends3,reads3=focus.click(s)
            item.update(seq3=ids3.tolist(),ends3=ends3.tolist(),reads3=reads3,enabled=bool(focus.index[s]>=0))
            item.update(seq2=ids2.tolist(),ends2=ends2.tolist(),reads2=reads2,lookups=int(rel.meta[3]),second=bool(rel.meta[0]))
            item.update(seq=ids.tolist(),ends=ends.tolist(),reads=reads,samples=probe(c,s),ref={})
            for key,ref in old.items():
                row=ref[i]
                assert int(row['seed'])==s and row['scene']==sc
                item['ref'][key]=[int(row['hash']),int(row['n']),int(row['waves'] or 0),int(row['reads'] or 0)]
        samples.append(item)
    group[sc]=samples
print(json.dumps(group))
`;
 return JSON.parse(execFileSync(python,['-c',code],{cwd:__dirname,maxBuffer:32<<20,
   env:{...process.env,PYTHONDONTWRITEBYTECODE:'1',OPENBLAS_NUM_THREADS:'1'}}).toString())
}
(async()=>{
 const ref = references(),errors=[];
 const b = await pw.chromium.launch({executablePath:process.env.CHROME||'/usr/bin/google-chrome',args:['--disable-gpu']});
 const p = await b.newPage({viewport:{width:1536,height:950}});
 const url=pathToFileURL(path.join(root,'viewer/index.html')).href;
 p.setDefaultTimeout(25000);
 p.on('pageerror',e=>{errors.push(e.message);console.error(e)});
 p.on('request',r=>{if(/^https?:/.test(r.url()))errors.push('unexpected external request '+r.url())});
 if(shots)fs.mkdirSync(shots,{recursive:true});
 async function shot(name){if(shots)await p.screenshot({path:path.join(shots,name+'.png')})}
 try{
  await p.goto(url);
  const checks=[],timing=[];
  for(const sc of scenes){
   if(sc!=='scan97')await p.selectOption('#scene',sc);
   await p.waitForFunction(k=>d?.name===k&&ans?.mode==='relay'&&$('wait').hidden,sc);
   if(sc==='scan97'||sc==='scan24'){
     await p.waitForFunction(()=>opt.step===ans.ends.length);
     await shot(sc);
     const a=await p.evaluate(()=>[ans.seed,ans.ids.length,ans.ends.length]);
     if(sc==='scan97')assert.equal(a[0],20308);
     assert(a[2]>1);
     await p.click('#prevBeat');
     await p.click('#toFront');
     assert.equal(await p.evaluate(()=>ans.sel[focusField.id]===opt.step),true);
     await p.click('#toSeed');
     if(await p.locator('#probeLinks option').count()>1){
       await p.selectOption('#probeLinks','0');
       assert.equal(await p.evaluate(()=>probeEdge),0)
     }
     await p.click('#nextBeat');
     await p.click('#cams button:nth-child(2)');
     assert.deepEqual(await p.evaluate(()=>[ans.seed,ans.ids.length,opt.step]),a);
     await p.click('#compare');
     await p.waitForFunction(()=>$('compareGrid').children.length===8);
     await p.check('#compareDiff');
     await p.click('#compareViews button:first-child');
     await shot(sc+'-compare');
     await p.locator('#compareGrid button').filter({hasText:'条件突触'}).click();
     assert.equal(await p.evaluate(()=>ans.mode),'relay');
     await shot(sc+'-relay');
     await p.evaluate(()=>select('focus',1,false));
     await shot(sc+'-focus');
     await p.evaluate(()=>select('rbf',1,false));
     await shot(sc+'-rbf');
     await p.evaluate(()=>select('relay',1,false));
   }
   const out=await p.evaluate(async batch=>{
     await ensureRelay(d);
     // Out-of-range and interleaved calls must not share membrane charge.
     d.rbf.clock=d.relay.clock=0xffffffff-1;
     function digest(ids){let h=2166136261;for(const q of ids)h=Math.imul(h^q,16777619)>>>0;return h}
     const differs=(a,b)=>a.length!==b.length||a.some((item,i)=>item!==b[i]);
     let eventFailures=0,relayFailures=0,focusFailures=0,stage2=0,enabled=0,maxErr=0,hits=0,samples=0;
     const drift={},issues=[];
     for(const z of batch){
       const s=z.seed,vi=d.views.findIndex(v=>+v.id===z.src);
       if(vi<0||d['pick'+vi][z.y*d.views[vi].w+z.x]!==s)issues.push('pick '+s);
       if(s<0)continue;
       hits++;
       const ans=d.query(s,'rbf');
       const relay=d.query(s,'relay');
       const focus=d.query(s,'focus');
       stage2+=+(relay.via==='relay');enabled+=+(focus.via==='focus');
       if(focus.reads!==z.reads3||differs(focus.ids,z.seq3)||differs(focus.ends,z.ends3)||z.enabled!==(focus.via==='focus')){
         issues.push(['focus',s,focus.reads,z.reads3]);focusFailures++
       }
       if(relay.reads!==z.reads2||differs(relay.ids,z.seq2)||differs(relay.ends,z.ends2)||relay.lookups!==z.lookups||z.second!==(relay.via==='relay')){
         issues.push(['relay',s,relay.reads,z.reads2,relay.lookups,z.lookups]);relayFailures++
       }
       if(ans.reads!==z.reads||differs(ans.ids,z.seq)||differs(ans.ends,z.ends))eventFailures++;
       const field=sourceRBF(d,s);
       for(const [u,dir,value] of z.samples){maxErr=Math.max(maxErr,Math.abs(angularRBF(field.w,u,dir)-value),Math.abs(focusProjection(field.w,u,...dir)-value));samples++}
       for(const [key,[hash,n,waves,reads]] of Object.entries(z.ref)){
         const a=({rbf:ans,focus,relay})[key]||d.query(s,key);
         const mismatch=(a.ids.length!==n||digest(a.ids.slice().sort())!==hash||(key==='relay'&&(a.ends.length!==waves||a.reads!==reads)));
         if(mismatch){
           (drift[key]??=[]).push([s,n,a.ids.length,waves,a.ends.length,reads,a.reads]);
         }
       }
     }
     return {scene:d.name,picks:batch.length,hits,samples,maxErr,eventFailures,relayFailures,focusFailures,stage2,enabled,drift,issues}
   },ref[sc]);
   console.log(JSON.stringify(out));checks.push(out);
   if(bench){
    const cases=ref[sc].filter(z=>z.seed>=0).map(({seed,src,x,y,idx,click,direction,size})=>({seed,src,x,y,idx,click,direction,size}));
    const times=await p.evaluate(batch=>{
     const methods=['rbf','focus','relay','pulse','near_pulse','shOnly','neural','remote'];
     const values=[],repeat=5;
     for(let i=0;i<batch.length;i++){
       const info=batch[i];
       for(let k=0;k<methods.length;k++){
         const method=methods[(k+i)%methods.length];
         let a,checksum=0;
         const t=performance.now();
         for(let j=0;j<repeat;j++){a=d.query(info.seed,method);checksum+=a.ids.length}
         const ms=(performance.now()-t)/repeat;
         if(checksum!==repeat*a.ids.length)throw Error('nondeterministic click');
         values.push({scene:d.name,...info,method,n:a.ids.length,ms:ms.toFixed(4)})
       }
     }
     return values
    },cases);
    timing.push(...times)
   }
  }
  for(const o of checks){
   assert.equal(o.eventFailures,0);assert.equal(o.relayFailures,0);assert.equal(o.focusFailures,0);assert(o.maxErr<1e-10);assert.deepEqual(o.issues,[]);assert.deepEqual(o.drift,{})
  }
  assert.deepEqual(errors,[]);
  if(bench){
    fs.mkdirSync(bench,{recursive:true});
    const write=(name,rows)=>fs.writeFileSync(path.join(bench,name),[Object.keys(rows[0]),...rows.map(r=>Object.values(r))].map(r=>r.join(',')).join('\n')+'\n');
    write('browser_clicks.csv',timing);
    const stats=[];
    for(const sc of ['all','A','A_center',...scenes]){
      for(const method of new Set(timing.map(z=>z.method))){
        const times=timing.filter(z=>z.method===method&&(sc==='all'||sc===z.scene||(sc==='A'&&z.direction==='A')||(sc==='A_center'&&z.direction==='A'&&z.size!=='dtu'&&z.click===0))).map(z=>+z.ms).sort((a,b)=>a-b);
        const quantile=q=>{const p=q*(times.length-1),i=Math.floor(p);return (times[i]+(p-i)*(times[i+1]-times[i]||0)).toFixed(4)};
        const row={scene:sc,method,count:times.length,median_ms:quantile(.5),p95_ms:quantile(.95),mean_ms:(times.reduce((x,y)=>x+y,0)/times.length).toFixed(4)};
        if(sc==='all')console.log(JSON.stringify(row));stats.push(row)
      }
    }
    write('browser_summary.csv',stats);
    fs.writeFileSync(path.join(bench,'browser_check.json'),JSON.stringify({browser:await b.version(),headless:true,gpu:false,screen:[1536,950],measurement:'Warm in-page performance.now(), 5 consecutive query() calls per valid seed and method divided by 5. Method order rotated. Excludes loading, picking, projection and rendering.',checks,errors},null,2)+'\n')
  }
  console.log(JSON.stringify({scenes:checks.length,picks:checks.reduce((a,z)=>a+z.picks,0),hits:checks.reduce((a,z)=>a+z.hits,0),enabled:checks.reduce((a,z)=>a+z.enabled,0),stage2:checks.reduce((a,z)=>a+z.stage2,0),samples:checks.reduce((a,z)=>a+z.samples,0),maxErr:Math.max(...checks.map(z=>z.maxErr)),errors}))
 } catch(e){await shot('error');throw e}
 finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
