// Public UI smoke/regression. Localhost only. Verify exported gaussian_id order and text predictions.
// V=11 node code/qa12_browser.cjs web | native | export | race ; default revision 12.
'use strict';
const fs=require('node:fs'),os=require('node:os'),path=require('node:path'),crypto=require('node:crypto');
const {chromium}=require('playwright');
const A=require('node:assert/strict'),env=process.env,rev=Number(env.V||12),job=process.argv[2]||'web';
A([11,12,13].includes(rev));A(['web','native','export','race','smoke','frames'].includes(job));
const base=path.resolve(__dirname,'..'),r=path.join(base,'../gsn-v'+rev),m=base+'/metrics',prefix=rev===11?'qa12_baseline':'qa12';
const staging=env.S||'/dev/shm/gsn12/qa12',shots=base+'/checks/qa12',url='http://127.0.0.1:'+Number(env.PORT||(rev===11?8792:8793))+'/';
const scenes=(env.SCENES||'scan97,scan24,horse,garden,truck,bonsai,room,lounge').split(','),teachers=['sam1','sam2','dinov3','radio'];
const cases=JSON.parse(fs.readFileSync(r+'/ray/examples6.json'));
const expected=JSON.parse(fs.readFileSync(m+'/'+prefix+'_targets.json'));
const events=rev>=12?JSON.parse(fs.readFileSync(m+'/qa12_events_targets.json')):{};
const tags=rev===11?['U0release','W11release']:[env.NATIVE||'U12',env.WEB||'W12'];
const expectedFor=(sc,t,id,native=false)=>expected.find(e=>e.scene===sc&&e.teacher===t&&Number(e.idx)===id&&e.tag===tags[native?0:1]);
const sha=b=>crypto.createHash('sha256').update(b).digest('hex');
const log=m+'/'+prefix+'_'+job+(env.SCENES?'_partial':'')+'.json';
const records=[],frames=[],roundtrips=[],errors=[],actions=[],tests={rev,job,tags,errors,records,frames,roundtrips,actions,started:new Date().toISOString()};
const store=()=>{fs.writeFileSync(log+'.part',JSON.stringify(tests,null,1));fs.renameSync(log+'.part',log)};
(async()=>{
 fs.mkdirSync(staging,{recursive:true});fs.mkdirSync(shots,{recursive:true});
 const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--disable-gpu','--no-first-run']});
 tests.chrome=browser.version();
 const p=await browser.newPage({viewport:{width:1280,height:800},acceptDownloads:true});
 p.setDefaultTimeout(55000);
 p.on('pageerror',e=>{errors.push(e.message);console.error('error',e.stack)});
 p.on('request',r=>{if(!['GET','HEAD'].includes(r.method())||r.url().includes('/labels/'))errors.push([r.method(),r.url()])});
 p.on('response',r=>{if(r.status()>=400&&!r.url().endsWith('favicon.ico'))errors.push([r.url(),r.status()])});
 async function wait(want=false,s=undefined,t=undefined){
  await p.waitForFunction(([want,s,t])=>{
    const $=id=>document.getElementById(id),kind=$('state')?.dataset.kind;
    if(kind==='error')return true;
    return kind==='ready'&&!$('teacher').disabled&&!$('example').disabled&&!$('snapshot').disabled&&!document.querySelector('main')?.inert&&
      (!s||$('scene').value===s)&&(!t||$('teacher').value===t)&&
      (!want||!$('save').disabled&&(/预测|未确定|不可用/.test($('className').textContent)))
  },[want,s,t]);
  if(await p.getAttribute('#state','data-kind')==='error')throw Error(await p.innerText('#state'))
 }
 const switchTo=(id,t)=>p.evaluate(([id,t])=>{
    const el=document.getElementById(id);if(el.disabled)throw Error(id+' disabled');
    el.value=String(t);if(el.value!==String(t))throw Error(id+' has no value '+t);
    el.dispatchEvent(new Event('change'));
 },[id,t]);
 const mark=id=>p.evaluate(id=>performance.getEntriesByName(id).length,id);
 const click=id=>p.evaluate(id=>{const b=document.getElementById(id);if(b.disabled)throw Error('disabled '+id);b.click()},id);
 async function full(n){
    await p.waitForFunction(n=>performance.getEntriesByName('gsn-full').length>n,n,{timeout:15000});
    await p.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(()=>resolve()))));
 }
 async function download(id,fn){
   // Use a physical click and pace repeated downloads to stay under Chromium's per-origin limit.
   await p.waitForTimeout(145);
   const [d]=await Promise.all([p.waitForEvent('download',{timeout:14000}),p.click('#'+id)]);
   try{return await fn(d)}finally{await d.delete()}
 }
 async function verifyIDs(row){
  await download('save',async d=>{
   const b=fs.readFileSync(await d.path()),offset=b.indexOf('end_header\n')+11;
   A(offset>10);
   const head=b.subarray(0,offset).toString('utf8');
   A(head.includes('property uint gaussian_id'));
   const n=Number(head.match(/element vertex (\d+)/)[1]);A.equal(n,row.count);
   const sem=head.includes('property uchar semantic_class'),size=sem?23:19;
   A.equal(sem,!!row.category);A.equal(b.length,offset+n*size);
   const a=Buffer.alloc(4*n);
   for(let j=0;j<n;j++){
    const pos=offset+size*j;
    if(sem)A.equal(b[pos+19],row.top[0].key);
    for(let k=0;k<3;k++)A(Number.isFinite(b.readFloatLE(pos+4*k)));
    a.writeUInt32LE(b.readUInt32LE(pos+15),4*j);
   }
   A.equal(a.readUInt32LE(0),row.seed);row.ids=sha(a)
  });
 }
 async function collect(sc,t,idx,{native=false,kind='web',check=true}={}){
   await wait(true,sc,t);
   const value=await p.evaluate(()=>{
    const $=id=>document.getElementById(id),f=id=>$(id).textContent;
    const keys=Object.keys(localStorage).filter(k=>k.startsWith('gsn.')&&k.endsWith('.total'));
    const kk=keys.sort((a,b)=>Number(localStorage.getItem(b))-Number(localStorage.getItem(a)))[0];
    const ix=Number(localStorage.getItem(kk))||0;
    const hist=JSON.parse(localStorage.getItem(kk?.slice(0,-5)+((ix-1)%100))||'null');
    const meta=BOOT.packs[$('scene').value+'-'+$('teacher').value];
    const predicted=f('className'),ok=predicted.includes('预测');
    const syn=BOOT.packs[$('scene').value+'-'+$('teacher').value+'-syn'];
    return {scene:$('scene').value,teacher:$('teacher').value,name:f('modelName'),screen:!$('semBox').hidden,recordNo:ix,mode:hist?.gate,
      cloudKind:hist?.cloudKind,seed:Number(f('seed').match(/种子\s+(\d+)/)?.[1]),count:Number(f('count').replaceAll(',','')),angle:!$('shell').hidden,
      recorded:ok?hist?.count:null,steps:hist?.steps,trace:f('trace'),sh:f('shInfo'),position:f('seed'),rate:f('rate'),category:ok?hist?.category:null,
      predicted,top:ok?hist?.cosine:null,support:ok?hist?.observed:0,
      logKey:kk,synapse:ok?hist?.synapseSha:null,expectedSyn:syn?.sha,events:ok?hist?.events:null,
      labels:ok?[hist?.sourceFeature?.length,hist?.feature?.length]:null,
      vector:ok&&syn?[...hist.sourceFeature,...hist.feature]:null,
      bound:ok&&hist?.scene===$('scene').value&&hist?.teacher===$('teacher').value&&hist?.headSha===meta.mlpSha&&hist?.plySha===meta.plySha&&
        hist?.sourceFeatureSha===meta.featureSha&&hist?.vocabulary===BOOT.latent.vocabulary.sha,
      ms:ok?hist?.instanceMs:parseFloat(f('ms').replace('<','')),pulse:ok?hist?.propagateMs:parseFloat(f('pulseMs').replace('<','')),
      sem:ok?hist?.semanticMs:null,head:meta.mlpSha,ply:meta.plySha,feature:meta.featureSha,actualSeed:ok?hist?.seed:null,
      width:document.documentElement.scrollWidth-innerWidth}
   });
   const row={idx,kind,...value};
   A.equal(row.scene,sc);A.equal(row.teacher,t);A.equal(row.name,sc+'/'+t+'.ply');A(row.screen&&row.angle);
   A(row.count>0&&row.ms>=0&&row.pulse>=0&&row.width<2);A(!row.predicted.includes('不可用'));
   if(row.category){
    A.deepEqual(row.labels,[32,1536]);A.equal(row.count,row.recorded);
    A(row.bound);A(row.sem>=0);A.equal(row.seed,row.actualSeed);
    if(native)A.equal(row.cloudKind,'native');
    if(rev>=12){
      A.equal(row.mode,'self12');A.equal(row.logKey,'gsn.3d.clicks.12.total');
      A.equal(row.synapse,row.expectedSyn);A.equal(row.synapse.length,64);
      const e=row.events;
      A.equal(1+e.same+e.cross,row.count);
      A.equal(e.same+e.cross+e.stop+e.wait,e.touched);A(e.events>=e.touched);
      if(idx!=='free'){
        const ref=events[[tags[native?0:1],sc,t,idx].join('/')];A(ref);
        for(const [k,v]of Object.entries(ref)){
          if(k==='decay')A(Math.abs(v-e[k])<1e-6);
          else A.equal(e[k],v,'Mismatch in '+k+' '+[sc,t,idx].join('/'));
        }
      }
    }
   }
   if(check)await verifyIDs(row);
   if(idx==='free'){
    A(row.position.startsWith('三维'));
   }else{
    const q=expectedFor(sc,t,idx,native);A(q);
    A.equal(row.seed,q.picked);A.equal(row.count,q.n);A.equal(row.support,q.seen);
    if(check)A.equal(row.ids,q.sha);
    A.equal(row.ply,q.ply);A.equal(row.feature,q.features);A.equal(row.head,q.head);
    if(q.seen){
      A.equal(row.steps,q.layers-1);A.equal(row.top[0].key,q.pred);
      if(rev>=12){
         const ref=Buffer.from(q.vector,'base64');
         A.equal(row.vector.length,1568);A.equal(ref.length,1568*4);
         const errors=row.vector.map((v,i)=>Math.abs(v-ref.readFloatLE(4*i)));
         row.maxPooledError=Math.max(...errors.slice(0,32));row.maxSemanticError=Math.max(...errors.slice(32));
         A(row.maxPooledError<2e-6&&row.maxSemanticError<2e-6,JSON.stringify([row.maxPooledError,row.maxSemanticError]));
      }
      A.equal(row.top.map(k=>k.key).join('|'),q.top5);
      const scores=q.top5scores.split('|').map(Number);
      row.maxError=Math.max(...row.top.map(({cos},i)=>Math.abs(cos-scores[i])));A(row.maxError<2e-6,row.maxError.toString());
    }else A.equal(row.category,null)
   }
   delete row.vector;records.push(row);return row
 }
 async function compareFrame(s,t){
    const snap=await p.evaluate(async()=>{
      const canvas=document.getElementById('cloud'),w=canvas.width,h=canvas.height;
      const temp=document.createElement('canvas');temp.width=w;temp.height=h;
      const ctx=temp.getContext('2d');ctx.drawImage(canvas,0,0);
      const rgba=ctx.getImageData(0,0,w,h).data;
      const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',rgba)),n=>n.toString(16).padStart(2,'0')).join('');
      return {w,h,hash,view:document.getElementById('view').value,src:temp.toDataURL('image/png').split(',')[1]}
    });
    const bytes=Buffer.from(snap.src,'base64');delete snap.src;
    const name=staging+'/frame'+rev+'-'+s+'-'+t+'.png';fs.writeFileSync(name,bytes);
    frames.push({s,t,...snap})
 }
 async function free(sc,t){
    const q=cases[sc][0];
    if(Number(await p.inputValue('#view'))!==q.src){await switchTo('view',q.src);await wait();await p.waitForTimeout(200)}
    if(rev>=12)await p.waitForFunction(()=>document.getElementById('cloud').dataset.render==='full');
    await compareFrame(sc,t);
    const b=await p.locator('#cloud').boundingBox(),[w,h]=await p.evaluate(()=>['width','height'].map(k=>document.getElementById('photo')[k]));
    const scale=Math.min(b.width/w,b.height/h);
    const x=b.x+b.width/2+(q.x+.5-w/2)*scale,y=b.y+b.height/2+(q.y+.5-h/2)*scale;
    const blocked=await p.evaluate(([x,y])=>document.elementFromPoint(x,y)?.id!=='cloud',[x,y]);
    const px=blocked?b.x+b.width/2:x,py=blocked?b.y+b.height/2:y;
    await p.mouse.click(px,py);
    const pick=await collect(sc,t,'free');
    Object.assign(pick,{x:px,y:py,blocked});console.log(sc,t,'free',pick.seed,pick.count,pick.predicted);
    if(rev>=12&&sc==='scan97')await p.screenshot({path:shots+'/scan97-'+t+'.jpg',quality:92});
 }
 async function evidence(sc,t,q,row){
   // Take both live browser canvases after the actual picked IDs have been downloaded and checked.
   await p.waitForFunction(()=>document.getElementById('photo-load').hidden&&document.getElementById('cloud').dataset.render==='full');
   const pair=await p.evaluate(async q=>{
     await new Promise(k=>requestAnimationFrame(()=>requestAnimationFrame(k)));
     const $=id=>document.getElementById(id);
     if(Number($('view').value)!==q.src||!$('overlay').checked||!$('position').innerText.includes('('+q.x+', '+q.y+')'))
       throw Error('Reference camera or marker mismatch '+$('position').innerText);
     const panel=document.createElement('canvas'),w=286,h=206;panel.width=w*2+2;panel.height=h;
     const ctx=panel.getContext('2d',{alpha:false});ctx.fillStyle='#0c252e';ctx.fillRect(0,0,panel.width,panel.height);
     ctx.imageSmoothingQuality='high';
     for(const [j,k]of ['photo','cloud'].entries()){
       const a=$(k),r=Math.min(w/a.width,h/a.height),x=(w-r*a.width)/2+j*(w+2),y=(h-r*a.height)/2;
       ctx.drawImage(a,x,y,r*a.width,r*a.height)
     }
     return panel.toDataURL('image/png').split(',')[1]
   },q);
   const b=Buffer.from(pair,'base64'),file='pair12-'+sc+'-'+t+'-'+q.idx+'.png';
   fs.writeFileSync(path.join(staging,file),b);row.canvases={file,hash:sha(b),x:q.x,y:q.y,camera:q.src};
 }
 async function crossview(sc,t,idx,row){
   const v=await p.evaluate(()=>[...document.getElementById('view').options].find(el=>!el.selected)?.value);
   if(v===undefined)return;
   await switchTo('view',v);await wait(true,sc,t);
   if(rev>=12)await p.waitForFunction(()=>document.getElementById('cloud').dataset.render==='full');
   await p.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(()=>resolve()))));
   const check={seed:row.seed,count:row.count,category:row.category,top:row.top};await verifyIDs(check);
   A.equal(check.ids,row.ids);A.equal((await p.innerText('#seed')),row.position);
   actions.push({type:'crossview',sc,t,idx,v,ids:check.ids})
 }
 async function web(){
   await p.goto(url);await wait(false,'scan97','sam2');
   for(const s of scenes){
     let before=0;
     if(await p.inputValue('#scene')!==s){
      before=await mark('gsn-full');await switchTo('scene',s);await wait(false,s)
     }
     const current=await p.inputValue('#teacher');
     for(const t of [current,...teachers.filter(x=>x!==current)]){
      if(t!==current){
        await click('allCloud');before=await mark('gsn-full');await switchTo('teacher',t);await wait(false,s,t)
      }
      await full(before);
      await free(s,t);
      if(job==='frames'){store();continue}
      let last;
      for(const q of cases[s]){
         await switchTo('example',q.idx);last=await collect(s,t,q.idx);
         if(rev>=12)await evidence(s,t,q,last)
      }
      await crossview(s,t,last.idx,last);
      store()
     }
   }
   if(job==='frames'){
     const old=JSON.parse(fs.readFileSync(base+'/../gsn-v12/metrics/qa12_web.json'));
     A.equal(frames.length,32);
     for(const a of frames){
       const match=old.frames.find(b=>a.s===b.s&&a.t===b.t); A.equal(a.hash,match.hash)
     }
     for(const a of records){
       const match=old.records.find(b=>a.scene===b.scene&&a.teacher===b.teacher&&b.idx==='free');
       A.equal(a.seed,match.seed);
       if(env.PRE==='1')A.equal(a.ids,match.ids)
     }
     return
   }
   A.equal(records.length,4*scenes.reduce((sum,s)=>sum+cases[s].length+1,0));
   A.equal(frames.length,4*scenes.length)
 }
 async function native(){
    await p.goto(url);await wait();
    for(const sc of scenes)for(const t of teachers){
      const name=sc+'/'+t+'.ply',file=path.join(r,'ply',name);
      const fullFile=fs.existsSync(file)?file:path.join(base,'../gsn-v11/ply',name);
      const begin=Date.now(),before=await mark('gsn-full');
      await p.setInputFiles('#localFile',fullFile);await wait(false,sc,t);await full(before);
      A((await p.innerText('#finger')).includes('已匹配'));
      const ready=Date.now()-begin;
      const prompts=rev===11?[cases[sc][0]]:cases[sc];
      for(const [i,q] of prompts.entries()){
        await switchTo('example',q.idx);
        const row=await collect(sc,t,q.idx,{native:true,kind:'native'});
        if(!i)row.ready=ready;
      }
      console.log(sc,t,'native',ready,prompts.length,'prompts');store()
    }
    A.equal(records.length,4*scenes.reduce((n,sc)=>n+(rev===11?1:cases[sc].length),0))
 }
 async function exportModels(){
    await p.goto(url+'?teacher=sam1');await wait(false,'scan97','sam1');
    const features=new Set(),geometry=new Set();
    for(const t of teachers){
     if(t!=='sam1'){await click('allCloud');await switchTo('teacher',t);await wait(false,'scan97',t)}
     await download('exportModel',async d=>{
       const name=d.suggestedFilename(),file=await d.path();A.equal(name,'scan97-'+t+'-web.ply');
       const b=fs.readFileSync(file),offset=b.indexOf('end_header\n')+11,header=b.subarray(0,offset).toString();
       A(header.includes('semantic_31')&&header.includes('f_rest_44')&&header.includes('element gsn_readout 264836'));
       const meta=await p.evaluate(t=>BOOT.packs['scan97-'+t],t);
       const n=Number(header.match(/element vertex (\d+)/)[1]);A.equal(b.length,offset+4*93*n+264836);
       A.equal(sha(b.subarray(-264836)),meta.mlpSha);A.equal(sha(b),meta.webSha);
       const hf=crypto.createHash('sha256'),hg=crypto.createHash('sha256');
       for(let i=offset;i<b.length-264836;i+=4*93){
         hf.update(b.subarray(i+4*61,i+4*93));hg.update(b.subarray(i,i+4*61));
         const norm=Math.hypot(...[57,58,59,60].map(j=>b.readFloatLE(i+j*4)));A(Math.abs(norm-1)<1e-5)
       }
       const f=hf.digest('hex'),g=hg.digest('hex');
       features.add(f);geometry.add(g);
       const local=path.join(path.dirname(file),name);fs.copyFileSync(file,local);
       try{
        const before=await mark('gsn-full');
        await p.setInputFiles('#localFile',local);await wait(false,'scan97',t);await full(before);
        A((await p.innerText('#finger')).includes('已匹配'));await switchTo('example',0);
        const row=await collect('scan97',t,0,{kind:'roundtrip'});
        roundtrips.push({name,n,bytes:b.length,sha:meta.webSha,features:f,geometry:g,head:meta.mlpSha,ids:row.ids});
        console.log(t,'reimport',row.count,row.predicted);store()
       }finally{fs.unlinkSync(local)}
     })
    }
    A.equal(features.size,4);A.equal(geometry.size,4)
 }
 async function race(){
    await p.goto(url);await wait(false,'scan97','sam2');
    await switchTo('example',0);await collect('scan97','sam2',0);
    for(const t of ['dinov3','radio','sam1']){
     await switchTo('teacher',t);const row=await collect('scan97',t,0,{kind:'retained'});
     console.log('retained',t,row.seed,row.predicted)
    }
    if(rev>=12)await download('exportFeature',async d=>{
      const data=JSON.parse(fs.readFileSync(await d.path()));
      A.equal(data.length,records.length);
      for(const [i,u]of data.entries()){
        A.equal(u.sourceFeature.length,32);A.equal(u.feature.length,1536);
        A.equal(u.synapseSha,records[i].synapse);A.deepEqual(u.events,records[i].events);
        A.equal(u.category,records[i].category);A.equal(u.teacher,records[i].teacher);
        A.equal(u.plySha,records[i].ply);A.equal(u.count,records[i].count);
      }
      actions.push({type:'feature_log',checked:data.length});
    });
    await click('allCloud');
    await p.evaluate(()=>{
      const e=document.getElementById('teacher');
      for(const t of ['radio','sam1','sam2','dinov3']){
        if(e.disabled)break;e.value=t;e.dispatchEvent(new Event('change'))
      }
    });
    await wait(false,'scan97');const t=await p.inputValue('#teacher');
    await switchTo('example',0);await collect('scan97',t,0,{kind:'rapid'});actions.push({type:'rapid',t});
    await click('allCloud');
    await p.evaluate(()=>{
      const e=document.getElementById('scene');
      for(const sc of ['garden','truck','room','scan97']){
        if(e.disabled)break;e.value=sc;e.dispatchEvent(new Event('change'))
      }
    });
    await wait();const sc=await p.inputValue('#scene');
    await switchTo('example',0);await collect(sc,t,0,{kind:'rapid_scene'});actions.push({type:'rapid_scene',sc,t});
    const read=await p.innerText('#count');
    await p.evaluate(()=>{const e=document.getElementById('wave');e.value='0';e.dispatchEvent(new Event('input'))});
    A.equal(await p.innerText('#count'),'1');await click('last');A.equal(await p.innerText('#count'),read);
    await click('isolate');await p.selectOption('#degree','1');await click('shRender');await click('shRender');await click('allCloud');
    await p.setViewportSize({width:390,height:844});await p.waitForTimeout(550);
    A((await p.evaluate(()=>document.documentElement.scrollWidth-innerWidth))<=1);
    if(rev>=12)await p.screenshot({path:shots+'/mobile.jpg',fullPage:true,quality:90});
    actions.push({type:'mobile',sc,t})
 }
 try{
    if(job==='web'||job==='frames')await web();
    if(job==='native')await native();
    if(job==='export')await exportModels();
    if(job==='race')await race();
    if(job==='smoke'){await p.goto(url);await wait(false,'scan97','sam2');await free('scan97','sam2');await switchTo('example',0);await collect('scan97','sam2',0)}
    A.deepEqual(errors,[]);tests.finished=new Date().toISOString();tests.pass=true;store();
    console.log('PASS',job,records.length,'verified IDs',records.filter(r=>r.ids).length)
 }catch(e){
    errors.push(e.message);
    try{console.log('state',await p.evaluate(()=>['state','finger','seed','className','count','modelName'].map(k=>document.getElementById(k)?.textContent)))}catch{}
    store();throw e
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
