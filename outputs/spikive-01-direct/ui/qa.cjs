'use strict';
const _spRoot = process.env.SPIKIVE_ROOT || require('node:path').resolve(__dirname,'../../..');
const _spData = process.env.SPIKIVE_DATA || _spRoot + '/data';
const A=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
const {chromium}=require('playwright');
const pins=require('../../gsn-v35/studio/proof/pins/w14-original8.json').samples;
const extras=[
 {scene:'d_Truck',view:19,x:354,y:156,index:1},
 {scene:'d_Horse',view:26,x:256,y:114,index:0},
].map(v=>{const gold=require('../../spikive-v30/predictions/'+v.scene+'.json').methods.W14.results[v.index];return {...v,seed:gold.seed,n:gold.selected,hash:gold.sha,url:'http://127.0.0.1/?scene='+v.scene+'&teacher=sam2&decoder=w14&view='+v.view+'&x='+v.x+'&y='+v.y}});
const base='http://127.0.0.1:'+(process.env.TEST_PORT||18702)+'/';
const target=process.argv[2]||'base';
A.ok(['base','smoke','mix','jointmix','missing','all28','joint','matrix','rapid','audit','cache','ply','rename','stale','support'].includes(target),'Unknown browser QA target');
const out=path.join(__dirname,process.env.DIR||'preview');
const tmp=(_spData+'/spikive-01-direct/work/ui');process.chdir(tmp);const work=path.join(tmp,'work');fs.mkdirSync(work,{recursive:true});process.env.TMPDIR=work;fs.mkdirSync(tmp,{recursive:true});fs.mkdirSync(out,{recursive:true});
const sha=b=>crypto.createHash('sha256').update(Buffer.from(b.buffer,b.byteOffset,b.byteLength)).digest('hex');
async function download(p,selector){
 const [download]=await Promise.all([p.waitForEvent('download'),p.click(selector)]);
 const data=fs.readFileSync(await download.path());await download.delete();return data
}
const record=async p=>JSON.parse(await download(p,'#record28'));
const ready=p=>p.waitForFunction(()=>document.getElementById('cloud').dataset.render==='full'&&!document.getElementById('view').disabled);
const frames=p=>p.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve))));
const status=p=>p.evaluate(()=>Object.fromEntries('state count className trace seed points28 end28 length28 budgetTime18 warm28 semMs issue28'.split(' ').map(k=>[k,document.getElementById(k)?.textContent])));
async function done(p,n){
 await p.waitForFunction(n=>{
  const $=id=>document.getElementById(id);
  const answered=!$('name18').checked||$('className').textContent.startsWith('预测')||$('className').textContent==='类别未确定';
  return answered&&!$('record28').disabled&&$('state').dataset.kind==='ready'&&(!n||$('rows29').childElementCount===n)
 },n);
 await p.evaluate(()=>document.getElementById('last').click());await frames(p)
}
async function check(p,key='v0.0',teacher='sam2'){
 const pane=await p.evaluate(()=>{const $=id=>document.getElementById(id);return{seen:document.body.innerText,scene:$('scene').value,key:$('decoder28').value,keys:[...$('decoder28').options].map(q=>q.value),teacher:$('teacher').value,disabled:$('decoder28').disabled,stages:[...$('scene').options].map(q=>q.value)}});
 A.doesNotMatch(pane.seen,/\b(?:W14|V0\.1-M|V(?:2\d|3\d)\w*)\b/i);
 A.deepEqual(await p.locator('#decoder28 option').evaluateAll(opts=>opts.map(o=>o.text.split(' ')[0])),['V0.0','V0.1','V0.0-WB','V0.1M']);
 A.deepEqual(pane.keys,['v0.0','v0.1','v0.0-wb','v0.1-m']);A.equal(pane.key,key);A.equal(pane.teacher,teacher);
 if(new URL(p.url()).searchParams.has('decoder'))A.equal(new URL(p.url()).searchParams.get('decoder'),key);
 A.equal(pane.stages.filter(x=>x!=='local').length,28);
 return pane
}
async function spot(p,d,go,pin,key='v0.0',jump=true,comments=true){
 if(jump)await go(new URL(pin.url).search.replace('decoder=w14','decoder='+(key==='v0.0'?'w14':key)));
 await done(p,1);await check(p,key);const st=await status(p);
 const r=await record(p),digest=sha(Uint32Array.from(r.result.ids));
 A.equal(r.scene,pin.scene);A.equal(r.teacher,'sam2');A.equal(r.decoder,key);A.equal(r.mode,key==='v0.1-m'?'V0.1M':key.toUpperCase());
 A.equal(r.result.synapse.direct01,key==='v0.1-m');A.equal(r.weightsSha.length,64);
 if(key==='v0.1-m'){A.equal(r.result.synapse.total_out,12);A.equal(r.result.events.terminal||0,0);A.doesNotMatch(st.trace,/只收|undefined|NaN/);A.equal(r.result.waves[1]-1,r.result.events.first);A.match(st.trace,/首拍 .*局部同拍 .*跨拍 .*未放电/);if(!r.result.events.first)A.equal(r.result.waves[1],1)}
 A.equal(r.result.sha,digest);A.equal(r.prompts[0].id,pin.seed);
 if(key==='v0.0'){A.equal(digest,pin.hash);A.equal(r.result.ids.length,pin.n);if(pin.status)A.equal(st.className,pin.status.className)}
 if(comments){const ply=await download(p,'#save'),offset=ply.indexOf('end_header\n')+11;
 A.ok(offset>10);const prefix=ply.subarray(0,offset).toString();const stride=prefix.includes('property uchar semantic_class')?23:19;
 A.ok(prefix.includes('comment weights_sha256 '+r.weightsSha));A.ok(prefix.includes('comment '+r.mode+' '+r.teacher));
 const bytes=Uint32Array.from(r.result.ids);A.equal(ply.length-offset,bytes.length*stride);A.equal(sha(Uint32Array.from(bytes,(_,i)=>ply.readUInt32LE(offset+i*stride+15))),digest)}
 const item={scene:r.scene,key,weights:r.weightsSha,feature:r.featureSha,geometry:r.geometrySha,n:r.result.ids.length,seed:r.prompts[0].id,sha:digest,url:p.url(),state:st,graph:r.result.graphSha};d.tests.push(item);console.log('OK',r.scene,key,item.seed,item.n,st.className);return r
}
function all28(){
 const src=require('../../spikive-v30/judge/objects.json').ok;
 const manifest=fs.readFileSync(path.join(__dirname,'../../gsn-v01-direct-release/ray/boot33.js'),'utf8');
 const m=JSON.parse(manifest.slice('window.GSN29='.length,manifest.indexOf(';\n')));
 return [...pins,...Object.entries(m.catalog).map(([s,cs])=>{
   const known=extras.find(e=>e.scene===s);if(known)return known;
   const t=src[s].find(x=>cs.some(c=>c.view===x.src))||src[s][0];
   const gold=require('../../spikive-v30/predictions/'+s+'.json').methods.W14.results.find(q=>q.seed===t.seed);
   A.ok(gold,s+' has no mapped seed '+t.seed);
   return {scene:s,seed:gold.seed,n:gold.selected,hash:gold.sha,url:'http://127.0.0.1/?scene='+s+'&teacher=sam2&decoder=w14&view='+t.src+'&x='+t.x+'&y='+t.y}
 })]
}
function audit28(){
 const load=name=>fs.readFileSync(path.join(__dirname,'../../spikive-0/judge/'+name+'.csv'),'utf8').trim().split(/\r?\n/).slice(1).map(r=>r.split(',')).filter(x=>x[0]==='main');
 const rays=load('rays').filter(x=>x[3]==='1'),order=load('orders');
 const keys=[...new Set(rays.map(x=>x[1]))];A.equal(keys.length,28);
 const special=require('../../spikive-0/judge/examples.json');
 return keys.flatMap(s=>{const i=special.filter(x=>x[0]===s).map(x=>x[1]);
  return (i.length?i:[0]).map(j=>{
   const ray=rays.find(a=>a[1]===s&&Number(a[2])===j),gold=order.find(a=>a[1]===s&&Number(a[2])===j);
   const [,,, ,view,x,y,seed]=ray;A.equal(gold[3],seed);
   return {scene:s,i:j,seed:+seed,n:+gold[4],hash:gold[5],member:gold[6],url:base+'?scene='+s+'&teacher=sam2&decoder=w14&view='+view+'&x='+x+'&y='+y}
  })
 })
}
async function main(){
 const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',env:{...process.env,TMPDIR:'/proc/'+process.pid+'/cwd/work'},args:['--disable-gpu','--disable-background-networking','--no-first-run']});
 const p=await browser.newPage({viewport:target==='audit'?{width:1180,height:768}:{width:1440,height:900}});p.setDefaultTimeout(50000);
 const d={base,version:browser.version(),tests:[],retired:[],errors:[]},requests=[];
 p.on('response',r=>{if(r.status()>=400)d.errors.push(r.status()+' '+r.url())});
 p.on('pageerror',e=>{console.log('ERROR',e.stack);d.errors.push(e.message)});
 p.on('console',m=>{if(['error','warning'].includes(m.type()))console.log(m.text().slice(0,190))});
 p.context().on('request',r=>{if(!r.url().startsWith(base))return;const x=new URL(r.url()).pathname;requests.push(x);if(/^\/(api|data29|data32|address31|ray31|preview|refine29|dense32|boot29|bench29|rgb31)/.test(x))d.retired.push(x)});
 const go=async q=>{const resp=await p.goto(base+q);d.release=resp.headers()['x-gsn-release'];A.equal(d.release,'gsn-v01-direct-release');return ready(p)};
 const shot=k=>p.screenshot({path:path.join(out,k+'.jpg'),type:'jpeg',quality:88});
 try{
 if(target==='base'||target==='smoke'){
 await go('');A.equal((await check(p)).scene,'scan97');
 for(const pin of target==='base'?[...pins,...extras]:[pins[0],extras[0]]){
 await spot(p,d,go,pin);
 if(pin.scene==='scan97'||pin.scene==='d_Truck')await shot('v0.0-'+pin.scene)
 }
 }
 if(target==='mix'||target==='jointmix'){
 const key=target==='mix'?'v0.0':'v0.1-m';
 const initial=await spot(p,d,go,pins[0],key);
 await p.click('#play');await p.waitForFunction(()=>document.querySelector('#play').textContent==='暂停播放');
 await p.click('#last');await frames(p);
 await p.click('#large28');await p.waitForSelector('#orb14[open]');A.equal(await p.locator('#edgeList28>button').count(),12);
 await p.click('#edgeList28>button:nth-child(3)');await p.locator('#neuron28').press('ArrowLeft');await frames(p);await shot(key+'-SH');
 for(const kind of ['edges','kernel','rgb','dendrite']){await p.selectOption('#type14',kind);for(const deg of ['1','3']){await p.selectOption('#order14',deg);await frames(p);A.equal((await p.textContent('#terms14')).split('\n').length,Math.pow(Number(deg)+1,2));A.doesNotMatch(await p.textContent('#terms14'),/NaN|Infinity|undefined/)}}
 await p.click('#close14');
 A.equal(await p.locator('#cell28').isVisible(),true);
 await p.click('#isolate');A.equal(await p.getAttribute('#isolate','aria-pressed'),'true');await p.click('#isolate');await frames(p);
 const click=async (x,y,modifier)=>{const photo=p.locator('#photo');await photo.scrollIntoViewIfNeeded();await frames(p);
 const position=await photo.evaluate((cv,q)=>({x:q.x*cv.clientWidth/cv.width,y:q.y*cv.clientHeight/cv.height}),{x,y});
 await photo.click({position,modifiers:[modifier]})};
 await click(509,383,'Control');await done(p,2);await click(353,164,'Alt');await done(p,3);
 const three=await record(p);A.deepEqual(three.prompts.map(a=>a.label),[1,1,0]);
 for(const a of three.prompts)A.equal(three.result.ids.includes(a.id),!!a.label);
 d.tests.push({kind:'multi',key,ids:three.prompts,digest:three.result.sha});
 if(target==='jointmix'){
  for(const k of ['v0.0-wb','v0.1','v0.0','v0.1-m']){await p.selectOption('#decoder28',k);await done(p,3);await check(p,k);
   const r=await record(p);A.deepEqual(r.prompts,three.prompts);A.equal(r.decoder,k);A.equal(r.mode,k==='v0.1-m'?'V0.1M':k.toUpperCase());
   if(k===key)A.equal(r.result.sha,three.result.sha);d.tests.push({kind:'switch',key:k,ids:r.prompts,digest:r.result.sha})}
 }
 await p.click('#undo28');await done(p,2);await p.click('#undo28');await done(p,1);
 A.equal((await record(p)).result.sha,initial.result.sha);
 for(const t of ['sam1','radio','dinov3','sam2']){
  await p.selectOption('#teacher',t);await done(p,1);
  const pane=await check(p,'v0.0',t);A.equal(pane.disabled,t!=='sam2');
  const r=await record(p);A.equal(r.teacher,t);A.equal(r.decoder,'v0.0');d.tests.push({teacher:t,digest:r.result.sha,state:await status(p)});
 }
 await p.click('#clear28');A.equal(await p.isDisabled('#record28'),true);
 await p.selectOption('#scene','d_Truck');await ready(p);A.equal((await check(p)).scene,'d_Truck');
 await p.selectOption('#scene','scan97');await ready(p);A.equal((await check(p)).scene,'scan97');
 await p.setViewportSize({width:390,height:844});await frames(p);
 A.equal(await p.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth),true);
 await p.locator('#engine28').scrollIntoViewIfNeeded();await shot(key+'-mobile');
 }
 if(target==='missing'){
 await p.route('**/joint01.js*',route=>route.fulfill({contentType:'application/javascript',body:"const Joint01={'v0.1':{},'v0.1-m':{}};"}));
 for(const pin of [pins[0],extras[0]]){
  const r=await spot(p,d,go,pin);
  for(const k of ['v0.1','v0.0-wb','v0.1-m']){
   const n=requests.length;
   await p.selectOption('#decoder28',k);await p.waitForFunction(()=>document.querySelector('#state').dataset.kind==='error');
   const pane=await check(p,k);A.match(pane.seen,/当前场景权重缺失或不匹配/);
   A.ok(await p.isDisabled('#record28'));A.ok(await p.isDisabled('#save'));A.equal(await p.textContent('#count'),'—');
   A.deepEqual(requests.slice(n).filter(x=>/^\/(w14d|joint01|edges|api)\//.test(x)),[]);
   d.tests.push({kind:'blocked',scene:pin.scene,key:k,state:await status(p)});
   await p.selectOption('#decoder28','v0.0');await spot(p,d,go,pin,'v0.0',false,false);
  }
 }
 }
 if(target==='all28'){
 for(const q of all28())await spot(p,d,go,q)
 }
 if(target==='joint'||target==='matrix'||target==='rapid'||target==='audit'){
 const shots=(target==='audit'?audit28():target==='matrix'?all28():[pins.find(x=>x.scene===(process.env.BASE_PIN||'scan97')),extras[0]]).filter(x=>!process.env.ONLY||process.env.ONLY.split(',').includes(x.scene));
 const shard=(process.env.SHARD||'0/1').split('/').map(Number);const batch=shots.filter((x,i)=>i%shard[1]===shard[0]);A.ok(batch.length);
 const latest=p=>p.evaluate(()=>{const s=document.querySelector('#scene').value,key=document.querySelector('#decoder28').value;
  const graph=key==='v0.0'?(GSN29.w14[s]||BOOT.packs[s+'-sam2-syn']):Joint01[key][s];
  return {scene:s,key,sha:graph.sha,feature:graph.featureSha,geometry:graph.geometrySha,parts:graph.parts,shared:graph.shared?.parts||[]}
 });
 for(const pin of batch){
  const byKey={};
  const keys=target==='rapid'?['v0.1','v0.0','v0.1']:['v0.1-m','v0.0-wb','v0.1','v0.0'];
  for(const [i,key] of keys.entries()){
   const from=requests.length;
   if(i){
    if(target==='rapid')for(const k of ['v0.1-m','v0.1','v0.0-wb'])await p.selectOption('#decoder28',k);
    await p.selectOption('#decoder28',key)
   }
   const r=await spot(p,d,go,pin,key,!i);
   const asset=await latest(p);
   if(target==='audit'){
    const n=await p.evaluate(s=>BOOT.packs[s+'-sam2'].n,pin.scene);
    const bits=Buffer.alloc(Math.ceil(n/8));for(const j of r.result.ids)bits[j>>3]|=128>>(j&7);
    const member=sha(bits),item=d.tests.at(-1);Object.assign(item,{member,i:pin.i});
    if(key==='v0.0')A.equal(member,pin.member);
    const src=path.join(__dirname,key==='v0.1-m'?'../runtime/':'../../spikive-0/runtime/',pin.scene+'.json');
    if(fs.existsSync(src)){
     const expect=JSON.parse(fs.readFileSync(src,'utf8')).rows.find(x=>x.batch==='main'&&x.arm===(key==='v0.0-wb'?'V0.1-M':key.toUpperCase())&&x.i===pin.i);
     A.equal(expect.sha,item.sha);A.equal(expect.member,member);A.equal(expect.selected,item.n);A.equal(expect.seed,item.seed);item.confirmed=true
    }
    if(pin.scene==='d_kitchen')await shot(key+'-'+pin.scene+'-'+pin.i)
   }
   A.equal(asset.sha,r.weightsSha);
   if(key!=='v0.0')A.equal(asset.feature,r.featureSha);
   if(i){A.deepEqual(r.prompts,byKey[keys[0]].prompts);A.equal(r.geometrySha,byKey[keys[0]].geometrySha)}
   if(key!=='v0.0'&&target!=='rapid'){
    A.deepEqual(requests.slice(from).filter(x=>/^\/(edges|w14d|api)\//.test(x)||/^\/data10\/[^/]+-syn-/.test(x)),[]);
    if(!i)for(const u of asset.parts)A.ok(requests.includes('/joint01/'+u),'Missing '+u)
   }
   if(byKey[key])A.equal(byKey[key].result.sha,r.result.sha);
   if(pin.scene.startsWith('d_')){A.equal(r.result.graphSha,r.physical35.graphSha);A.equal(r.physical35.geometrySha,r.geometrySha);A.equal(r.result.featureSha,r.featureSha)}
   byKey[key]=r;
   if(target==='joint')await shot(key+'-'+pin.scene)
  }
  if(target!=='rapid'){
   const rows=Object.values(byKey);A.equal(new Set(rows.map(x=>x.weightsSha)).size,4);
   if(pin.scene.startsWith('d_'))A.equal(new Set(rows.map(x=>x.featureSha)).size,1)
  }
 }
 }
 if(target==='cache'){
  for(const pin of [pins.find(x=>x.scene==='bonsai'),extras[0]]){
   await spot(p,d,go,pin);
   await p.click('#storage12');await p.click('#local12');
   await p.waitForFunction(()=>document.querySelector('#storageNote12').textContent.includes('已缓存')||!document.querySelector('#local12').disabled);
   const message=await p.textContent('#storageNote12');A.match(message,/场景数据已缓存/);
   const report=await p.evaluate(async()=>{
    const s=document.querySelector('#scene').value;
    const paths=['v0.1','v0.0-wb','v0.1-m'].flatMap(k=>{const m=Joint01[k][s];return [...m.parts,...(m.shared?.parts||[])]});
    const required=[...new Set(paths.map(q=>new URL('joint01/'+q,location.href).href))];
    const cached=(await (await storage12()).keys()).map(r=>r.url);
    return {missing:required.filter(x=>!cached.includes(x)),required:required.length,cached:cached.length}
   });
   A.deepEqual(report.missing,[]);
   d.tests.push({kind:'preload',scene:pin.scene,message,report})
  }
 }
 if(target==='ply'){
  const pin=pins[0];
  await spot(p,d,go,pin);
  const web=await download(p,'#exportModel'),sel=await download(p,'#save');
  const expected=await p.evaluate(()=>BOOT.packs['scan97-sam2'].webSha);
  A.equal(sha(web),expected);
  await p.setInputFiles('#localFile',{name:'selection.ply',mimeType:'application/octet-stream',buffer:sel});
  await p.waitForFunction(()=>document.querySelector('#scene').value==='local'&&!document.querySelector('#view').disabled);
  await frames(p);A.equal(await p.locator('#engine28').isVisible(),false);
  const webFile=path.join(tmp,'scan97-sam2-'+process.pid+'.ply');fs.writeFileSync(webFile,web);
  try{await p.setInputFiles('#localFile',webFile);
  await p.waitForFunction(()=>document.querySelector('#scene').value==='scan97'&&!document.querySelector('#view').disabled&&!document.querySelector('#import').disabled);
  await ready(p);await check(p);A.match(await p.textContent('#finger'),/已匹配/);
  await p.selectOption('#decoder28','v0.1');await ready(p);await check(p,'v0.1');
  d.tests.push({kind:'web-ply',bytes:web.length,sha:sha(web),selection:sel.length})
  }finally{fs.unlinkSync(webFile)}
 }
 if(target==='rename'){
  // Old semantic histories store the neural link signature in synapseSha.
  // New or unsigned rows must never be relabelled on version text alone.
  const old=JSON.parse(fs.readFileSync(path.join(__dirname,'../../gsn-v0-1-release/ray/joint01.js'),'utf8').trim().split('=',2)[1].slice(0,-1));
  const seed=pins[0],hash=old['v0.1-m'][seed.scene].sha;
  const q=new URL(seed.url).search.replace('decoder=w14','decoder=v0.1-m');
  const rows=[{scene:seed.scene,teacher:'sam2',decoder:'v0.1-m',gate:'V0.1-M',instanceRelease:'V0.1-M',variant:'V0.1-M',release:'V0.1-M',synapseSha:hash,feature:Array(32).fill(1)}];
  rows.push({...rows[0],scene:'scan24'},{...rows[0],teacher:'sam1'},{...rows[0],synapseSha:null},{...rows[0],synapseSha:old['v0.1'][seed.scene].sha});
  await p.addInitScript(rows=>{localStorage.setItem('gsn.3d.clicks.v0.total',String(rows.length));rows.forEach((r,i)=>localStorage.setItem('gsn.3d.clicks.v0.'+i,JSON.stringify(r)))},rows);
  await go(q+'&synapseSha='+hash);const r=await spot(p,d,go,seed,'v0.0-wb',false);A.equal(r.weightsSha,hash);
  const exported=JSON.parse(await download(p,'#exportFeature'));A.ok(exported.length>=rows.length);
  for(const k of ['variant','gate','release','instanceRelease'])A.equal(exported[0][k],'V0.0-WB');
  A.equal(exported[0].decoder,'v0.0-wb');A.equal(exported[0].synapseSha,hash);
  for(let i=1;i<rows.length;i++)A.notEqual(exported[i].decoder,'v0.0-wb');
  A.equal(await p.evaluate(()=>JSON.parse(localStorage.getItem('gsn.3d.clicks.v0.0')).decoder),'v0.1-m');
  const before=await p.evaluate(()=>Object.fromEntries(Object.entries(Joint01).map(([k,v])=>[k,Object.fromEntries(Object.entries(v).map(([s,m])=>[s,m.sha]))])));
  for(const s of Object.keys(old['v0.1-m'])){
    A.equal(before['v0.0-wb'][s],old['v0.1-m'][s].sha);A.equal(before['v0.1'][s],old['v0.1'][s].sha);A.notEqual(before['v0.1-m'][s],old['v0.1-m'][s].sha)
  }
  await go(q);const fresh=await spot(p,d,go,seed,'v0.1-m',false);
  A.notEqual(fresh.weightsSha,r.weightsSha);A.equal(fresh.prompts[0].id,r.prompts[0].id);
  const start=requests.length;
  await p.goto(base+q+'&weightsSha='+old['v0.1-m'].scan24.sha);
  await p.waitForFunction(()=>document.querySelector('#state').dataset.kind==='error');
  A.match((await status(p)).state,/链接权重与当前场景或版本不匹配/);
  A.equal(await p.isDisabled('#record28'),true);
  A.deepEqual(requests.slice(start).filter(x=>/^\/(w14d|joint01|edges|api)\//.test(x)),[]);
  d.tests.push({kind:'rename',matched:28,controls:rows.length-1,storageUnchanged:true,wrongBindingDenied:true})
 }
 if(target==='stale'){
  const old=fs.readFileSync(path.join(__dirname,'../../gsn-v0-1-release/ray/joint01.js'),'utf8');
  await p.route('**/joint01.js*',route=>route.fulfill({contentType:'application/javascript',body:old}));
  for(const pin of [pins[0],extras[0]]){
   await spot(p,d,go,pin);const start=requests.length;
   await p.selectOption('#decoder28','v0.1-m');await p.waitForFunction(()=>document.querySelector('#state').dataset.kind==='error');
   A.match((await status(p)).state,/当前场景权重缺失或不匹配/);
   A.ok(await p.isDisabled('#record28'));A.ok(await p.isDisabled('#save'));A.equal(await p.textContent('#count'),'—');
   A.deepEqual(requests.slice(start).filter(x=>/^\/(w14d|joint01|edges|api)\//.test(x)),[]);
   d.tests.push({kind:'stale',blocked:true,scene:pin.scene})
  }
 }
 if(target==='support'){
   for(const pin of [pins[0],extras[0],...audit28().filter(x=>x.scene==='d_kitchen')]){
    const r=await spot(p,d,go,pin,'v0.1-m');
    await p.click('#large28');await p.waitForSelector('#orb14[open]');
    const table=await p.locator('#edgeList28 button').evaluateAll(buttons=>buttons.map(b=>Array.from(b.children,x=>x.textContent)));
    A.equal(table.length,12);
    const syn=r.result.synapse,rows=table.map((v,i)=>{
       A.equal(v[2],syn.weights[i].toFixed(3));
       return {id:syn.targets[i],direction:syn.axes[i],raw:syn.strengths[i],alpha:v[1],weight:syn.weights[i],effective:syn.effective[i]}
    });
    d.tests.at(-1).edges=rows;await p.click('#close14')
   }
 }
 /* MORE */
 A.ok(d.tests.length);A.deepEqual(d.errors,[]);A.deepEqual(d.retired,[]);d.pass=true
 }catch(e){console.log(await status(p).catch(()=>p.url()),requests.slice(-7));await shot(target+'-failed').catch(()=>{});d.reason=e.message;throw e}
 finally{d.bundles=[...new Set(requests.map(x=>x.split('/')[1]))];fs.writeFileSync(path.join(out,target+'.json'),JSON.stringify(d,null,2)+'\n');await browser.close()}
 console.log('PASS',target,d.version)
}
main().catch(e=>{console.error(e);process.exitCode=1});
