const fs=require('node:fs'),path=require('node:path'),os=require('node:os');
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const root=path.join(__dirname,'..'),dir=root+'/live/checks/play';
const base=process.env.GSN_PLAY_URL||'http://127.0.0.1:8786/play.html';
const allRecords=fs.readFileSync(root+'/metrics/ids6.csv','utf8').trim().split(/\r?\n/).slice(1)
 .map(r=>r.split(',')).filter(r=>r[8]!=='v5');
const records=allRecords.filter(r=>r[1]==='A'&&r[3]==='0');
const examples=JSON.parse(fs.readFileSync(root+'/web/examples6.json','utf8'));
fs.mkdirSync(dir,{recursive:true});
(async()=>{
 const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--disable-gpu','--no-first-run']});
 try{
  const errors=[],p=await browser.newPage({viewport:{width:1440,height:960},acceptDownloads:true});
  p.on('pageerror',e=>{errors.push(e.message);console.error(e)});
  p.on('requestfailed',r=>errors.push(r.url()));
  // Independently observe actual Worker outputs without substituting any computations.
  await p.addInitScript(()=>{
   const Native=window.Worker;
   window.received=0;
   window.Worker=class extends Native{
    constructor(...args){super(...args);this.addEventListener('message',({data})=>{
     if(data.type==='result'){window.lastResult=data;window.received++}
    })}
   };
  });
  const ready=async()=>{
   await p.waitForFunction(()=>document.querySelector('#state')?.dataset.kind==='error'||
    (!document.querySelector('#method').disabled&&document.querySelector('#photo-load').hidden),null,{timeout:80000});
   const state=await p.innerText('#state');
   assert.equal(await p.getAttribute('#state','data-kind'),'ready',state);
   await p.evaluate(()=>new Promise(ok=>requestAnimationFrame(()=>requestAnimationFrame(ok))));
  };
  const shot=name=>p.screenshot({path:dir+'/'+name+'.png',fullPage:true});
  const sample=()=>p.evaluate(async()=>{
   const {seed,n,ids,waves}=window.lastResult,hash=await crypto.subtle.digest('SHA-256',ids);
   return [seed,n,Array.from(new Uint8Array(hash)).map(c=>c.toString(16).padStart(2,'0')).join(''),waves.length]
  });
  const compare=async()=>{
   const [sc,m,idx]=await Promise.all(['#scene','#method','#example'].map(k=>p.inputValue(k)));
   const ref=records.find(r=>r[0]===sc&&r[2]===idx&&r[8]===m);
   assert(ref);
   const got=await sample();
   assert.deepEqual(got.slice(0,3),[+ref[7],+ref[9],ref[10]],JSON.stringify([sc,m,idx,got,ref]));
   assert.equal((await p.innerText('#count')).replaceAll(',',''),ref[9]);
   assert((await p.innerText('#ms')).includes('ms'));
   assert.equal(await p.inputValue('#wave'),String(got[3]-1))
  };
  const download=async()=>{
   const [dl]=await Promise.all([p.waitForEvent('download'),p.click('#save')]);
   const buf=fs.readFileSync(await dl.path()),marker=Buffer.from('end_header\n');
   const split=buf.indexOf(marker)+marker.length,head=buf.subarray(0,split).toString();
   const [n,xyz,rgb]=await p.evaluate(()=>{
     const r=window.lastResult,n=r.waves[document.querySelector('#wave').value];
     return [n,Array.from(r.xyz.subarray(0,n*3)),Array.from(r.rgb.subarray(0,n*3))]
   });
   assert(head.includes('element vertex '+n+'\n'));assert(head.includes('uchar blue'));
   assert.equal(buf.length-split,n*15);
   for(let j=0;j<n;j++)for(let c=0;c<3;c++){
     assert.equal(buf.readFloatLE(split+j*15+4*c),xyz[3*j+c]);
     assert.equal(buf[split+j*15+12+c],rgb[3*j+c])
   }
   return n
  };
  await p.goto(base);await ready();await compare();
  assert.equal(await p.inputValue('#scene'),'scan97');assert.equal(await p.inputValue('#method'),'observed');
  assert.equal(await p.locator('#scene option').count(),8);assert.equal(await p.locator('#method option').count(),5);
  const initial=await sample();assert.equal(initial[1],7882);
  await shot('scan97');
  const [png]=await Promise.all([p.waitForEvent('download'),p.click('#snapshot')]);
  const im=fs.readFileSync(await png.path());assert.equal(im.readUInt32BE(16),1920);assert.equal(im.readUInt32BE(20),1020);
  fs.writeFileSync(dir+'/snapshot.png',im);
  console.log('scan97',initial,await download());
  for(const w of [320,360,390,430,540,550,568,690,720,721,768,845,870,871,1024,1290]){
   await p.setViewportSize({width:w,height:930});
   const check=await p.evaluate(()=>[document.documentElement.scrollWidth,innerWidth,
    [...document.querySelectorAll('.shell,.choices,.head,.panes,.control,.wavebox,.pane')].filter(e=>e.scrollWidth>e.clientWidth+2).map(x=>x.className)]);
   assert(check[0]<=check[1]+1&&check[2].length===0,JSON.stringify(check));
   if(w===390)await shot('mobile')
  }
  await p.setViewportSize({width:1440,height:960});
  await p.selectOption('#view','43');await ready();assert.deepEqual(await sample(),initial);
  assert.equal(await p.evaluate(()=>window.received),1);
  await shot('cross');
  await p.selectOption('#view','23');await ready();
  await p.locator('#wave').fill('0');assert.equal(await download(),1);
  await p.click('#play');await p.waitForFunction(()=>Number(document.querySelector('#wave').value)>0);
  await p.click('#last');await compare();
  await ready();
  const cloud=async()=>require('node:crypto').createHash('sha256').update(await p.evaluate(()=>document.querySelector('#cloud').toDataURL())).digest('hex');
  const box=await p.locator('#cloud').boundingBox(),orig=await cloud();
  await p.mouse.move(box.x+80,box.y+170);await p.mouse.down();await p.mouse.move(box.x+170,box.y+130,{steps:8});await p.mouse.up();
  await ready();assert.notEqual(await cloud(),orig);await p.click('#reset');await ready();assert.equal(await cloud(),orig);
  await p.click('#plus-photo');await p.click('#home-photo');
  const r=await p.locator('#photo').boundingBox();
  await p.mouse.click(r.x+498.5*r.width/862,r.y+376.5*r.height/644);await ready();
  assert.equal(await p.inputValue('#example'),'custom');assert.deepEqual(await sample(),initial);
  // Choose a different ray, one not among the 60 listed prompts. Its 1-based
  // map index in the first result gives an independent expected seed.
  const custom=await p.evaluate(()=>{
    const {ids,maps}=window.lastResult;
    for(let x=470;x<485;x++){
      const k=maps[23][376*862+x];
      if(k>1&&k===maps[23][376*862+x+1])return [x,ids[k-1]]
    }
  });
  assert(custom);
  await p.mouse.click(r.x+(custom[0]+.5)*r.width/862,r.y+376.5*r.height/644);await ready();
  assert.equal((await sample())[0],custom[1]);
  await p.goto(base+'?scene=truck&idx=7&method=observed');await ready();await compare();
  assert.equal(await p.inputValue('#example'),'7');await shot('truck');
  if(process.argv.includes('--quick'))return;
  let views=0,n=0,calls=0;
  for(const sc of Object.keys(examples)){
   if(sc!==await p.inputValue('#scene')){await p.selectOption('#scene',sc);await ready()}
   const vs=await p.locator('#view option').evaluateAll(list=>list.map(t=>t.value));
   const got=await sample();
   for(const v of vs){await p.selectOption('#view',v);await ready();assert.deepEqual(await sample(),got);views++}
   for(const ex of examples[sc]){
    await p.selectOption('#example',String(ex.idx));await ready();await compare();n++;
    if(['bonsai','scan24','room'].includes(sc)&&ex.idx===0)await shot(sc);
    for(const m of (ex.idx===0||process.argv.includes('--all')?['base','surface','boundary','joint','observed']:['observed'])){
      await p.selectOption('#method',m);await ready();await compare();calls++
    }
   }
   console.log(sc,n,'examples',calls,'checks')
  }
  assert.equal(n,60);assert.equal(views,18);assert.deepEqual(errors,[]);
  console.log('OK 8 scenes, 18 cameras, 60 examples, 5 methods, exact ordered SHA, view preservation, free pixel, pulses, rotation, binary PLY, PNG, 16 widths');
  if(process.argv.includes('--workers')){
   // A separate browser Worker pass measures all 402 prompts per decoder.
   // No page painting or layout included. Keep the cold and warm rows.
   await p.goto(base.slice(0,base.lastIndexOf('/')+1)+'render.html');
   const rows=[];
   for(const sc of Object.keys(examples)){
    const events=allRecords.filter(row=>row[0]===sc).sort((a,b)=>(a[8]!=='observed')-(b[8]!=='observed'));
    const records=await p.evaluate(async({sc,events})=>{
     const worker=new Worker('decode6.js');
     const query=(q,expected)=>new Promise((ok,bad)=>{
      worker.onerror=e=>bad(new Error(e.message));
      worker.onmessage=({data})=>{
       if(data.type==='error')bad(Error(data.message));
       if(data.type===expected)ok(data)
      };
      worker.postMessage(q)
     });
     const results=[];
     try{
      await query({type:'load',scene:sc},'loaded');
      const cameras=(await (await fetch('cameras6.json')).json())[sc];
      for(const row of events){
       const [,direction,idx,click,src,x,y,seed,method,n,ref]=row;
       const w=cameras.find(c=>c.view===+src).size[0];
       const start=performance.now();
       const data=await query({type:'click',method,view:+src,x:+x,y:+y},'result');
       const total=performance.now()-start;
       const hash=await crypto.subtle.digest('SHA-256',data.ids);
       const digest=Array.from(new Uint8Array(hash)).map(c=>c.toString(16).padStart(2,'0')).join('');
       if(digest!==ref||data.n!==+n||data.seed!==+seed||data.maps[src][+x+w*(+y)]!==1||
          data.waves[0]!==1||data.waves.at(-1)!==data.n||!data.waves.every((v,i)=>!i||v>data.waves[i-1]))
           throw Error('Browser mismatch '+JSON.stringify(row));
       results.push([sc,method,idx,direction,click,data.seed,data.n,data.ms,total,data.waves.length-1,digest])
      }
     }finally{worker.terminate()}
     return results
    },{sc,events});
    rows.push(...records);
    console.log(sc,'worker',rows.length)
   }
   assert.equal(rows.length,2010);
   fs.writeFileSync(dir+'/chrome.csv','scene,method,idx,direction,click,seed,n,decode_ms,worker_roundtrip_ms,final_wave,sha256\n'+rows.map(r=>r.join(',')).join('\n')+'\n');
   console.log('OK 2010 Chrome Worker results with exact seed, count, ID order, map and wave checks');
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
