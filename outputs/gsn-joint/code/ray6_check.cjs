const fs=require('node:fs'),path=require('node:path'),os=require('node:os');
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const root=path.join(__dirname,'..'),dir=root+'/live/checks/play';
const base=process.env.GSN_PLAY_URL||'http://127.0.0.1:8786/play.html';
const allRecords=fs.readFileSync(root+'/metrics/ray_ids6.csv','utf8').trim().split(/\r?\n/).slice(1)
 .map(r=>r.split(',')).map(r=>[...r.slice(0,7),r[8],'observed',r[9],r[10]]);
const examples=JSON.parse(fs.readFileSync(root+'/web/examples6.json','utf8'));
(async()=>{
 const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--disable-gpu','--no-first-run']});
 try{
  const p=await browser.newPage();
  await p.goto(base);
  await p.waitForFunction(()=>document.querySelector('#seed').textContent.includes('62615'));
  await p.check('#multiHit');
  await p.waitForFunction(()=>document.querySelector('#seed').textContent.includes('118788'));
  await p.uncheck('#multiHit');
  await p.waitForFunction(()=>document.querySelector('#seed').textContent.includes('62615'));
  if(process.argv.includes('--workers')){
   // A separate browser Worker pass measures all 402 prompts per decoder.
   // No page painting or layout included. Keep the cold and warm rows.
   await p.goto(base.slice(0,base.lastIndexOf('/')+1)+'cameras6.json');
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
       const data=await query({type:'click',multi:true,method,view:+src,x:+x,y:+y},'result');
       const total=performance.now()-start;
       const hash=await crypto.subtle.digest('SHA-256',data.ids);
       const digest=Array.from(new Uint8Array(hash)).map(c=>c.toString(16).padStart(2,'0')).join('');
       if(digest!==ref||data.n!==+n||data.seed!==+seed||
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
   assert.equal(rows.length,402);
   fs.writeFileSync(dir+'/rays.csv','scene,method,idx,direction,click,seed,n,decode_ms,worker_roundtrip_ms,final_wave,sha256\n'+rows.map(r=>r.join(',')).join('\n')+'\n');
   console.log('OK 402 Chrome Worker results with exact seed, count, ID order and wave checks');
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
