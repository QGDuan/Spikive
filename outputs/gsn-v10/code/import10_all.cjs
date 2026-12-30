const path=require('node:path'),os=require('node:os'),fs=require('node:fs');
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const out=path.resolve(__dirname,'../checks'),url=process.env.URL10||'http://127.0.0.1:8791/';
(async()=>{
 const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--disable-gpu','--no-first-run']});
 const root=path.resolve(__dirname,'..'),err=[],rows=[];
 try{
  const p=await browser.newPage({viewport:{width:1270,height:785},acceptDownloads:true});
  p.on('pageerror',e=>{err.push(String(e));console.error(e)});
  p.on('request',r=>{if(!['GET','HEAD'].includes(r.method()))err.push('Non-local PLY access')});
  p.setDefaultTimeout(65000);
  const wait=async()=>await p.waitForFunction(()=>document.querySelector('#state').dataset.kind==='ready'&&!document.querySelector('main').inert);

  const cases=JSON.parse(fs.readFileSync(root+'/metrics/web10_clicks.json','utf-8')).records;
  const list=fs.readFileSync(root+'/ply/index.csv','utf-8').trim().split(/\r?\n/).slice(1);
  assert.equal(list.length,32);
  await p.goto(url);await wait();
  for(const line of list){
   const [sc,t,n,b,h,sha,geo,feat,name]=line.split(',');
   const start=Date.now();
   await p.setInputFiles('#localFile',path.join(root,'ply',name));await wait();
   assert.equal(await p.inputValue('#scene'),sc);assert.equal(await p.inputValue('#teacher'),t);
   assert.equal(await p.textContent('#modelName'),name);
   assert((await p.textContent('#finger')).includes('已匹配'));
   const ready=Date.now()-start;
   const ref=cases.find(r=>r.scene===sc && r.teacher===t && r.idx!=='free');
   assert.equal(ref.pid,sha);
   await p.evaluate(idx=>{
      const el=document.getElementById('example');el.value=String(idx);el.dispatchEvent(new Event('change'));
   },ref.idx);
   await p.waitForFunction(()=>!document.getElementById('save').disabled);
   await p.waitForFunction(v=>+document.getElementById('count').textContent.replaceAll(',','')===v,ref.count);
   if(t==='radio')await p.waitForFunction(v=>document.getElementById('className').textContent===v,ref.predicted);
   const row={sc,t,name,sha,feat,geo,ready,count:ref.count,predicted:ref.predicted};
   rows.push(row);console.log(sc,t,row.ready,row.count,row.predicted);
   fs.writeFileSync(root+'/metrics/web10_import.json',JSON.stringify(rows,null,1))
  }
  assert.deepEqual(err,[]);
  console.log('PASS',rows.length)
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
