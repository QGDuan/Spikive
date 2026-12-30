const path=require('node:path'),os=require('node:os'),fs=require('node:fs');
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const out=path.resolve(__dirname,'../checks'),url=process.env.URL11||'http://127.0.0.1:8792/';
(async()=>{
 const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--disable-gpu','--no-first-run']});
 const root=path.resolve(__dirname,'..'),err=[],rows=[];
 try{
  const p=await browser.newPage({viewport:{width:1270,height:785},acceptDownloads:true});
  p.on('pageerror',e=>{err.push(String(e));console.error(e)});
  p.on('request',r=>{if(!['GET','HEAD'].includes(r.method()))err.push('Non-local PLY access')});
  p.setDefaultTimeout(65000);
  const wait=async()=>await p.waitForFunction(()=>document.querySelector('#state').dataset.kind==='ready'&&!document.querySelector('main').inert);
  const source=path.resolve(root,'ply/scan97/sam1.ply');
  await p.goto(url+"?teacher=sam1");await wait();
  const hashes=new Set();
  for(const t of ['sam1','sam2','dinov3','radio']){
   if(t!=='sam1'){await p.selectOption('#teacher',t);await wait()}
   const [d]=await Promise.all([p.waitForEvent('download'),p.click('#exportModel')]);
   const name=d.suggestedFilename();assert.equal(name,'scan97-'+t+'-web.ply');
   const file=await d.path(),bytes=fs.readFileSync(file),offset=bytes.indexOf('end_header\n')+11;
   const header=bytes.subarray(0,offset).toString();
   assert(header.includes('semantic_31')&&header.includes('f_rest_44'));
   const n=+header.match(/element vertex (\d+)/)[1];assert.equal(bytes.length,offset+4*93*n+264836);
   assert(header.includes('element gsn_readout 264836'));
   const meta=await p.evaluate(()=>BOOT.packs['scan97-'+document.querySelector('#teacher').value]);
   const hash=b=>require('crypto').createHash('sha256').update(b).digest('hex');
   assert.equal(hash(bytes.subarray(-264836)),meta.mlpSha);
   assert.equal(hash(bytes),meta.webSha);
   const hf=require('crypto').createHash('sha256'),hg=require('crypto').createHash('sha256');
   for(let i=offset;i<bytes.length-264836;i+=4*93){
    hf.update(bytes.subarray(i+4*61,i+4*93));hg.update(bytes.subarray(i,i+4*61));
    const norm=Math.hypot(...[57,58,59,60].map(j=>bytes.readFloatLE(i+j*4)));assert(Math.abs(norm-1)<1e-5)
   }
   const f=hf.digest('hex'),g=hg.digest('hex');
   assert(!hashes.has(f));hashes.add(f);
   rows.push({name,n,bytes:bytes.length,feature:f,geometry:g});console.log(name,n,f.slice(0,10),g.slice(0,10));
   {
    const local=path.join(path.dirname(file),name);fs.copyFileSync(file,local);
    try{await p.setInputFiles('#localFile',local);await wait()}finally{fs.unlinkSync(local)}
    await wait();assert.equal(await p.inputValue('#scene'),'scan97');
    assert((await p.innerText('#finger')).includes('已匹配'));assert(await p.locator('#shRender').isVisible());
    await p.selectOption('#example','0');
    await p.waitForFunction(()=>document.getElementById('className').textContent.includes('预测'));
    assert.equal(await p.inputValue('#teacher'),t);
    await p.click('#allCloud')
   }
   await d.delete()
  }
  if(true){
   assert.equal(new Set(rows.map(r=>r.geometry)).size,4);
   await p.setInputFiles('#localFile',source);await wait();
   assert.equal(await p.inputValue('#scene'),'scan97');assert.equal(await p.inputValue('#teacher'),'sam1');
   assert((await p.innerText('#finger')).includes('已匹配'))
  }
  assert.deepEqual(err,[]);
  fs.writeFileSync(root+'/metrics/web11_export.json',JSON.stringify({err,rows},null,1));
  console.log('PASS')
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
