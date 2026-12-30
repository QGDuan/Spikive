const path=require('node:path'),os=require('node:os'),fs=require('node:fs');
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const out=path.resolve(__dirname,'../checks'),url=process.env.URL9||'http://127.0.0.1:8789/';
function file(mode) {
 let fields=['float x','float y','float z','uchar red','uchar green','uchar blue'];
 if(mode==='pulse')fields.push('int gsn_count','float gsn_bias','int gsn_dst_0','float gsn_w_0');
 if(mode==='feature')fields.push('float semantic_0','float semantic_1');
 if(mode==='label')fields.push('uchar semantic_class');
 const n=21*21,rows=['ply','format ascii 1.0','comment class 17 Desk','comment class 230 Other','element vertex '+n,...fields.map(k=>'property '+k),'end_header'];
 for(let i=0;i<n;i++){
  const x=i%21-10,y=Math.floor(i/21)-10,r=[x,y,0,128,185,210];
  if(mode==='pulse')r.push(1,-.5,(i+1)%n,1);
  if(mode==='feature')r.push(x>3?1:0,x>3?0:1);
  if(mode==='label')r.push(x>3?230:17);
  rows.push(r.join(' '))
 }
 return {name:mode+'.ply',mimeType:'application/octet-stream',buffer:Buffer.from(rows.join('\n')+'\n')}
}
(async()=>{
 const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--disable-gpu','--no-first-run']});
 const log=[],err=[]; 
 try{
  const p=await browser.newPage({viewport:{width:1260,height:800},acceptDownloads:true});
  p.on('pageerror',e=>err.push('error '+e));p.on('response',r=>{if(r.status()>=400&&!r.url().endsWith('favicon.ico'))err.push([r.status(),r.url()])});
  p.on('request',r=>{if(!['GET','HEAD'].includes(r.method()))err.push([r.method(),r.url()])});
  const info=async()=>p.evaluate(()=>({scene:document.querySelector('#scene').value,teacher:document.querySelector('#teacher').value,name:document.querySelector('#state').textContent,count:document.querySelector('#count').textContent,seed:document.querySelector('#seed').textContent,info:document.querySelector('#localInfo').textContent}));
  const wait=async()=>{await p.waitForFunction(()=>document.querySelector('#state')?.dataset.kind==='ready'&&!document.querySelector('main').inert,null,{timeout:60000});await p.waitForTimeout(210)};
  await p.goto(url);await wait();
  for(const mode of ['colour','feature','pulse','label']){
   if(mode==='label'){
    const f=file(mode);
    await p.evaluate(({name,data})=>{const d=new DataTransfer();d.items.add(new File([new Uint8Array(data)],name));window.dispatchEvent(new DragEvent('drop',{bubbles:true,dataTransfer:d}))},{name:f.name,data:[...f.buffer]});
   }else await p.setInputFiles('#localFile',file(mode));
   await wait();const init=await info();console.log(mode,init);
   assert.equal(init.scene,'local');assert.equal(init.teacher,mode==='label'?'colour':mode);
   assert.equal(await p.locator('#semToggle').isVisible(),mode==='label');
   if(mode==='label'){await p.click('#semToggle .toggle');await wait()}
   const {x,y,width:w,height:h}=await p.locator('#cloud').boundingBox();
   await p.mouse.click(x+w*.5,y+h*.5);await wait();
   const sel=await info();console.log('selected',sel);
   assert.equal(+sel.count,mode==='label'||mode==='feature'?294:441);
   if(mode==='label'){
    assert.ok(sel.seed.includes('Desk'));
    const [dl]=await Promise.all([p.waitForEvent('download'),p.click('#save')]);
    const bytes=fs.readFileSync(await dl.path()),h=bytes.indexOf('end_header\n')+11;
    assert.equal(bytes.length,h+294*23);
    assert.equal(bytes[h+19],17)
   }
   await p.screenshot({path:out+'/local-'+mode+'.jpg',quality:85});log.push({mode,sel})
  }
  await p.setInputFiles('#localFile',{name:'bad.ply',buffer:Buffer.from('no'),mimeType:'application/octet-stream'});await wait();
  assert.match((await info()).name,/无法读取/);
  await p.selectOption('#scene','scan97');await wait();
  const r=await info();assert.equal(r.teacher,'sam1');assert.equal(r.scene,'scan97');assert.equal(await p.locator('#semToggle').isVisible(),true);
  assert.equal(await p.locator('#scene option').count(),8);
  console.log('PASS',r);
 }finally{
  fs.writeFileSync(out+'/local-checks.json',JSON.stringify({log,err},null,2));
  console.log('errors',err);await browser.close()
 }
 if(err.length)process.exitCode=1;
})().catch(e=>{console.error(e);process.exitCode=1});
