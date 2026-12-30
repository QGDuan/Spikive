const path=require('node:path'),os=require('node:os'),assert=require('node:assert/strict');
const {chromium}=require('playwright');
(async()=>{
const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--no-first-run']});
try{
 const p=await browser.newPage({viewport:{width:1400,height:1000}}),e=[];
 p.on('pageerror',err=>{console.log(err.message);e.push(err.message)});
 p.on('console',r=>{if(r.type()==='error'&&!r.text().includes('favicon'))console.error(r.text().slice(0,130))});
 p.setDefaultTimeout(9000);
 const dest=process.argv[2]||'http://127.0.0.1:8772/v8/';
 await p.goto(dest);await p.waitForFunction(()=>by('fieldDelta').dataset.ready);
 await p.evaluate(()=>by('delivered').scrollIntoView());await p.waitForLoadState('networkidle');
 for(const w of [1400,375,320]){
   await p.setViewportSize({width:w,height:1000});
   await p.evaluate(()=>window.scrollTo({top:by('delivered').getBoundingClientRect().top+scrollY,behavior:'instant'}));
   await p.screenshot({path:path.join(__dirname,'../checks/field'+w+'.jpg'),quality:86});
   assert.equal(await p.evaluate(()=>document.documentElement.scrollWidth-innerWidth),0);
 }
 await p.setViewportSize({width:1400,height:900});
 await p.click('#fieldZoom');await p.selectOption('#fieldScene','garden');await p.selectOption('#fieldTeacher','radio');
 await p.waitForFunction(()=>by('fieldDelta').dataset.ready.includes('garden')&&by('fieldDelta').dataset.ready.includes('radio'));
 await p.selectOption('#fieldScene','scan97');await p.selectOption('#fieldCamera',{index:2});
 await p.click('#fieldLayer button[value="selected"]');
 await p.waitForFunction(()=>by('fieldDelta').dataset.ready==='scan97_0_'+by('fieldCamera').value+'_radio');
 const checked=await p.evaluate(async()=>{
  let n=0;
  for(const t of cases)for(const v of t.views){
   const key=t.scene+'_'+t.idx+'_'+v.camera,r=window.DELIVERY8[key],bytes=Uint8Array.from(atob(r[8]),c=>c.charCodeAt(0));
   const [raw]=await unpack8(bytes,[v],8);
   const list=[0,1,2,3,4,5,6,7],{truth,neighbor,masks}=inspect(raw,v,list,list);
   for(const i of list){
    let fp=0,fn=0,b=0,tp=0;const x=masks[i];
    for(let j=0;j<truth.length;j++){
     if(x[j]){if(truth[j])tp++;else fp++;if(neighbor?.[j])b++}else if(truth[j])fn++
    }
    if(tp+fn!==v.pixels||fp!==r[i][0]||fn!==r[i][1]||(neighbor&&b!==r[i][2]))throw Error(key+' '+i);n++;
   }
  }
  return n
 });
 console.log('verified',checked,'masks');assert.equal(checked,904);assert.deepEqual(e,[])
}finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
