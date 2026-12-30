const {chromium}=require(process.env.PLAYWRIGHT||'playwright');
const root=require('path').resolve(__dirname,'..'),fs=require('fs'),assert=require('assert'),os=require('os');
(async()=>{
 let folder=fs.mkdtempSync(os.tmpdir()+'/gsndrag-'),file=folder+'/offline.html';
 fs.copyFileSync(root+'/GSN-PLY.html',file);
 let b=await chromium.launch({executablePath:process.env.CHROME||'/usr/bin/google-chrome',headless:true,args:['--disable-gpu']});
 const p=await b.newPage({viewport:{width:1490,height:980}}),errors=[],other=[];
 p.on('pageerror',e=>{errors.push(e.message);console.log(e.message)});p.on('request',x=>{if(x.url()!=='file://'+file)other.push(x.url().slice(0,70))});
 p.setDefaultTimeout(12000);
 try{
   await p.goto('file://'+file);await p.waitForFunction(()=>window.loadGSN&&!!ans);assert.equal(await p.innerText('#count'),'8,938');
   await p.screenshot({path:'offline.jpg',quality:95});
   let test=root+'/models/拖入试用_scan97.ply';
   // Dispatch the browser drop event, using a browser File.
   await p.setInputFiles('#dropFile',test);
   await p.waitForFunction(()=>!importing&&!!d.original);
   console.log('restored',await p.innerText('#fileInfo'));
   let get=p.waitForEvent('download');await p.click('#preserve');await(await get).saveAs('reimport.ply');
   let count=await p.evaluate(()=>d.query(20308,'pulse').ids.length);
   let buf=fs.readFileSync(test),offset=buf.indexOf('end_header\n')+11;assert(offset>12);buf.writeFloatLE(buf.readFloatLE(offset)+0.0001,offset);
   fs.writeFileSync(folder+'/different.ply',buf);
   await p.evaluate(()=>{let input=document.createElement('input');input.type='file';input.id='testDrop';document.body.appendChild(input)});
   await p.setInputFiles('#testDrop',folder+'/different.ply');
   await p.evaluate(()=>{let dt=new DataTransfer();dt.items.add(document.getElementById('testDrop').files[0]);window.dispatchEvent(new DragEvent('drop',{dataTransfer:dt,bubbles:true,cancelable:true}))});
   await p.waitForFunction(()=>d.custom&&!importing);assert.equal(await p.inputValue('#model'),'pulse');
   assert.equal(await p.evaluate(()=>d.query(20308,'pulse').ids.length),count);console.log('own weights, without matching scene',count,await p.innerText('#fileInfo'));
   await p.setInputFiles('#dropFile','reimport.ply');await p.waitForFunction(()=>!importing&&d.N===8938);
   console.log('full PLY reimport',await p.innerText('#fileInfo'));assert.equal(await p.inputValue('#model'),'pulse');
   await p.selectOption('#scene','scan97');await p.waitForFunction(()=>d.name==='scan97');assert.equal(await p.innerText('#count'),'8,938');
   console.log('network or dependency requests',other,'errors',errors);assert(!errors.length&&!other.length);console.log('PASS');
 }finally{await b.close();fs.rmSync(folder,{recursive:true,force:true})}
})().catch(e=>{console.error(e);process.exitCode=1})
