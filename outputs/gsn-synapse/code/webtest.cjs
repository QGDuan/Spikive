const {chromium}=require('playwright');
const assert=require('assert'),fs=require('fs'),path=require('path'),root=path.resolve(__dirname,'..');
(async()=>{
 const b=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--disable-gpu']});
 const p=await b.newPage({viewport:{width:1540,height:995}});p.setDefaultTimeout(12000);
 let errors=[];p.on('pageerror',e=>{errors.push(e.message);console.log(e.message)});
 try{
 const hashes=JSON.parse(fs.readFileSync(root+'/metrics/raw_id_hash.json','utf8'));
 const rows=fs.readFileSync(root+'/metrics/check.csv','utf8').trim().split(/\r?\n/).slice(1).map(x=>x.split(',')).filter(x=>x[7]==='True');
 const pure=fs.readFileSync(root+'/metrics/spatial.csv','utf8').trim().split(/\r?\n/).slice(1).map(x=>x.split(',')).filter(x=>x[7]==='True'&&x[8]==='L2');
 await p.goto('file://'+root+'/viewer/index.html');
 for (const k of ['scan97','scan24','garden','truck','room','horse','lounge','bonsai']){
  if(k!=='scan97')await p.selectOption('#scene',k);
  await p.waitForFunction(k=>d?.name===k&&ans?.mode==='shCheck'&&$('wait').hidden,k);
  if(k==='garden')await p.getByRole('button',{name:'圆桌面',exact:true}).click();
  if(k==='scan97'||k==='garden'||k==='scan24'){
   await p.waitForTimeout(1700);
   await p.screenshot({path:root+'/'+k+'.png'});
   await p.click('#bandButtons button:nth-child(3)');
   await p.click('#cams button:nth-child(2)');
   console.log('click',k,await p.innerText('#count'),await p.innerText('#readoutSH'))
  }
  const q=rows.filter(x=>x[0]===k&&Number(x[5])>=0).map(x=>[+x[5],+x[10],+pure.find(y=>y[0]===k&&y[5]===x[5])[10]]);
  const check=await p.evaluate(([q,hashes])=>q.map(([s,blend,raw])=>{
 const ans=d.query(s,'shOnly');let h=2166136261;
 for(const j of ans.ids.sort())h=Math.imul(h^j,16777619)>>>0;
 return [s,d.query(s,'shCheck').ids.length-blend,ans.ids.length-raw,h!==hashes[s]]
 }).filter(z=>z[1]||z[2]||z[3]),[q,hashes[k]]);
  console.log(k,q.length,'differences',JSON.stringify(check));
 }
 assert(!errors.length);console.log('UI checks complete')
 }catch(e){console.log('FAIL',e);await p.screenshot({path:root+'/test-error.png'});process.exitCode=1}finally{await b.close()}
})()
