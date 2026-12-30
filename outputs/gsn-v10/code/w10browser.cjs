// Assert camera-sized RGB from the actual app canvas in headless Chrome.
const path=require('path'),os=require('os'),fs=require('fs');
const {chromium}=require('playwright');
const url='http://127.0.0.1:'+(process.env.GSN_PORT||'8791')+'/';
const cams=require('../ray/cameras9.json');
const V=path.resolve(__dirname,'..');
const expect=(ok,why)=>{if(!ok)throw Error(why)};
let browser;
(async()=>{
 browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--disable-gpu','--no-first-run']});
 const p=await browser.newPage({viewport:{width:1440,height:900},deviceScaleFactor:1,acceptDownloads:true});
 const err=[];p.on('pageerror',e=>{console.error(e.message);err.push(e.message)});
 const ready=async()=>{
  await p.waitForFunction(()=>document.querySelector('#state').dataset.kind==='ready'&&!document.querySelector('#view').disabled&&(document.body.classList.contains('local')||document.querySelector('#photo-load').hidden),null,{timeout:40000});
  await p.evaluate(()=>new Promise(ok=>requestAnimationFrame(()=>requestAnimationFrame(ok))))
 };
 const test=[],stats=[];
 await p.goto(url);await ready();
 for(const sc of (process.argv.length>2?process.argv.slice(2):Object.keys(cams))){
  if((await p.inputValue('#scene'))!==sc)await p.selectOption('#scene',sc);
  await ready();
  // Read actual camera JPEG and rendered canvas in a common native-size viewport.
  for(const c of cams[sc]){
   const [w,h]=c.size;
   await p.evaluate(([w,h])=>{const el=document.querySelector('#cloud');el.style.maxWidth="none";el.style.maxHeight="none";el.style.width=w+'px';el.style.height=h+'px'},c.size);
   await p.selectOption('#view',String(c.view));await ready();
   await p.waitForFunction(([w,h])=>{const c=document.querySelector('#cloud');return c.width===w&&c.height===h},[w,h],{timeout:15000});
   const q=await p.evaluate(()=>{
    const cloud=document.querySelector('#cloud'),photo=document.querySelector('#photo'),w=cloud.width,h=cloud.height;
    if(w!==photo.width||h!==photo.height)throw Error('camera mismatch');
    const a=cloud.getContext('2d').getImageData(0,0,w,h).data,b=photo.getContext('2d').getImageData(0,0,w,h).data;
    let sum=0,cov=0;
    for(let k=0;k<a.length;k+=4){
     const alpha=a[k+3]/255;cov+=alpha>.5?1:0;
     for(let j=0;j<3;j++)sum+=(a[k+j]*alpha-b[k+j])**2
    }
    return {coverage:cov/(w*h),psnr:10*Math.log10(255**2/(sum/(3*w*h)))}
   });
   stats.push({sc,view:c.view,w,h,...q})
  }
  console.log(sc,stats.length);
 }
 expect(!err.length,err.join(' '));
 const out=[Object.keys(stats[0]),...stats.map(x=>Object.values(x))].map(x=>x.join(',')).join('\n');
 fs.writeFileSync(path.join(V,'metrics/w10chrome'+(process.argv.length>2?'_subset':'')+'.csv'),out+'\n');
 console.log('cameras',stats.length,'PSNR',stats.reduce((sum,q)=>sum+q.psnr,0)/stats.length)
})().catch(e=>{console.error(e);process.exitCode=1}).finally(async()=>{if(browser)await browser.close()});
