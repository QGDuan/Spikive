// Headless, loopback-only browser check for web/fhgs.html.
// Pass --shots for reviewable full-size captures, --file for a local-file run.
const http=require('node:http'),fs=require('node:fs'),path=require('node:path'),os=require('node:os'),url=require('node:url'),assert=require('node:assert/strict');
const {chromium}=require('playwright');
const root=path.resolve(__dirname,'..'),web=path.join(root,'web');
const allow=new Set(['fhgs.html','style.css','fhgs8.css','fhgs8.js',...fs.readdirSync(path.join(web,'fhgs8')).filter(k=>k.endsWith('.js')).map(k=>'fhgs8/'+k)]);
const server=http.createServer((req,res)=>{
 const uri=req.url.split('?')[0].replace(/^\/v8\//,'');
 if(!allow.has(uri)){res.writeHead(404);res.end();return}
 res.writeHead(200,{'Content-Type':{'.css':'text/css','.js':'text/javascript','.html':'text/html'}[path.extname(uri)]+'; charset=utf-8'});
 fs.createReadStream(path.join(web,uri)).pipe(res)
});
const shots=process.argv.includes('--shots'),file=process.argv.includes('--file'),dir=process.env.GSN8_TEST||'/dev/shm/gsn8/ui-test';
const readCsv=name=>{
 const [head,...rows]=fs.readFileSync(path.join(root,'metrics',name+'.csv'),'utf8').trim().replace(/^\uFEFF/,'').split(/\r?\n/);
 return rows.map(row=>{const vals=row.split(',');return Object.fromEntries(head.split(',').map((k,i)=>[k,vals[i]]))})
};
(async()=>{
 if(shots)fs.mkdirSync(dir,{recursive:true});
 const errors=[];
 if(!file)await new Promise(ok=>server.listen(0,'127.0.0.1',ok));
 const where=file?url.pathToFileURL(path.join(web,'fhgs.html')).href:'http://127.0.0.1:'+server.address().port+'/v8/fhgs.html';
 const browser=await chromium.launch({executablePath:process.env.GSN8_CHROME||'/usr/bin/google-chrome',headless:true,args:['--disable-gpu','--no-first-run']});
 try{
  const p=await browser.newPage({acceptDownloads:true,viewport:{width:1440,height:1000}});
  p.setDefaultTimeout(8500);
  p.on('pageerror',e=>{errors.push(e.message);console.error(e.stack)});
  p.on('response',r=>{if(r.status()>=400&&!r.url().endsWith('.ico'))errors.push(r.url())});
  const shot=async label=>{if(shots)await p.screenshot({path:path.join(dir,'fhgs8-'+label+'.png')})};
  const ready=()=>p.waitForFunction(()=>!!current&&document.querySelector('#warning').hidden&&document.querySelector('#strip button'));
  await p.goto(where);await ready();
  assert.equal(await p.locator('#scene option').count(),8);
  assert.equal(await p.locator('#b option').count(),8);
  const checks=await p.evaluate(async()=>{
   const result={};
   for(const group of [...scenes,'all43','click18','scene_mean'])for(const arm of arms)result[group+'/'+arm]=combined(arm,group==='click18'?'click':'all',scenes.includes(group)?group:group==='scene_mean'?'scene':'camera');
   return {result,short,clicks:clickable.length,tests:totalCount,trains:trainCount}
  });
  assert.deepEqual([checks.clicks,checks.tests,checks.trains],[18,43,238]);
  let n=0;
  for(const r of readCsv('multi8_summary')){
   const x=checks.result[r.group+'/'+r.method];
   ['psnr','ssim','coverage','upper','lower','edge_f1','mae'].forEach((col,i)=>{assert(Math.abs(x[i]-Number(r[col]))<1.e-7,col+' mismatch at '+r.group+'/'+r.method);n++})
  }
  for(const r of readCsv('fhgs8_summary')){
   ['psnr','ssim','coverage','mae','edge'].forEach((name,i)=>{assert(Math.abs(checks.short[r.method][i]-Number(r['end_'+name]))<1.e-7);n++})
  }
  console.log('Paired scalars',n);
  for(const width of [1440,1180,995,867,768,660,565,454,390,350,320]){
   await p.setViewportSize({width,height:965});
   await p.waitForFunction(()=>document.fonts.status==='loaded');
   const overflow=await p.evaluate(()=>document.documentElement.scrollWidth-innerWidth);
   if(shots&&[1440,768,390].includes(width))await shot(width);
   assert.equal(overflow,0,'overflow at '+width)
  }
  await p.setViewportSize({width:1360,height:985});
  await p.selectOption('#camera','14');await ready();await p.selectOption('#a','v5');await ready();
  await p.click('#layers button[value=error]');await shot('error');
  await p.click('#imgB');assert.equal(await p.inputValue('#zoom'),'2');await p.click('#layers button[value=wipe]');
  const box=await p.locator('#swipe').boundingBox();
  await p.mouse.move(box.x+.2*box.width,box.y+box.height*.3);await p.mouse.down();await p.mouse.move(box.x+.7*box.width,box.y+box.height*.4);await p.mouse.up();
  assert(Math.abs(70-Number(await p.inputValue('#slider')))<=1);await shot('wipe');
  await p.click('#layers button[value=image]');await p.click('#next');await ready();await p.click('#prev');await ready();
  assert.equal(await p.inputValue('#camera'),'14');
  for(const scene of await p.locator('#scene option').evaluateAll(xs=>xs.map(x=>x.value))){
   await p.selectOption('#scene',scene);await ready();
   for(const m of ['photo','v5','consensus','rgb','sam1','sam2','dinov3','radio']){
    await p.selectOption('#b',m);await ready();assert.equal(await p.inputValue('#b'),m)
   }
  }
  await p.selectOption('#pool','click');assert.equal(await p.inputValue('#plotPool'),'click');
  await p.selectOption('#plotPool','all');assert.equal(await p.inputValue('#pool'),'all');
  await p.selectOption('#teacher','radio');await p.locator('#gains [data-scene="garden"]').click();await ready();
  assert.equal(await p.inputValue('#scene'),'garden');assert.equal(await p.inputValue('#a'),'rgb');assert.equal(await p.inputValue('#b'),'radio');
  for(const k of ['camera','scan97','scene'])await p.selectOption('#weight',k);
  for(const id of ['apGroup','shortMetric'])for(const val of await p.locator('#'+id+' option').evaluateAll(xs=>xs.map(x=>x.value)))await p.selectOption('#'+id,val);
  for(const id of ['mainResults','diagnostics','short','transfer']){
   await p.evaluate(s=>document.getElementById(s).scrollIntoView(),id);await shot(id);
  }
  const save=p.waitForEvent('download');await p.click('#download');const csv=await save;
  assert.equal(fs.readFileSync(await csv.path(),'utf8').trim().split('\n').length,302);
  await p.goto(where+'?scene=truck&view=66&a=rgb&b=radio&mode=wipe&zoom=2');await ready();
  assert.equal(await p.inputValue('#camera'),'66');assert(await p.isVisible('#swipe'));
  const visual=await p.evaluate(async()=>{
   let count=0,error=0;
   for(const row of clickable){
    const key=row.scene+'_'+row.view;
    const photo=await decode(key,'photo');
    for(const k of ['photo',...arms]){
     const z=await decode(key,k);count++;
     if(!z.image.width||!z.image.height||photo.image.width!==z.image.width||photo.image.height!==z.image.height)throw Error(key);
     if(k==='photo')continue;
     const map=heatmap(z);if(!map.width||!map.height||z.error.length!==map.width*map.height)throw Error('bad tiles');
     let sum=0;
     for(let y=0;y<z.th;y++)for(let x=0;x<z.tw;x++)sum+=Math.min(tile,z.image.height-y*tile)*Math.min(tile,z.image.width-x*tile)*z.error[y*z.tw+x];
     const mae=sum/(z.image.width*z.image.height*255);
     if(Math.abs(mae-row.score[k][6])>1.001/255)throw Error('mismatched residuals');
     error++
    }
   }
   return [count,error]
  });
  assert.deepEqual(visual,[144,126]);console.log('WebP previews / error grids',visual);
  assert.deepEqual(errors,[]);console.log('PASS',file?'file':'http')
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1}).finally(()=>{if(!file)server.close()})
