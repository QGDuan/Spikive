'use strict';
const fs=require('node:fs'),path=require('node:path'),os=require('node:os'),a=require('node:assert/strict');
const {chromium}=require('playwright');
(async()=>{
 const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--disable-gpu','--no-first-run']});
 try{
 const errors=[],rows=[],page=await browser.newPage({viewport:{width:1360,height:884}});
 page.setDefaultTimeout(14000);page.on('pageerror',e=>{console.log(e.message);errors.push(e.message)});
 const frame=()=>page.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(()=>resolve()))));
 const digest=async()=>{await frame();return page.evaluate(async()=>{
  const v=document.querySelector('#surface14'),b=v.getContext('2d').getImageData(0,0,v.width,v.height).data;
  return [Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',b))).map(x=>x.toString(16).padStart(2,'0')).join(''),b.reduce((n,x,i)=>n+(i%4===3&&x>0),0)]
 })};
 for(const t of (process.env.TEACHERS||'sam1,sam2,dinov3,radio').split(',')){
  await page.goto('http://127.0.0.1:'+(process.env.PORT||18814)+'/?scene=scan97&teacher='+t);
  await page.waitForFunction(()=>document.querySelector('#cloud').dataset.render==='full'&&!document.querySelector('#example').disabled);
  a.equal(await page.locator('#size,.radius').count(),0);
  a(!(await page.locator('body').innerText()).includes('点径'));
  if(t==='sam1'){
   await page.click('#inspect14');await frame();a.equal(await page.inputValue('#type14'),'rgb');await page.click('#close14')
  }
  await page.selectOption('#example','0');await page.waitForFunction(()=>!document.querySelector('#save').disabled&&!document.querySelector('#shell').hidden);
  if(t==='sam2'){
    await page.waitForSelector('canvas[data-wave-layer=cloud]');
    await page.waitForTimeout(560);
    await page.screenshot({path:'checks/wave14.jpg',quality:92});
  }
  await page.waitForFunction(()=>document.querySelector('#cloud').dataset.coverage14==='alpha');
  await page.screenshot({path:'checks/qa12/scan97-'+t+'.jpg',quality:92});
  await page.click('#inspect14');await page.waitForSelector('#orb14[open]');
  a.equal(await page.inputValue('#type14'),'edges');
  const label=await page.innerText('#orbId14'),D={},state=()=>page.evaluate(()=>['seed','count','className'].map(id=>document.getElementById(id).textContent));
  await page.waitForFunction(()=>/预测|未确定|不可用/.test(document.getElementById('className').textContent));
  const initial=await state();
  for(const type of ['edges','rgb','kernel']){
    await page.selectOption('#type14',type);
    for(const order of [3,2,1,0]){
       await page.selectOption('#order14',String(order));
       const d=await digest();a(d[1]>50);D[type+order]=d;
       a.equal((await page.textContent('#terms14')).split('\n').length,(order+1)**2);
       if(t==='sam2'&&type!=='edges'&&order===3)await page.locator('#orb14').screenshot({path:'checks/surface14_'+type+'.png'});
       if(type==='edges'&&order===3){
        if(t==='sam2')await page.locator('#orb14').screenshot({path:'checks/surface14.png'});
        await page.locator('#surface14').press('ArrowUp');a.notEqual((await digest())[0],d[0]);
        await page.click('#reset14');a.equal((await digest())[0],d[0])
       }
    }
  }
  await page.keyboard.press('Escape');await page.waitForFunction(()=>!document.getElementById('orb14').open);
  a.deepEqual(await state(),initial);
  rows.push({t,label,D,initial});console.log(t,label,initial)
 }
 await page.setViewportSize({width:375,height:740});
 await page.click('#inspect14');await frame();a(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth&&document.querySelector('#orb14').scrollWidth<=innerWidth));
 a.equal(errors.length,0);fs.writeFileSync('metrics/surface14.json',JSON.stringify({rows,errors},null,1))
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
