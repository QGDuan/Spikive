// Known two-object analytic test. Packed floats follow the original 3DGS xyz / SH / log-scale / quaternion schema.
const {chromium}=require(process.env.PLAYWRIGHT||'playwright');
const root=require('path').resolve(__dirname,'..'),fs=require('fs'),assert=require('assert');
function make(vertices,count){
 const props=['x','y','z','f_dc_0','f_dc_1','f_dc_2','opacity','scale_0','scale_1','scale_2','rot_0','rot_1','rot_2','rot_3'];
 const head=['ply','format binary_little_endian 1.0','element vertex '+count,...props.map(n=>'property float '+n),'end_header',''].join('\n');
 return Buffer.concat([Buffer.from(head),Buffer.from(new Float32Array(vertices).buffer)])
}
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.CHROME||'/usr/bin/google-chrome',args:['--disable-gpu']});
 let p=await browser.newPage({viewport:{width:1490,height:960}}),errors=[];p.on('pageerror',e=>errors.push(e.message));
 let xyz=[];
 for(let side of [-1,1])for(let i=0;i<20;i++)for(let j=0;j<20;j++)for(let k=0;k<3;k++){
   xyz.push(side+(i-9.5)*.05,(j-9.5)*.05,k*.065,side*1.45,-.6,-side*1.4,4,-3.4,-3.3,-3.1,1,0,0,0)
 }
 try{
  await p.goto('file://'+root+'/GSN-PLY.html');await p.waitForFunction(()=>!!ans);
  await p.setInputFiles('#dropFile',{name:'3dgs.ply',mimeType:'application/octet-stream',buffer:make(xyz,2400)});
  await p.waitForFunction(()=>!importing&&d.N===2400&&!!d.third);
  console.log(await p.innerText('#fileInfo'));
  const position=await p.evaluate(()=>{
    const box=canvas.getBoundingClientRect(),id=cloud.hit.findIndex(i=>i>=0&&i<1200);
    return [box.x+(id%canvas.width+.5)*box.width/canvas.width,box.y+(Math.floor(id/canvas.width)+.5)*box.height/canvas.height]
  });
  await p.mouse.click(...position);await p.waitForFunction(()=>!!ans);
  console.log('3D click',await p.evaluate(()=>[seed,ans.mode,ans.ids.length]));
  assert(await p.evaluate(()=>ans.ids.length===1200&&ans.ids.every(i=>i<1200)));
  await p.locator('#cams button').nth(1).click();await p.click('#solo');
  assert(await p.evaluate(()=>ans.ids.length===1200&&ans.ids.every(i=>i<1200)));
  let dl=p.waitForEvent('download');await p.click('#preserve');
  const raw=fs.readFileSync(await (await dl).path());
  assert(raw.equals(make(xyz.slice(0,1200*14),1200)));
  assert(!errors.length);console.log('PASS · one isolated cloud, all 1,200 attributes byte-identical, unchanged IDs across views')
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
