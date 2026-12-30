'use strict';
// Paired screenshots from the final settled 3D canvas. The camera, model,
// seed, order, selection, base frame and strongest ID buffer must agree.
const path=require('node:path'),fs=require('node:fs'),http=require('node:http'),os=require('node:os'),assert=require('node:assert/strict');
const {chromium}=require('playwright');
const port=18839,base=path.join(__dirname,'../../gsn-v13/ray'),candidate=process.env.R+'/continuous';
const mime={'.html':'text/html','.css':'text/css','.bin':'application/octet-stream','.js':'text/javascript','.json':'application/json'};
async function capture14(){
 const digest=async b=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',b)),x=>x.toString(16).padStart(2,'0')).join('');
 const w=cloud.width,h=cloud.height,mode=cloud.dataset.coverage14||'dominant',probe=selected;
 const a=mode==='alpha'?visibleCache14.get(cacheKey+'|'+selection12).mask:null;
 let old=0,current=0,grown=0,pruned=0;
 for(let j=0;j<idbuf.length;j++){
  const before=idbuf[j]>=0&&order[idbuf[j]]>0,after=a?a[j]>=.5:before;
  if(before)old++;
  if(after)current++;
  if(before&&!after)pruned++;
  if(after&&!before)grown++
 }
 return {same:{scene:scene(),teacher:teacher(),view:view(),seed:result.seed,click:probe,selected:result.ids.length,shape:[w,h],pose:[pitch,yaw,zoom,panX,panY,frame],step:lastWave(),classid:semanticClass,hashSelection:await digest(result.ids),hashRaster:await digest(raster),hashHits:await digest(idbuf)},old,current,grown,pruned,mode,image:cloud.toDataURL('image/png')}
}
let root;
const server=http.createServer((req,res)=>{
 try{
 const url=new URL(req.url,'http://127.0.0.1').pathname.slice(1)||'index.html';
 assert(!url.includes('..')&&!url.startsWith('/'));const file=path.join(root,url);
 const data=url==='play12.js'?Buffer.from(fs.readFileSync(file,'utf8').replace('const $=id=>document.getElementById(id);','const $=id=>document.getElementById(id);window.capture14='+capture14.toString()+';')):null;
 res.writeHead(200,{'Content-Type':mime[path.extname(url)],'Content-Length':data?.length??fs.statSync(file).size});
 if(data)res.end(data);else fs.createReadStream(file).pipe(res)
 }catch(e){res.writeHead(404);res.end()}
});
async function capture(b,scene,teacher,idx,after){
 root=after?candidate:base;
 const p=await b.newPage({viewport:{width:1280,height:800},reducedMotion:'reduce'});
 const errors=[];
 p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});
 await p.goto('http://127.0.0.1:'+port+'/?scene='+scene+'&teacher='+teacher+'&idx='+idx);
 await p.waitForFunction(after=>{
  const $=k=>document.getElementById(k);
  return $('state').dataset.kind==='ready'&&$('cloud').dataset.render==='full'&&!$('save').disabled&&
   $('wave').value===$('wave').max&&!document.querySelector('[data-wave-layer]')&&/预测|未确定/.test($('className').innerText)&&(!after||$('cloud').dataset.coverage14==='alpha')
 },after,{timeout:8000});
 await p.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r))));
 const result=await p.evaluate(()=>window.capture14());
 assert.deepEqual(errors,[]);
 await p.close();return result
}
const fmt=n=>n.toLocaleString('en-US');
const msec={sam1:'SAM1',sam2:'SAM2.1'};
async function sheet(b,rows,file,full){
 const p=await b.newPage({viewport:{width:full?2000:1544,height:900}});
 const col=full?952:724,ch=full?630:398;
 const styles=`
 *{box-sizing:border-box}body{margin:0;background:#0c1115;color:#edf6f5;font-family:"Noto Sans CJK SC",sans-serif;font-size:19px}
 main{padding:28px 36px 30px;display:grid;gap:20px}header{display:flex;align-items:center;justify-content:space-between}
 h1{font-size:30px;letter-spacing:.2px;margin:0;font-weight:650}small{font-size:18px;color:#a8c1c6}
 .cols{display:grid;grid-template-columns:1fr 1fr;gap:24px}.h{line-height:34px}
 em{font:700 16px monospace;color:#ffbc4e;margin-right:14px;vertical-align:1px}b{color:#88ebc7}b em{color:#88ebc7}
 section{border-top:1px solid #33444d;padding-top:15px;display:grid;gap:14px}
 .label{font-weight:550;letter-spacing:.3px}span{font:500 18px monospace;color:#94afb8}
 article{position:relative;width:${col}px;height:${ch}px;overflow:hidden;background:radial-gradient(ellipse at 52% 42%,#1a282f 0%,#101a1f 63%,#0c1418)}
 article img{position:absolute;display:block;max-width:none}
 footer{line-height:1.55;font-size:17px;color:#9fb9bf}
 `;
 const render=({left,right,title,offset})=>{
  const {same:s,old,current,grown,pruned}=right;
  const one=(x)=>`<article><img style="left:-${full?0:offset[0]}px;top:-${full?0:offset[1]}px" width="${s.shape[0]}" height="${s.shape[1]}" src="${x.image}"></article>`;
  return `<section><header><div class="label">${s.scene}　·　${msec[s.teacher]}　·　${title}</div>
    <small>相机 ${s.view}　 ·　点选 (${s.click.x}, ${s.click.y})　 ·　种子 ${s.seed}　 ·　${fmt(s.selected)} 个高斯</small></header>
    <div class="cols">${one(left)}${one(right)}</div>
    <header><small>最强贡献者属于选区的像素　${fmt(old)}</small>
    <small>累计可见质量 ≥ 0.5 的像素　${fmt(current)}　　<span>+${fmt(grown)}　−${fmt(pruned)}</span></small></header></section>`
 };
 await p.setContent(`<!doctype html><meta charset="utf-8"><style>${styles}</style><main>
 <header><h1>同一组三维高斯的两种显色</h1><small>GSN　 /　 V13 冻结选区　 /　 静止末拍</small></header>
 <div class="cols h"><div><em>01</em>单高斯判定　·　按贡献最大的高斯着色</div><b><em>02</em>可见质量　·　按选中高斯的累计贡献连续着色</b></div>
 ${rows.map(render).join('')}<footer>两侧使用完全相同的相机、倍率、点选位置、三维选区与底图。蓝点表示种子投影。<br>
 ${full?'原始视口':'两侧同位置原始像素裁切'}，像素数按完整的 952 × 630 视口统计。增减仅表示显色范围变化，不能据此推断分割精度。</footer></main>`);
 await p.evaluate(()=>Promise.all([document.fonts.ready,...Array.from(document.images,x=>x.decode())]));
 await p.locator('main').screenshot({path:'metrics/'+file+'.png'});
 await p.close()
}
(async()=>{
 await new Promise(resolve=>server.listen(port,'127.0.0.1',resolve));
 let b;
 try{
 b=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--no-first-run','--disable-gpu']});
 const rows=[];
 for(const [scene,teacher,idx,title,offset] of [['scan97','sam1',0,'上罐',[172,113]],['scan97','sam2',0,'上罐',[172,113]],['bonsai','sam2',4,'盆景花盆',[195,164]]]){
  const left=await capture(b,scene,teacher,idx,false),right=await capture(b,scene,teacher,idx,true);
  assert.deepEqual(left.same,right.same);assert.equal(left.old,right.old);assert.deepEqual(left.same.shape,[952,630]);
  assert.equal(left.mode,'dominant');assert.equal(right.mode,'alpha');
  const row={left,right,title,offset};rows.push(row);
  console.log(scene,teacher,right.same.selected,right.old,right.current,right.grown,right.pruned);
  await sheet(b,[row],'visible_'+scene+'_'+teacher,true)
 }
 fs.writeFileSync('metrics/visible.json',JSON.stringify(rows, (k,v)=>k==='image'?undefined:v,1));
 await sheet(b,rows,'visible14',false);
 console.log('PASS',rows.length)
 }finally{await b?.close();server.closeAllConnections();server.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
