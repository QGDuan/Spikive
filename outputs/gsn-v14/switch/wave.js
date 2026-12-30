// Compositing layers only. The final selection, strongest-hit IDs, camera image,
// source appearance and decoder never receive a preview colour or a partial result.
let animation14=null,mark14=null;
function clearFront14(){
 if(!mark14)return;
 for(const layer of mark14.layers)layer.el.remove();
 mark14=null
}
function finish14(){
 const job=animation14;animation14=null;
 if(job){
  cancelAnimationFrame(job.request);
  if(result===job.data){
   $('wave').value=String(lastWave());
   label14(lastWave())
  }
 }
 clearFront14()
}
function label14(t){
 const label=$('wave-count');
 label.textContent='第 '+t+' / '+lastWave()+' 拍';
 $('wave').setAttribute('aria-valuetext',label.textContent)
}
function layer14(target,map,background,ranks,length){
 const w=target.width,h=target.height;
 if(!map||map.length!==w*h||background?.length!==4*w*h)return null;
 const inPhoto=target===pic,el=document.createElement('canvas');
 el.width=w;el.height=h;el.setAttribute('aria-hidden','true');
 el.dataset.waveLayer=inPhoto?'photo':'cloud';
 const z=inPhoto?px.z:1;
 el.style.cssText='position:absolute;pointer-events:none;left:'+(inPhoto?-100*px.x*z/w:0)+'%;top:'+(inPhoto?-100*px.y*z/h:0)+'%;width:'+100*z+'%;height:'+100*z+'%;';
 const g=el.getContext('2d'),buf=g.createImageData(w,h),a=buf.data;
 // Bucket visible pixels by the actual first firing time, in one pass.
 const head=new Int32Array(length).fill(-1),next=new Int32Array(map.length);
 const shade=inPhoto?1:.46;
 let x0=w,y0=h,x1=-1,y1=-1;
 for(let i=0;i<map.length;i++){
  const id=map[i];if(id<0)continue;
  const j=order[id];if(!j)continue;
  const beat=ranks[j],p=4*i;
  next[i]=head[beat];head[beat]=i;
  const x=i%w,y=(i/w)|0;
  if(x<x0)x0=x;if(x>x1)x1=x;if(y<y0)y0=y;if(y>y1)y1=y;
  a[p]=background[p]*shade;a[p+1]=background[p+1]*shade;a[p+2]=background[p+2]*shade;a[p+3]=255
 }
 if(x1<0)return null;
 target.after(el);
 function tint(t,newest){
  for(let i=head[t];i>=0;i=next[i]){
   const p=4*i;
   if(newest){a[p]=255;a[p+1]=188;a[p+2]=78}
   else{a[p]=3+.32*background[p];a[p+1]=139+.48*background[p+1];a[p+2]=102+.49*background[p+2]}
  }
 }
 let prior=-1;
 function step(t){
  if(t===prior)return;
  if(t<prior)throw Error('wave order');
  for(let q=Math.max(0,prior);q<t;q++)tint(q,false);
  tint(t,true);prior=t;
  el.dataset.beat=String(t);
  g.putImageData(buf,0,0,x0,y0,x1-x0+1,y1-y0+1)
 }
 return {el,step}
}
function front14(t){
 if(!result||t>=lastWave()||cloud.dataset.render!=='full'){clearFront14();return}
 const key=[viewKey12(),cacheKey,px.x,px.y,px.z,$('overlay').checked,!!photo].join('#');
 if(!mark14||key!==mark14.key||mark14.result!==result||t<mark14.step){
  clearFront14();
  const {waves,ids}=result;
  const ranks=new Uint32Array(ids.length+1);
  for(let j=0;j<waves.length;j++)ranks.fill(j,(waves[j-1]||0)+1,waves[j]+1);
  const layers=[layer14(cloud,idbuf,raster,ranks,waves.length)];
  if(photo&&initPhoto===photo&&$('overlay').checked)layers.push(layer14(pic,picks?.[view()],photoFrame.data,ranks,waves.length));
  mark14={key,result,layers:layers.filter(Boolean),step:-1}
 }
 mark14.step=t;
 for(const layer of mark14.layers)layer.step(t)
}
function pulse14(data){
 if(data.waves.length<2||matchMedia('(prefers-reduced-motion: reduce)').matches)return;
 const job={epoch,data,pose:viewKey12(),start:0,request:0};animation14=job;
 const n=data.waves.length;
 function go(now){
  if(animation14!==job)return;
  if(result!==data||job.epoch!==epoch||job.pose!==viewKey12()||orbiting)return finish14();
  if(cloud.dataset.render==='full'){
   if(!job.start)job.start=now;
   const t=Math.min(n-1,Math.floor(Math.max(0,now-job.start)*n/1400));
   if(t>=n-1)return finish14();
   if(t!==job.step){
    job.step=t;$('wave').value=String(t);label14(t);front14(t)
   }
  }
  job.request=requestAnimationFrame(go)
 }
 job.request=requestAnimationFrame(go)
}
