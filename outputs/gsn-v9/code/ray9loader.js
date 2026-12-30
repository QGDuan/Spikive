// Exact expansion of the shared compressed adjacency. All public IDs are in the source PLY order.
function expand(n,d) {
 const a=d.order,rev=new Uint32Array(n);
 for(let i=0;i<n;i++)rev[a[i]]=i;
 function reorder(row) {
   const copy=row.slice();
   for(let i=0;i<n;i++)row[a[i]]=copy[i];
 }
 reorder(d.window);
 const b=d.tokens,tok=new DataView(b.buffer);let pos=8;
 const t=new Uint8Array(2*n);
 for(let v=0;v<15;v++){
   reorder(d.surface.subarray(v*n,(v+1)*n));
   const rows=tok.getUint32(pos,true),cols=tok.getUint32(pos+4,true),stride=tok.getUint32(pos+8,true)+2;
   pos+=12+cols+stride*rows;
   t.set(b.subarray(pos,pos+2*n));
   for(let j=0;j<n;j++){const p=pos+2*a[j];b[p]=t[j];b[p+1]=t[n+j]}
   pos+=2*n;reorder(b.subarray(pos,pos+n));pos+=n;
 }
 check(pos===b.length);
 const xyz=new Float32Array(n*3),rgb=new Uint8Array(n*3);
 for(let i=0;i<n;i++)for(let u=0;u<3;u++){
   const j=3*(i>>7)+u;
   xyz[3*a[i]+u]=d.xyz0[j]+d.xyz[3*i+u]*d.xyz1[j];
   rgb[3*a[i]+u]=d.rgb[u*n+i];
 }
 d.xyz=xyz;d.rgb=rgb;
 const lt=new Uint32Array(d.localLink.length),lw=new Uint16Array(d.localLink.length);
 let r=0,l=0,ex=0,wx=0;
 for(let i=0;i<n;i++){
   const start=r;
   for(let k=0;k<d.relayDegree[i];k++,r++){
     const code=d.relayTo[r],delta=(code>>>1)^-(code&1);
     d.relayTo[r]=a[rev[i]+delta];
   }
   for(let k=0;k<d.localDegree[i];k++,l++){
     const key=d.localLink[l],p=start+(key&127);
     lt[l]=key===255?d.extra[ex++]:d.relayTo[p];
     lw[l]=key&128?d.localWeight[wx++]:d.relayWeight[p];
   }
 }
 check(wx===d.localWeight.length&&ex===d.extra.length&&r===d.relayTo.length);
 d.localTo=lt;d.localWeight=lw;
 for(const k of ['localLink','extra','xyz0','xyz1','relayDegree','localDegree'])if(!k.endsWith('Degree'))delete d[k];
 return d
}
function halfword(h){
 const exponent=(h>>10)&31;
 return ((h&32768)?-1:1)*(exponent?(1024+(h&1023))*2**(exponent-25):(h&1023)*2**(-24))
}
function bindTeacher(net,name,v,ref,params){
 const d=net.d,n=net.n;
 if(!net.origin){
   net.origin={};
   for(const c of net.cameras)net.origin[c.view]=d['pick'+c.view];
 }
 for(const c of net.cameras){
   const k='pick'+c.view,x=net.origin[c.view];
   if(name==='live')d[k]=x;
   else{
    const dest=d[k]=new Int32Array(x.length),base=ref[k],delta=v[k];
    check(base.length===x.length&&(!delta||delta.length===x.length));
    for(let j=0;j<x.length;j++)dest[j]=x[j]^base[j]^(delta?delta[j]:0);
   }
 }
 d.stats=v.stats;net.teacher=name;
 if(name==='live'){
   net.params=params;
   d.features=v.features;d.dictionary=v.dictionary;d.sums=v.sums;
   return
 }
 const neutral=new Float32Array(321);neutral.fill(1,16,32);
 net.params={selector:v.selector,cascade:v.cascade,relax:v.relax,neutral,...params};
 const levels=v.codes.length/n,book=Float32Array.from(v.books,halfword);
 check(Number.isInteger(levels)&&levels>0&&book.length===levels*256*32);
 const f=d.dictionary=new Float32Array(n*32),ids=d.features=new Uint32Array(n);
 for(let i=0;i<n;i++){
   const j=d.order[i],dst=j*32;ids[j]=j;
   for(let m=0;m<levels;m++){
     const p=32*(256*m+v.codes[m*n+i]);
     for(let k=0;k<32;k++)f[dst+k]+=book[p+k];
   }
   let l=0;for(let k=0;k<32;k++)l+=f[dst+k]**2;
   if(l>0){l=1/Math.sqrt(l);for(let k=0;k<32;k++)f[dst+k]*=l}
 }
 // Recompute camera prototypes in original vertex order from the selected frozen teacher.
 const b=d.tokens;
 const sums=d.sums=new Float32Array(d.mass.length*32);
 for(const camera of net.v){
   const {rows,node,c,dict,stride,offset,cols}=camera;
   const tmp=new Float32Array(rows*32),vis=new Uint8Array(rows);
   for(let i=0;i<n;i++)if(b[c+i]){
     const row=word(b,node+2*i),w=F(b[c+i]/255);
     vis[row]=1;
     for(let j=0;j<32;j++)tmp[32*row+j]+=F(w*f[32*i+j]);
   }
   for(let i=0;i<rows;i++)if(vis[i]){
     const start=dict+i*stride;
     for(let u=0;u<stride-2;u++){
       let mask=b[start+2+u];
       while(mask){
         const bit=31-Math.clz32(mask),key=8*u+8-bit;mask^=1<<bit;
         if(key>=cols)continue;
         const dest=32*(offset+key);
         for(let j=0;j<32;j++)sums[dest+j]+=tmp[32*i+j];
       }
     }
   }
 }
}
if(typeof module!=='undefined'&&module.exports)module.exports={Pulses,decodeArrays,bindTeacher,expand};
else {
 let net,progress;
 async function request(path){const r=await fetch(path);check(r.ok,'无法读取 '+path);return r}
 async function readZip(parts,total,sha,format='deflate'){
   const blocks=await Promise.all(parts.map(async path=>{
    const ar=await(await request(path)).arrayBuffer();
    progress+=ar.byteLength;
    self.postMessage({type:'progress',done:progress});return ar
   }));
   const zip=new Blob(blocks);
   check(zip.size===total,'下载不完整');
   if(self.crypto?.subtle&&sha){
    const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',await zip.arrayBuffer()))).map(x=>x.toString(16).padStart(2,'0')).join('');
    check(hash===sha,'校验失败，请刷新重试');
   }
   check(typeof DecompressionStream==='function','请升级到支持 DecompressionStream 的浏览器');
   const result=await new Response(zip.stream().pipeThrough(new DecompressionStream(format))).arrayBuffer();
   return new Uint8Array(result);
 }
 async function load(tag){
   const meta=await(await request('data9/'+tag+'.json')).json();
   check(meta.n>0&&meta.n<1048576&&meta.raw<256e6&&meta.parts.every(p=>/^[a-z0-9-]+\.bin$/.test(p)));
   const data=await readZip(meta.parts.map(p=>'data9/'+p),meta.packed,meta.sha);
   check(data.length===meta.raw);
   return {n:meta.n,d:decodeArrays(meta,data)}
 }
 async function setup(sc,teacher,first){
  progress=0;
  check(/^[a-z0-9]+$/.test(sc)&&['sam1','sam2','dinov3','radio','live'].includes(teacher));
  if(first){
   const cameras=(await(await request('cameras9.json')).json())[sc];
   const [g,shape]=await Promise.all([load(sc),load(sc+'-shape')]);
   const d=expand(g.n,g.d);
   net=new Pulses(g.n,d,cameras);net.scene=sc;
   const tangent=new Float32Array(6*g.n),opacity=new Uint8Array(g.n);
   const {axes,size,range}=shape.d;
   for(let j=0;j<g.n;j++){
    const i=d.order[j],k=6*i,code=axes[j];
    const az=(code&255)*Math.PI/128,theta=(code>>>8&63)*Math.PI/126,turn=(code>>>14&63)*Math.PI/64;
    const r=Math.exp(range[0]+size[j]*range[1]),q=r*Math.exp(-(code>>>20&63)*range[2]);
    const cp=Math.cos(az),sp=Math.sin(az),ct=Math.cos(theta),st=Math.sin(theta),c=Math.cos(turn),s=Math.sin(turn);
    tangent[k]=r*(-c*sp-s*cp*ct);tangent[k+1]=r*(c*cp-s*sp*ct);tangent[k+2]=r*s*st;
    tangent[k+3]=q*(s*sp-c*cp*ct);tangent[k+4]=q*(-s*cp-c*sp*ct);tangent[k+5]=q*c*st;
    opacity[i]=Math.round((code>>>26)*255/63)
   }
   const xyz=d.xyz,rgb=d.rgb;
   self.postMessage({type:'cloud',xyz,rgb,tangent,opacity},[xyz.buffer,rgb.buffer,tangent.buffer,opacity.buffer]);
  }
  check(net?.scene===sc);
  const params={};
  if(teacher==='live'){
   await Promise.all(['joint','boundary','surface','base','stop','selector','cascade'].map(async k=>{
    params[k]=new Float32Array(await(await request(k+'.bin')).arrayBuffer());
   }));
  }else{
   const hold=['room','lounge'].includes(sc)?'room_lounge':sc;
   params.general=new Float32Array(await(await request('heads/'+teacher+'-'+hold+'.bin')).arrayBuffer());
   params.stableGain=new Float32Array(await(await request('heads/'+teacher+'-'+hold+'-r.bin')).arrayBuffer());
   if(!net.ref)net.ref=(await load(sc+'-pick')).d;
  }
  const {d,n}=await load(sc+'-'+teacher);check(n===net.n);
  bindTeacher(net,teacher,d,net.ref,params);
  const picks={};
  for(const c of net.cameras)picks[c.view]=net.d['pick'+c.view].slice();
  self.postMessage({type:'loaded',n,teacher,picks},Object.values(picks).map(v=>v.buffer));
 }
 self.onmessage=async({data:q})=>{
  try{
   if(q.type==='load'||q.type==='teacher'){await setup(q.scene,q.teacher,q.type==='load');return}
   check(net&&q.type==='click'&&net.teacher===q.teacher,'请等候模型载入');
   let seed=q.seed;
   check(Number.isInteger(seed)&&seed>=-1&&seed<net.n);
   if(q.multi&&q.teacher==='live'){
    if(!net.rays){
     const sc=net.scene;
     const meta=(await(await request('rays/rays.json')).json())[sc];
     const b=await readZip(['rays/'+sc+'.bin'],meta.size,meta.sha);
     const count=net.cameras.reduce((s,c)=>s+c.size[0]*c.size[1],0);
     check(count*4===b.length);
     net.rays=decodeArrays({map:{data:[0,'<i4',count,1]}},b).data;
     if(meta.delta){let j=0;for(const c of net.cameras)for(const id of net.origin[c.view])net.rays[j++]^=id}
    }
    let k=0;for(const c of net.cameras){if(c.view===q.view){seed=net.rays[k+q.y*c.size[0]+q.x];break}k+=c.size[0]*c.size[1]}
   }
   const t=performance.now(),{ids,waves}=net.predict(seed,q.method);
   self.postMessage({type:'result',ms:performance.now()-t,ids,waves,seed,teacher:q.teacher},[ids.buffer])
  }catch(e){self.postMessage({type:'error',message:e.message})}
 }
}
