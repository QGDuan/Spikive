'use strict';
// A trainable, delayed pooling event. No per-prompt cached 3D outputs.
const fs=require('node:fs'),assert=require('node:assert/strict');
const base=require('./base21.cjs'),sha=base.sha,K=2048;
const read=(dir,key,T)=>{const b=fs.readFileSync(dir+'/'+key);return new T(b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength))};
function prepare(dir,m,f){
  const n=m.n,c=read(dir,'groupspread.codes',Uint16Array),p=read(dir,'groupspread.W',Uint8Array),C=read(dir,'support21',Uint8Array);
  const adj=read(dir,m.adjfile||'adj',Uint32Array);
  assert.equal(sha(adj),m.adj);assert.equal(sha(c),m.packs.groupspread.codes);assert.equal(sha(p),m.packs.groupspread.gain);
  assert.equal(sha(C),m.fit21.support_sha);assert.equal(m.feature,m.fit21.feature);
  const mass=new Uint32Array(K),center=new Float64Array(K*32),area=new Float64Array(K),dist=new Float64Array(K),rank=new Float64Array(K);
  const rev=new Uint8Array(K*K),ptr=new Uint32Array(K+1),index=new Uint32Array(n);
  for(let j=0;j<n;j++)if(c[j]){
    const g=c[j];mass[g]++;for(let l=0;l<32;l++)center[g*32+l]+=f[j*32+l];
  }
  for(let i=1;i<K;i++){
    ptr[i+1]=ptr[i]+mass[i];
    let norm=0;for(let l=0;l<32;l++)norm+=center[i*32+l]**2;
    norm=Math.max(1e-12,Math.sqrt(norm));
    for(let l=0;l<32;l++)center[i*32+l]/=norm;
    let sum=0,sq=0;
    for(let g=1;g<K;g++){const v=p[i*K+g];rev[g*K+i]=v;sum+=v*mass[g];sq+=v*v*mass[g]}
    area[i]=sum/255;dist[i]=sq/65025;
  }
  const curr=ptr.slice();
  for(let j=0;j<n;j++)if(c[j])index[curr[c[j]]++]=j;
  let count=0;for(const g of Array.from({length:K-1},(_,i)=>i+1).sort((i,j)=>dist[i]-dist[j])){
    rank[g]=2*(count+.5*mass[g])/ptr[K]-1;count+=mass[g]
  }
  const xyz=read(dir,'xyz',Float32Array);assert.equal(sha(xyz),m.xyz);
  const mean=new Float64Array(K*3),var21=new Float64Array(K);
  for(let i=0;i<n;i++)for(let k=0;k<3;k++)mean[3*c[i]+k]+=xyz[3*i+k];
  for(let g=1;g<K;g++)if(mass[g])for(let k=0;k<3;k++)mean[3*g+k]/=mass[g];
  for(let i=0;i<n;i++)if(c[i])for(let k=0;k<3;k++)var21[c[i]]+=(mean[3*c[i]+k]-xyz[3*i+k])**2;
  for(let g=1;g<K;g++)if(mass[g])var21[g]/=mass[g];
  return {xyz,mean,var21,adj,c,p,C,area,rank,mass,ptr,index,rev,center,dist};
}
function attach(u,packed,model,option,m,dir){
  const net=u.net,predict=net.predict,contact=net.contact,n=m.n,f=net.d.dictionary;
  const {xyz,mean,var21,adj,c,p,C,area,rank,mass,ptr,index,rev,center,dist}=packed;
  const {params:b,threshold,release}=model;
  const tm=new Uint8Array(n),add=new Int32Array(n);
  const counts=new Float64Array(9*K),[a,start,late,traffic,v1,v2,v3,v4,v5]=Array.from({length:9},(_,i)=>counts.subarray(i*K,i*K+K));
  let seen;const spatial=b.length===30;
  net.contact=seed=>seed<0?new Uint8Array(Math.ceil(n/8)):seen;
  net.predict=function(seed){
    const orig=predict(seed);
    if(seed<0)return orig;
    const begin=performance.now(),e=orig.events;
    seen=contact(seed);
    if(!c[seed])return orig;
    const code=c[seed],ids=orig.ids,ncore=1+e.same+e.cross,n1=Math.max(0,Math.min(ncore,orig.waves[1]||1)-1),n2=ncore-1-n1;
    tm.fill(0);counts.fill(0);
    for(let i=0;i<ids.length;i++){
      const j=ids[i],g=c[j];
      if(i>=ncore){tm[j]=4;continue}
      a[g]++;
      if(!i)tm[j]=1;
      else if(i<=n1){tm[j]=2;start[g]++}
      else{tm[j]=3;late[g]++}
    }
    for(let i=0;i<seen.length;i++){
      let v=seen[i];while(v){const bit=31-Math.clz32(v);traffic[c[8*i+7-bit]]++;v^=1<<bit}
    }
    for(let g=1;g<K;g++)if(a[g]){
      const t0=g*K,one=start[g],two=late[g],whole=a[g];
      for(let j=1;j<K;j++){
        const val=p[t0+j];v1[j]+=one*val;v2[j]+=two*val;v3[j]+=whole*val;v4[j]+=whole*rev[t0+j];v5[j]+=whole*C[t0+j];
      }
    }
    const rank0=rank[code],size=area[code],comp=2*ncore/Math.max(1,ncore+size)-1,disp=1-dist[code]/Math.max(1,size);
    let mx=0,my=0,mz=0,scale=0;
    if(spatial){
      for(let i=0;i<ncore;i++){const j=3*ids[i];mx+=xyz[j];my+=xyz[j+1];mz+=xyz[j+2]}
      mx/=ncore;my/=ncore;mz/=ncore;
      for(let i=0;i<ncore;i++){const j=3*ids[i];scale+=(xyz[j]-mx)**2+(xyz[j+1]-my)**2+(xyz[j+2]-mz)**2}
      scale/=ncore;
      for(let k=0;k<12;k++){
        const j=3*adj[seed*12+k];for(let l=0;l<3;l++)scale+=(xyz[j+l]-xyz[3*seed+l])**2/12;
      }
      scale=Math.max(1e-20,scale);
    }
    const initial=e.touched,initialStopped=e.stop;
    let fired=0,sent=0,newborn=0,groups=0,reopened=0,priorWait=0;
    const cut=option.includes('bayes')?0:threshold,ready=option.includes('strict')?cut:release;
    const sample=m.dump21?new Float32Array(K*(spatial?23:21)):null;
    for(let g=1;g<K;g++)if(mass[g]){
      const j0=code*K+g;
      const w=p[j0]/255,r=rev[j0]/255,cam=C[j0]/255,revcam=C[g*K+code]/255;
      let cos=0;
      for(let k=0;k<32;k++)cos+=f[seed*32+k]*center[g*32+k];
      const front=v1[g]/(255*Math.max(1,n1)),delayed=v2[g]/(255*Math.max(1,n2)),
          flow=v3[g]/(255*ncore),back=v4[g]/(255*Math.max(1,area[g])),echo=v5[g]/(255*ncore);
      const state=[1,rank0,rank[g],comp,disp,cos,w,r,Math.sqrt(w*r),cam,Math.sqrt(cam*revcam),front,delayed,flow,back,Math.sqrt(flow*back),a[g]/mass[g],traffic[g]/mass[g],echo,rank0*w,rank0*flow];
      const l=3*g;
      const radial=spatial?((mean[l]-mx)**2+(mean[l+1]-my)**2+(mean[l+2]-mz)**2+var21[g])/scale:0;
      const logR=Math.log1p(radial),basis=1/(1+radial);
      if(sample)sample.set(spatial?[...state,logR,basis]:state,g*(spatial?23:21));
      let z=0;for(let l=0;l<21;l++)z+=b[l]*state[l];
      if(spatial)z+=b[26]*logR+b[27]*basis;
      if(z<ready)continue;
      groups++;
      for(let q=ptr[g];q<ptr[g+1];q++){
        const j=index[q];if(tm[j])continue;
        const k=j>>>3,flag=128>>>(j&7),old=!!(seen[k]&flag);
        if((option.includes('visited')&&!old)||(option.includes('novel')&&old))continue;
        sent++;
        if(!old){seen[k]|=flag;e.touched++}
        let near=0,first=0,dot=0;
        for(let l=0;l<12;l++){
          const tick=tm[adj[12*j+l]];
          if(tick>0&&tick<4)near++;
          if(tick===2)first++;
        }
        for(let l=0;l<32;l++)dot+=f[32*seed+l]*f[32*j+l];
        let v=z+b[21]*(dot-cos)+b[22]*near/12+b[23]*first/12+(old?b[24]:0);
        if(spatial){
          const t=3*j,rad=((xyz[t]-mx)**2+(xyz[t+1]-my)**2+(xyz[t+2]-mz)**2)/scale;
          v+=b[28]*(Math.log1p(rad)-logR)+b[29]*(1/(1+rad)-basis);
        }
        if(v>=cut){
          add[fired++]=j;
          if(!old)newborn++;
          else if(net.closed21(j))reopened++;
          else priorWait++;
        }
      }
    }
    if(sample)fs.writeFileSync(dir+'/x21',Buffer.from(sample.buffer));
    e.baseTouched=initial;e.baseStop=initialStopped;e.groups21=groups;e.sent21=sent;
    e.added21=fired;e.new21=e.touched-initial;e.newFire21=newborn;e.reopened21=reopened;e.oldWait21=priorWait;
    e.stop+=e.new21-newborn-reopened;e.wait-=priorWait;
    e.events+=sent;e.cross+=fired;
    assert(e.stop>=0&&e.wait>=0);
    orig.blocked+=e.new21-newborn-reopened;
    if(fired){
      const all=new Int32Array(ids.length+fired);
      all.set(ids.subarray(0,ncore));all.set(add.subarray(0,fired),ncore);all.set(ids.subarray(ncore),ncore+fired);
      const waves=orig.waves.filter(k=>k<=ncore);waves.push(ncore+fired);if(e.terminal)waves.push(all.length);
      orig.ids=all;orig.waves=waves;
    }
    orig.propagateMs+=performance.now()-begin;
    return orig
  }
}
function field(dir){
  const {m,make}=base.field(dir);
  let shared=null;
  return {m,make(method){
    const [prior,extension]=method.split('+relay21+'),u=make(prior);
    if(!extension)return u;
    const [arm,option='']=extension.split('+');
    if(!shared)shared=prepare(dir,m,u.net.d.dictionary);
    attach(u,shared,m.fit21.fits[arm],option,m,dir);
    return u;
  }}
}
module.exports={field,sha};

if(require.main===module){
 const dir=process.argv[2],{make,m}=field(dir);
 for(const [tag,method]of Object.entries(m.methods)){
    const {net,predict,contact,unit,validate}=make(method);const hits=m.contacts?.includes(tag)?fs.openSync(dir+'/'+tag+'.touch','w'):null;
    const rec=[],fd=fs.openSync(dir+'/'+tag+'.bin','w');
    for(const row of m.warm||[])predict(row.seed);
    for(const {seed}of m.rows){
       const cpu=process.cpuUsage(),start=performance.now();
       const out=predict(seed);
       const ms=performance.now()-start,delta=process.cpuUsage(cpu),e=out.events||{};
       if(seed>=0){
          assert.equal(out.ids[0],seed);assert.equal(out.waves.at(-1),out.ids.length);
          assert.equal(1+e.same+e.cross+e.terminal+e.aliases,out.ids.length);
          assert.equal(e.touched,e.same+e.cross+e.terminal+e.stop+e.wait)
       }else assert.equal(out.ids.length,0);
       if(hits!==null)fs.writeFileSync(hits,contact(seed));
       const bytes=Buffer.from(out.ids.buffer,out.ids.byteOffset,out.ids.byteLength);
       fs.writeFileSync(fd,bytes);
       rec.push({seed,ends:m.interactive?out.waves:undefined,N:out.ids.length,ms,cpu_ms:(delta.user+delta.system)/1000,waves:out.waves.length,blocked:out.blocked,anchor_ms:out.anchorMs,pulse_ms:out.propagateMs,...e,sha:sha(bytes)})
    }
    fs.closeSync(fd);if(hits!==null)fs.closeSync(hits);validate();
    fs.writeFileSync(dir+'/'+tag+'.json',JSON.stringify({rec,unit,stats:net.stats,method}))
 }
}
