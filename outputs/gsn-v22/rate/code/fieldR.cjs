'use strict';
const fs=require('node:fs'),assert=require('node:assert/strict');
const prior=require('../../code/prior.cjs'),base=require('../../code/base22.cjs'),sha=base.sha,K=2048;
function attach22(u,packed,model,option,m,dir){
  const net=u.net,predict=net.predict,contact=net.contact,n=m.n,f=net.d.dictionary;
  const {xyz,mean,var21,adj,c,p,area,rank,mass,ptr,index,rev,center,dist}=packed;
  const {params:coeff,release}=model;
  const b=Float64Array.from(coeff),noInhibit=option.endsWith('noinhibit'),noRelay=option.endsWith('norelay'),noRevoke=option.endsWith('norevoke');
  assert.equal(b.length,41);
  if(noInhibit)for(const k of [23,24,25,33,38,40])b[k]=0;
  if(noRelay||option.endsWith('noexchange'))b[39]=0;
  if(option.endsWith('noexchange'))b[40]=0;
  assert.equal(b[9],0);assert.equal(b[10],0);assert.equal(b[18],0);
  if(m.collect22){net.q22=0;const rows=fs.readFileSync(dir+'/rows');net.rows22=new Int32Array(rows.buffer.slice(rows.byteOffset,rows.byteOffset+rows.length))}
  const tm=new Uint8Array(n),added=new Int32Array(n),silent=new Uint8Array(n);
  const ds=new Float64Array(22*K),[a,start,late,traffic,v1,v2,v3,v4,neg,away,backNeg,logR,basis,cosine,pot,up,dn,ep,en,ends]=Array.from({length:20},(_,i)=>ds.subarray(i*K,i*K+K));
  let seen;
  const marks=()=>new Uint8Array(Math.ceil(n/8));
  const relayed=marks(),revoked=marks(),inhibited=marks();
  net.raster22={relayed,revoked,inhibited};
  net.contact=seed=>seed<0?marks():seen;
  net.predict=function(seed){
    const orig=predict(seed);
    const begin=performance.now();
    relayed.fill(0);revoked.fill(0);inhibited.fill(0);
    if(seed<0)return orig;
    const e=orig.events;
    seen=contact(seed);
    if(!c[seed])return orig;
    const code=c[seed],ids=orig.ids,ncore=1+e.same+e.cross,n1=Math.max(0,Math.min(ncore,orig.waves[1]||1)-1),n2=ncore-1-n1;
    tm.fill(0);ds.fill(0);silent.fill(0);
    let mx=0,my=0,mz=0,scale=0,nneg=0;
    for(let i=0;i<ids.length;i++){
      const j=ids[i],g=c[j];
      if(i>=ncore){tm[j]=4;ends[g]++;continue}
      a[g]++;mx+=xyz[j*3];my+=xyz[j*3+1];mz+=xyz[j*3+2];
      if(!i)tm[j]=1;
      else if(i<=n1){tm[j]=2;start[g]++}
      else{tm[j]=3;late[g]++}
    }
    mx/=ncore;my/=ncore;mz/=ncore;
    for(let i=0;i<ncore;i++){
      const j=3*ids[i];scale+=(xyz[j]-mx)**2+(xyz[j+1]-my)**2+(xyz[j+2]-mz)**2;
    }
    scale/=ncore;
    for(let k=0;k<12;k++){
      const j=3*adj[seed*12+k];for(let l=0;l<3;l++)scale+=(xyz[j+l]-xyz[3*seed+l])**2/12;
    }
    scale=Math.max(1e-20,scale);
    for(let i=0;i<seen.length;i++){
      let v=seen[i];while(v){
        const bit=31-Math.clz32(v),j=8*i+7-bit;v^=1<<bit;
        traffic[c[j]]++;
        if(!tm[j]){silent[j]=1;neg[c[j]]++;nneg++}
      }
    }
    assert.equal(nneg,e.stop+e.wait);
    for(let g=1;g<K;g++)if(a[g]||neg[g]){
      const t0=g*K,one=start[g],two=late[g],whole=a[g],reject=neg[g];
      for(let j=1;j<K;j++){
        const val=p[t0+j],r=rev[t0+j];v1[j]+=one*val;v2[j]+=two*val;v3[j]+=whole*val;v4[j]+=whole*r;
        away[j]+=reject*val;backNeg[j]+=reject*r;
      }
    }
    const rank0=rank[code],size=area[code],comp=2*ncore/Math.max(1,ncore+size)-1,disp=1-dist[code]/Math.max(1,size);
    const sample=m.dump22?new Float64Array(K*29):null;
    const local=m.dump22?new Float64Array(n*14).fill(NaN):null;
    let pm=1,nm=1,pg=0,ng=0;
    for(let g=1;g<K;g++)if(mass[g]){
      const j0=code*K+g,w=p[j0]/255,r=rev[j0]/255;
      let cos=0;for(let k=0;k<32;k++)cos+=f[seed*32+k]*center[g*32+k];
      const front=v1[g]/(255*Math.max(1,n1)),delayed=v2[g]/(255*Math.max(1,n2)),
        flow=v3[g]/(255*ncore),back=v4[g]/(255*Math.max(1,area[g]));
      const l=g*3,rad=((mean[l]-mx)**2+(mean[l+1]-my)**2+(mean[l+2]-mz)**2+var21[g])/scale;
      logR[g]=Math.log1p(rad);basis[g]=1/(1+rad);cosine[g]=cos;
      const state=[1,rank0,rank[g],comp,disp,cos,w,r,Math.sqrt(w*r),0,0,front,delayed,flow,back,Math.sqrt(flow*back),
        a[g]/mass[g],traffic[g]/mass[g],0,rank0*w,rank0*flow,logR[g],basis[g],
        neg[g]/mass[g],away[g]/(255*Math.max(1,nneg)),backNeg[g]/(255*Math.max(1,area[g]))];
      let z=0;for(let k=0;k<26;k++)z+=b[k]*state[k];
      pot[g]=z;
      const signed=2/(1+Math.exp(-z))-1;
      if(signed>0){up[g]=signed*(mass[g]-a[g]);pm+=up[g];if(up[g])pg++}
      if(signed<0){dn[g]=-signed*a[g];nm+=dn[g];if(dn[g])ng++}
      if(sample)sample.set(state,g*29);
    }
    // One parallel exchange. No group may return its own evidence to itself.
    for(let g=1;g<K;g++)if(up[g]||dn[g]){
      const po=up[g]/(255*pm),ne=dn[g]/(255*nm),off=K*g;
      for(let j=1;j<K;j++)if(j!==g){const w=p[off+j];ep[j]+=po*w;en[j]+=ne*w}
    }
    const initial=e.touched,initialStop=e.stop;
    // The neutral point for negative evidence is the query prevalence,
    // while an added member also has to pay for a possible false positive.
    const risk=option.split('-')[0];
    const bf=risk==='scale'||risk==='bf'||risk==='jac'||risk==='soft';
    const cut=risk==='scale'?model.cut*(1+rank0)*.5:bf&&risk!=='bf'?model.cut:0;
    const priorOdds=Math.log((ids.length+.5)/(Math.max(0,ptr[K]-ids.length)+.5));
    const revoke=bf?Math.min(cut,priorOdds):0;
    let sent=0,plus=0,minus=0,hold=0,groups=0,renew=0,oldStop=0,oldWait=0,first=0,second=0,end=0,prevent=0;
    for(let g=1;g<K;g++)if(mass[g]){
      const z=pot[g]+b[39]*ep[g]+b[40]*en[g];
      if(sample){sample.set([ep[g],en[g],z],29*g+26)}
      const linked=p[code*K+g]||rev[code*K+g]||v3[g]||v4[g]||ep[g];
      const ready=z>=release&&!!linked;
      const activate=risk==='soft'?cut/(1+Math.exp(-z)):cut;
      if(!ready&&!a[g]&&!ends[g]&&!(traffic[g]&&z>=release))continue;
      if(ready)groups++;
      for(let q=ptr[g];q<ptr[g+1];q++){
        const j=index[q],st=tm[j];
        if(st===1)continue;
        const k=j>>>3,flag=128>>>(j&7),old=!!(seen[k]&flag);
        if(!st&&(z<release||(!old&&(!ready||noRelay))))continue;
        sent++;
        if(!old){seen[k]|=flag;e.touched++}
        let near=0,early=0,veto=0,dot=0;
        for(let l=0;l<12;l++){
          const ii=adj[12*j+l],tick=tm[ii];
          if(tick>0&&tick<4)near++;
          if(tick===2)early++;
          veto+=silent[ii];
        }
        for(let l=0;l<32;l++)dot+=f[32*seed+l]*f[32*j+l];
        const t=3*j,rad=((xyz[t]-mx)**2+(xyz[t+1]-my)**2+(xyz[t+2]-mz)**2)/scale;
        const dc=dot-cosine[g],dl=Math.log1p(rad)-logR[g],dr=1/(1+rad)-basis[g];
        const v=z+b[26]*dc+b[27]*near/12+b[28]*early/12+(old?b[29]:0)+(st===2?b[30]:0)+b[31]*dl+b[32]*dr+
          b[33]*veto/12+(st?b[34]:0)+(st===4?b[35]:0)+b[36]*dc*near/12+(st?b[37]*near/12:0)+b[38]*Math.max(0,-dr);
        if(local)local.set([dc,near/12,early/12,+old,+(st===2),dl,dr,veto/12,+!!st,+(st===4),dc*near/12,st?near/12:0,Math.max(0,-dr),v],14*j);
        if(st){
          // Agreement on exit: the address and the observed soma must both oppose.
          if(v>=revoke||noRevoke||(!bf&&model.agreement&&z>=0))continue;
          minus++;revoked[k]|=flag;
          if(st===4){
            if(net.closed21(j))e.terminalStop--;else e.terminalWait--;
            e.terminal--;end++;
          }else if(net.firing22[j]===1){e.same--;first++}
          else{assert.equal(net.firing22[j],2);e.cross--;second++}
        }else if(v>=activate){
          added[plus++]=j;relayed[k]|=flag;
          if(!old)renew++;else if(net.closed21(j))oldStop++;else oldWait++;
        }else{
          inhibited[k]|=flag;hold++;
          if(v-b[33]*veto/12-b[38]*Math.max(0,-dr)-b[40]*en[g]>=activate)prevent++;
        }
      }
    }
    if(sample){
      fs.writeFileSync(dir+'/x22',Buffer.from(sample.buffer));fs.writeFileSync(dir+'/h22',Buffer.from(local.buffer));
    }
    const fresh=e.touched-initial;
    Object.assign(e,{baseTouched:initial,baseStop:initialStop,positiveGroups22:pg,negativeGroups22:ng,groups22:groups,
      sent22:sent,new22:fresh,newFire22:renew,relayed22:plus,revoked22:minus,inhibited22:hold,
      oldStop22:oldStop,oldWait22:oldWait,revokeSame22:first,revokeCross22:second,revokeTerminal22:end,vetoFlip22:prevent});
    e.stop+=fresh-renew-oldStop+minus;e.wait-=oldWait;e.events+=sent;e.cross+=plus;
    assert(e.stop>=0&&e.wait>=0&&e.same>=0&&e.cross>=0&&e.terminal===e.terminalWait+e.terminalStop);
    orig.blocked+=fresh-renew-oldStop+minus;
    if(plus||minus){
      const all=new Int32Array(ids.length+plus-minus),waves=[];
      let count=0,i=0;
      for(const stop of orig.waves){
        if(stop>ncore)break;
        for(;i<stop;i++){const j=ids[i];if(!(revoked[j>>>3]&(128>>>(j&7))))all[count++]=j}
        if(!waves.length||waves.at(-1)<count)waves.push(count)
      }
      assert.equal(i,ncore);
      if(plus){all.set(added.subarray(0,plus),count);count+=plus;waves.push(count)}
      for(;i<ids.length;i++){const j=ids[i];if(!(revoked[j>>>3]&(128>>>(j&7))))all[count++]=j}
      if(e.terminal)waves.push(count);
      assert.equal(count,all.length);orig.ids=all;orig.waves=waves;
    }
    if(option==='scale-correct'||option==='scale-rate')(option==='scale-rate'?require('./rate.cjs'):require('../../confirm/code/local.cjs')).feedback(net,m,dir,m.c22?.params,{n,adj,c,p,f,seed,tm,orig,cosine,pot,ep,en,rank0,scale,xyz,mx,my,mz,mass,K,b,relayed,revoked});
    orig.propagateMs+=performance.now()-begin;
    return orig;
  }
}
function field(dir){
  const {m,make}=base.field(dir);
  let shared=null;
  return {m,make(method){
    const [root,ext]=method.split('+relay21+'),[old,signed]=root.split('+signed22+');
    const u=make(old);
    if(!ext&&!signed)return u;
    if(!shared)shared=prior.prepare(dir,m,u.net.d.dictionary);
    if(ext){
      const [arm,opt='']=ext.split('+');prior.attach(u,shared,m.fit21.fits[arm],opt,m,dir);
    }else{
      const [arm,opt='']=signed.split('+');attach22(u,shared,m.fit22.fits[arm],opt,m,dir);
    }
    return u
  }};
}
module.exports={field,sha,attach22};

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
       if(net.raster22&&tag==='U22C'){
         for(const [name,arr] of Object.entries(net.raster22))
             fs.appendFileSync(dir+'/'+name+'.bits',arr);
       }
       const bytes=Buffer.from(out.ids.buffer,out.ids.byteOffset,out.ids.byteLength);
       fs.writeFileSync(fd,bytes);
       rec.push({seed,ends:m.interactive?out.waves:undefined,N:out.ids.length,ms,cpu_ms:(delta.user+delta.system)/1000,waves:out.waves.length,blocked:out.blocked,anchor_ms:out.anchorMs,pulse_ms:out.propagateMs,...e,sha:sha(bytes)})
    }
    fs.closeSync(fd);if(hits!==null)fs.closeSync(hits);validate();
    fs.writeFileSync(dir+'/'+tag+'.json',JSON.stringify({rec,unit,stats:net.stats,method}))
 }
}
