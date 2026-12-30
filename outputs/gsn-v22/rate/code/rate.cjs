'use strict';
const fs=require('node:fs'),assert=require('node:assert/strict');
const old=require('../../code/field22.cjs'),sha=old.sha;
const D=20;
function feedback(net,m,dir,weights,ctx) {
  const {n,adj,c,p,f,seed,tm,orig,cosine,pot,ep,en,rank0,scale,xyz,mx,my,mz,mass,K,b,relayed,revoked}=ctx;
  const active=orig.ids,N=active.length;
  const fire=new Uint8Array(n),hist=new Uint32Array(K);
  const x=new Float32Array(D*N);
  for(const j of active){fire[j]=1;hist[c[j]]++}
  // Every local message uses the pre-veto state. No read of any output in this tick.
  for(let i=0;i<N;i++){
    const j=active[i],g=c[j],cs=c[seed];
    let own=0,near=0,plus=0,minus=0,total=0,totalW=0,insideW=0,local=0,max=0;
    for(let l=0;l<12;l++){
      const k=adj[12*j+l],a=c[k];if(k===j||!a)continue;
      let h=0;for(let t=0;t<32;t++)h+=f[32*j+t]*f[32*k+t];
      const v=Math.min(1,Math.max(0,(1+h)*.5)),w=Math.sqrt(p[a*K+g]*p[g*K+a])/255;
      total+=v;totalW+=w;
      if(fire[k]){near++;plus+=v;insideW+=w;max=Math.max(v,max);if(a===g)own++}
      else minus+=v;
      if(tm[k]&&tm[k]!==4)local++;
    }
    let sim=0;for(let t=0;t<32;t++)sim+=f[seed*32+t]*f[j*32+t];
    const d=((xyz[3*j]-mx)**2+(xyz[3*j+1]-my)**2+(xyz[3*j+2]-mz)**2)/scale;
    const z=pot[g]+b[39]*ep[g]+b[40]*en[g];
    const v=[1,rank0,sim,sim-cosine[g],p[cs*K+g]/255,p[g*K+cs]/255,
      Math.tanh(z*.5),Math.log1p(d),1/(1+d),near/12,own/12,local/12,plus/12,minus/12,
      (plus+.5)/(total+1),(insideW+.5)/(totalW+1),max,(hist[g]-1)/Math.max(1,mass[g]-1),
      rank0*sim,rank0*near/12];
    x.set(v,D*i);
  }
  if(m.collect22){
    const subset=m.subset22;
    const h=net.q22++,slots=net.rows22.subarray(h*subset,(h+1)*subset);
    const table=new Int32Array(n).fill(-1);
    for(let i=0;i<N;i++)table[active[i]]=i;
    const rows=[];for(let i=0;i<slots.length;i++){
      const j=slots[i];if(table[j]>=0&&j!==seed)rows.push(i);
    }
    const feat=new Float32Array(rows.length*(D+2));
    for(let z=0;z<rows.length;z++){
      const j=slots[rows[z]],k=table[j];
      feat.set([h,rows[z]],z*(D+2));feat.set(x.subarray(D*k,D*k+D),z*(D+2)+2);
    }
    fs.appendFileSync(dir+'/events',feat);
    return;
  }
  const score=new Float64Array(N);let budget=0,proposed=0;
  for(let i=1;i<N;i++){
    let v=0;for(let k=0;k<D;k++)v+=x[i*D+k]*weights[k];
    score[i]=1/(1+Math.exp(v));
    if(tm[active[i]])budget+=score[i];else proposed+=score[i];
  }
  // Same priority as the count constraint, budget on mean predicted error.
  const n0=N-1-orig.events.relayed22;
  const risk=n0>0?budget/n0:0;
  const order=Array.from({length:N-1},(_,k)=>k+1);
  order.sort((i,j)=>score[j]-score[i]||Number(!!tm[active[i]])-Number(!!tm[active[j]])||active[i]-active[j]);
  let lost=0,dropOld=0,dropNew=0,dropEnd=0;
  const e=orig.events;
  for(const i of order){
    if(budget+proposed-lost<=risk*(N-1-dropOld-dropNew)+1e-11)break;
    const j=active[i],k=j>>>3,flag=128>>>(j&7);
    lost+=score[i];fire[j]=0;
    if(tm[j]){
      dropOld++;revoked[k]|=flag;e.revoked22++;
      if(tm[j]===4){
        dropEnd++;e.revokeTerminal22++;e.terminal--;
        if(net.closed21(j))e.terminalStop--;else e.terminalWait--;
      }else if(net.firing22[j]===1){e.same--;e.revokeSame22++}
      else{assert.equal(net.firing22[j],2);e.cross--;e.revokeCross22++}
    }else{
      dropNew++;relayed[k]&=~flag;e.relayed22--;e.cross--;e.inhibited22++;
      net.raster22.inhibited[k]|=flag;
    }
  }
  const next=new Int32Array(N-dropOld-dropNew),waves=[];
  let i=0,j=0;
  for(const stop of orig.waves){
    for(;i<stop;i++)if(fire[active[i]])next[j++]=active[i];
    if(j>(waves.at(-1)||0))waves.push(j);
  }
  assert.equal(j,next.length);assert.equal(next[0],seed);
  orig.ids=next;orig.waves=waves;e.stop+=dropOld+dropNew;orig.blocked+=dropOld+dropNew;
  Object.assign(e,{preDecision:N,dropOld,dropNew,dropEnd,n0,risk,fpAllowance:risk*(j-1),fpBefore:budget+proposed,fpAfter:budget+proposed-lost});
  assert(budget+proposed-lost<=risk*(j-1)+1.e-8);
}
module.exports={feedback};
