'use strict';
// A second synchronous tick operates on the frozen pre-tick ledger.
// Visibility is a prompt-independent compressed optical measurement, not a mask.
const fs=require('node:fs'),assert=require('node:assert/strict');
const NV=15,D=40;
function load(dir,n,sha,m) {
  const file=fs.readFileSync(dir+'/optics');
  assert.equal(sha(file),m.optics);assert.equal(file.length,16*n);
  const mass=new Float32Array(n*16),sum=new Float32Array(n),root=new Float32Array(n*16),freq=new Float32Array(n);
  const total=new Float64Array(NV),lut=Float64Array.from({length:256},(_,k)=>Math.pow(2,k/16)-1);
  for(let j=0;j<n;j++){
    let t=0,q=0;
    for(let k=0;k<NV;k++){
      const i=j*16+k,z=lut[file[i]];
      t+=z;q+=z*z;total[k]+=z;mass[i]=z;
    }
    if(t>0)for(let k=0;k<NV;k++)root[j*16+k]=Math.sqrt(mass[j*16+k]/t);
    sum[j]=t;freq[j]=q>0?t*t/(NV*q):0;
    mass[j*16+15]=file[j*16+15]/255;
  }
  return {mass,sum,root,freq,total};
}
function describe(ledger,opt){
  const {seed,n,K,orig,c,p,f,seen,adj,tm,rank0,cosine,pot,b,ep,en,mx,my,mz,scale,xyz,mass}=ledger;
  const active=new Uint8Array(n),byGroup=new Uint32Array(K),list=orig.ids,src=c[seed];
  const view=new Float64Array(NV),coef=new Float64Array(NV),root=opt.root;
  for(const i of list){
    active[i]=1;byGroup[c[i]]++;
    for(let k=0;k<NV;k++)view[k]+=opt.mass[i*16+k];
  }
  let meanArea=0,sumArea=0,viewTotal=0;
  for(let k=0;k<NV;k++){
    meanArea+=view[k]/Math.max(1,opt.total[k])/NV;
    const a=opt.mass[seed*16+k];sumArea+=a/(1+a);
    viewTotal+=view[k];
  }
  for(let k=0;k<NV;k++){
    const a=opt.mass[seed*16+k];
    // Inference proxy for the unavailable reference union in each view.
    coef[k]=(sumArea>0?(a/(1+a))/sumArea:1/NV)/Math.max(1,view[k]);
  }
  const size=Math.log1p(meanArea*1e4)/Math.log(1e4),broad=Math.log1p(list.length)/Math.log1p(n);
  const M=orig.events.touched+1;
  const ids=new Int32Array(M),x=new Float32Array(M*D),importance=new Float64Array(M);
  let pos=0;
  for(let byte=0;byte<seen.length;byte++){
    let mask=seen[byte];
    while(mask){
      const bit=31-Math.clz32(mask),i=byte*8+7-bit;mask^=1<<bit;
      const g=c[i],st=tm[i],a=+active[i];
      ids[pos]=i;
      const q=p[src*K+g]/255,back=p[g*K+src]/255;
      let sim=0;for(let l=0;l<32;l++)sim+=f[32*i+l]*f[32*seed+l];
      let near=0,delayed=0,prior=0,local=0,positive=0,negative=0,agr=0,agreeAll=0;
      for(let l=0;l<12;l++){
        const h=adj[i*12+l],on=active[h];if(h===i||!c[h])continue;
        const w=Math.sqrt(p[c[h]*K+g]*p[g*K+c[h]])/255;
        near+=on;delayed+=on&&!tm[h]?1:0;prior+=tm[h]&&tm[h]!==4?1:0;
        local+=(c[h]===g)*on;
        positive+=w*on;negative+=w*(1-on);
        const v=opt.mass[16*h+15];agr+=v*on;agreeAll+=v;
      }
      let overlap=0,co=0,mv=0;
      for(let k=0;k<NV;k++){
        overlap+=root[seed*16+k]*root[i*16+k];
        co+=Math.sqrt((view[k]/Math.max(1e-9,viewTotal)))*root[i*16+k];
        mv+=coef[k]*opt.mass[i*16+k];
      }
      importance[pos]=mv;
      const d=((xyz[i*3]-mx)**2+(xyz[i*3+1]-my)**2+(xyz[i*3+2]-mz)**2)/scale;
      const gvote=Math.tanh((pot[g]+b[39]*ep[g]+b[40]*en[g])*.5);
      const self=(byGroup[g]-a)/Math.max(1,mass[g]-1),nb=near/12;
      const sw=opt.mass[16*i+15],op=(agr+.5)/(agreeAll+1);
      // Fixed baseline: first 26 channels never use the optical table.
      const v=[1,rank0,broad,sim,sim-cosine[g],q,back,Math.sqrt(q*back),gvote,
        1/(1+d),Math.log1p(d),nb,prior/12,delayed/12,local/12,positive/12,negative/12,
        (positive+.5)/(positive+negative+1),self,rank0*sim,rank0*nb,+(st===2),+(st===3),+(st===4),a,sim*nb,
        size,overlap,co,opt.freq[i],opt.freq[seed],sw,Math.log1p(opt.sum[i])/8,op,op-nb,
        sim*overlap,co*nb,size*sim,size*nb,overlap*q];
      assert.equal(v.length,D);x.set(v,pos*D);pos++;
    }
  }
  assert.equal(pos,M);
  return {x,ids,importance,active,size};
}
function feedback(net,m,dir,arm,ledger){
  const {orig,seed,tm,n}=ledger;
  const {x,ids,importance,active,size}=describe(ledger,net.table23);
  if(m.collect23){
    const fs=require('node:fs');
    fs.appendFileSync(dir+'/design',Buffer.from(x.buffer));
    fs.appendFileSync(dir+'/indices',Buffer.from(ids.buffer));return;
  }
  return apply(net,ledger,m.fit23.fits,arm,x,ids,importance,active,size)
}
module.exports={load,feedback,D};


// Project the learned probability ordering onto feasible visible-TP and
// visible-FP budgets. All probabilities/costs are from this branch only.
function apply(net,ledger,model,arm,x,ids,importance,active,size){
  const {orig,seed,tm,silent,n}=ledger;
  const [fit,policy,mode='']=arm.split('/');
  const spec=model[fit],b=spec.params[policy.startsWith('pair')?1:0];
  const N=ids.length,e=orig.events;
  const score=new Float64Array(N),idx=new Int32Array(N);
  const old=orig.ids;
  let total=0,fp=0,tp=0,available=0,freeze=0,mass=0;
  for(let r=0;r<N;r++){
    const id=ids[r];if(id===seed)continue;
    if(mode==='unit'||fit==='Center')importance[r]=1;
    const w=importance[r];
    if(!(w>0)){freeze++;continue}
    let z=0;for(let k=0;k<b.length;k++)z+=x[r*D+k]*b[k];
    const p=score[r]=Math.min(1,Math.max(0,z));
    idx[available++]=r;
    total+=w*p;
    if(active[id]){tp+=w*p;fp+=w*(1-p);mass+=w}
  }
  const order=idx.subarray(0,available);
  order.sort((a,b)=>score[b]-score[a]||active[ids[b]]-active[ids[a]]||ids[a]-ids[b]);
  // For fixed prefix p, expected true area and false area are both monotone.
  // A crossing integer need not meet both constraints. In that case abstain.
  let low=tp>0?-1:0,high=0,good=0,bad=0,point=0;
  const tau=policy.endsWith('jac')?tp/Math.max(1e-18,mass+total):.5;
  for(let k=0;k<available;k++){
    const r=order[k],w=importance[r],p=score[r];
    good+=p*w;bad+=(1-p)*w;
    if(low<0&&good>=tp-1e-11)low=k+1;
    if(bad<=fp+1e-11)high=k+1;
    if(p>tau)point=k+1;
  }
  const count=policy.endsWith('lo')?low:policy.endsWith('hi')?high:Math.min(high,Math.max(low,point));
  const vetoes=new Uint8Array(n),more=new Int32Array(N);
  let add=0,minus=0,newTP=tp,newFP=fp;
  const feasible=low>=0&&low<=high;
  if(feasible)for(let k=0;k<available;k++){
    const r=order[k],i=ids[r],wanted=k<count;
    if(+wanted===active[i])continue;
    if(wanted){
      if(mode==='norelay')continue;
      more[add++]=i;
      if(silent[i]&&!net.closed21(i))e.wait--;else e.stop--;
      e.cross++;
    }else{
      if(mode==='norevoke')continue;
      vetoes[i]=1;minus++;
      if(tm[i]===4){
        if(net.closed21(i))e.terminalStop--;else e.terminalWait--;
        e.terminal--;
      }else if(!tm[i])e.cross--;
      else if(net.firing22[i]===1)e.same--;
      else{assert.equal(net.firing22[i],2);e.cross--}
      e.stop++;
    }
    const signed=importance[r]*(wanted?1:-1);
    newTP+=score[r]*signed;newFP+=(1-score[r])*signed;
  }
  if(!mode||mode==='unit')assert(newTP>=tp-1e-8&&newFP<=fp+1e-8);
  const before=old.length;
  if(add||minus){
    const ids=new Int32Array(before+add-minus),waves=[];
    let at=0,k=0,terminal=before;
    while(terminal>1&&tm[old[terminal-1]]===4)terminal--;
    for(const stop of orig.waves){
      if(stop>terminal)break;
      for(;k<stop;k++)if(!vetoes[old[k]])ids[at++]=old[k];
      if(!waves.length||waves.at(-1)<at)waves.push(at)
    }
    assert.equal(k,terminal);
    if(add){ids.set(more.subarray(0,add),at);at+=add;waves.push(at)}
    for(;k<before;k++)if(!vetoes[old[k]])ids[at++]=old[k];
    if(e.terminal)waves.push(at);
    assert.equal(at,ids.length);orig.ids=ids;orig.waves=waves;
  }
  e.events+=available;orig.blocked+=minus-add;
  assert(e.stop>=0&&e.wait>=0&&e.same>=0&&e.cross>=0&&e.terminal===e.terminalStop+e.terminalWait);
  const cut=feasible&&count?score[order[count-1]]:1;
  Object.assign(e,{pre23:before,relay23:add,revoke23:minus,eligible23:available,unknown23:freeze,area23:size,
      cut23:cut,low23:low,high23:high,abstain23:+!feasible,predTP23:tp,predFP23:fp,deltaTP23:newTP-tp,deltaFP23:newFP-fp});
}
