'use strict';
// A second synchronous tick operates on the frozen pre-tick ledger.
// Visibility is a prompt-independent compressed optical measurement, not a mask.
const fs=require('node:fs'),assert=require('node:assert/strict');
const op=require('./optics.node');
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
function describe(ledger,opt,beta){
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

  const ids=new Int32Array(M),x=new Float64Array(M),importance=new Float64Array(M);
  op.score(Uint32Array.of(n,seed,M),c,p,f,seen,adj,tm,Float64Array.of(rank0,broad,mx,my,mz,scale,size,viewTotal,b[39],b[40]),
      cosine,pot,ep,en,xyz,mass,active,byGroup,root,opt.mass,opt.sum,opt.freq,view,coef,Float64Array.from(beta),x,importance,ids);
  return {x,ids,importance,active,size};
}
function feedback(net,m,dir,arm,ledger){
  const {orig,seed,tm,n}=ledger;

  assert.ok(!m.collect23 && arm.startsWith('Optical/jac'));
  const {x,ids,importance,active,size}=describe(ledger,net.table23,m.fit23.fits.Optical.params[0]);
  return apply(net,ledger,m.fit23.fits,arm,x,ids,importance,active,size,m.scaleS)
}
module.exports={load,feedback,D};


// Project the learned probability ordering onto feasible visible-TP and
// visible-FP budgets. All probabilities/costs are from this branch only.
function apply(net,ledger,model,arm,x,ids,importance,active,size,scaleS){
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
    const z=x[r];
    const p=score[r]=Math.min(1,Math.max(0,z));
    idx[available++]=r;
    total+=w*p;
    if(active[id]){tp+=w*p;fp+=w*(1-p);mass+=w}
  }
  const order=idx.subarray(0,available);
  op.order(Uint32Array.of(n,N,available),order,score,ids,active);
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
  let scaleCut=0,scaleAdded=0,scaleRemoved=0;
  if((mode==='exposure'||mode==='path')){
    const a=Math.min(1-1e-12,Math.max(1e-12,Math.expm1(size*Math.log(1e4))/1e4));
    const z=scaleS.b+scaleS.w*(Math.log(a)-Math.log1p(-a));
    scaleCut=1/(1+Math.exp(z));
  }
  if(feasible)for(let k=0;k<available;k++){
    const r=order[k],i=ids[r],wanted=k<count;
    if(+wanted===active[i])continue;
    if((mode==='exposure'||mode==='path')){
      // Keep the incumbent on disagreement. No post-test masks or size labels.
      if(wanted&&score[r]<=scaleCut){scaleAdded++;continue}
      if(!wanted&&score[r]>=scaleCut){scaleRemoved++;continue}
    }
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
  if((mode==='exposure'||mode==='path'))Object.assign(e,{scaleCut,blockedAdd:scaleAdded,blockedRemove:scaleRemoved});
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

  if(mode==='path')filterPath(net,ledger,ids,importance,score,scaleS);
}
// A causal local path is a sufficient witness. For every disconnected active cell
// ask the learned optical unit for positive support at the seed component's scale.
function filterPath(net,ledger,ids,importance,score,spec){
  const {n,orig,seed,adj,tm}=ledger,table=net.table23,e=orig.events;
  const list=orig.ids,queue=new Int32Array(list.length),flag=new Uint8Array(n);
  for(const j of list)flag[j]=1;
  let a=0,b=1;queue[0]=seed;flag[seed]=2;
  const area=new Float64Array(15);
  while(a<b){
    const i=queue[a++];
    for(let v=0;v<15;v++)area[v]+=table.mass[i*16+v];
    for(let k=0;k<12;k++){
      const h=adj[i*12+k];if(flag[h]!==1)continue;
      for(let j=0;j<12;j++)if(adj[12*h+j]===i){
        flag[h]=2;queue[b++]=h;break;
      }
    }
  }
  let mean=0;
  for(let v=0;v<15;v++)mean+=area[v]/Math.max(1,table.total[v])/15;
  mean=Math.min(1-1e-12,Math.max(1e-12,mean));
  const gate=1/(1+Math.exp(spec.b+spec.w*(Math.log(mean)-Math.log1p(-mean))));
  let gone=0,considered=0;
  for(let r=0;r<ids.length;r++){
    const i=ids[r];
    if(flag[i]!==1||!(importance[r]>0))continue;
    considered++;
    if(score[r]>=gate)continue;
    gone++;flag[i]=0;
    if(tm[i]===4){
      if(net.closed21(i))e.terminalStop--;else e.terminalWait--;
      e.terminal--;
    }else if(!tm[i])e.cross--;
    else if(net.firing22[i]===1)e.same--;
    else{assert.equal(net.firing22[i],2);e.cross--}
    e.stop++;
  }
  if(gone){
    const out=new Int32Array(list.length-gone),waves=[];
    let k=0,w=0;
    for(const stop of orig.waves){
      for(;k<stop;k++)if(flag[list[k]])out[w++]=list[k];
      if(!waves.length||waves.at(-1)<w)waves.push(w);
    }
    assert.equal(w,out.length);assert.equal(out[0],seed);
    orig.ids=out;orig.waves=waves;orig.blocked+=gone;
  }
  e.events+=considered;
  assert(e.stop>=0&&e.same>=0&&e.cross>=0&&e.terminal===e.terminalStop+e.terminalWait);
  Object.assign(e,{fromS:list.length,coreP:b,considerP:considered,gateP:gate,areaP:mean,withdrawP:gone});
}
