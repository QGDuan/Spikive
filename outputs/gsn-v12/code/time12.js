// Per-model, per-reconstruction leaky integrate-and-fire readout.
// No previous decoder, camera, task label or old mask is required.
// Call begin per stimulus, push each live arc once until fired or stopped.
function makeTime12(weights, n, mode='learned') {
  const params = weights.w || weights;
  if (!Number.isSafeInteger(n) || n < 1 || (weights.n !== undefined && weights.n !== n)
      || !['learned','same','flat','posterior'].includes(mode)
      || params.length !== 5 || !params.every(Number.isFinite)) throw Error('time12 parameters');
  const [bias,prior,pair,gain,decay] = params;
  if (Math.min(prior,pair,gain,decay)<0 || decay>1) throw Error('nonmonotonic time12 weights');
  const rho = mode==='same' ? 0 : mode==='flat' ? 1 : decay;
  const stamp = new Uint32Array(n), last = new Uint32Array(n);
  const now = new Float64Array(n), old = new Float64Array(n), need = new Float64Array(n);
  let epoch=0, same=0, cross=0, stop=0, events=0, touched=0, recycled=0, maxGap=0;
  function begin() {
    if (++epoch===0xffffffff) { epoch=1;stamp.fill(0) }
    same=cross=stop=events=touched=recycled=maxGap=0;
  }
  function first(j) { return stamp[j]!==epoch }
  // Invert the saturating current gain*m/(1+m) once per touched receiver.
  // A finite pulse train cannot compensate a non-positive upper bound.
  function required(p,cs) {
    if (mode==='posterior') return p>=.5 ? 0 : -1;
    const base = bias + prior*(2*p-1) + pair*cs;
    return base>=0 ? 0 : base+gain>0 ? -base/(base+gain) : -1;
  }
  // nowMass and oldCredit here are already SH-weighted, the latter decayed.
  function score(p,cs,nowMass,oldCredit) {
    const req=required(p,cs);
    if (req<0) return -1;
    if (nowMass>=req) return 1;
    return rho>0 && nowMass+oldCredit>=req ? 2 : 0;
  }
  // Returns -1 (stop), 0 (wait), 1 (current alone), 2 (history needed).
  // p, cs are consumed only on first contact. ce=cos(i,j), sh in (0,1].
  function push(j,t,p,cs,ce,sh) {
    events++;
    if (stamp[j]!==epoch) {
      stamp[j]=epoch;touched++;last[j]=t;now[j]=old[j]=0;
      need[j]=required(p,cs);
      if (need[j]<0) {stop++;return -1}
    } else if (last[j]!==t) {
      const gap=t-last[j];
      recycled++;if (gap>maxGap) maxGap=gap;
      old[j]=(old[j]+now[j])*(gap===1?rho:rho**gap);
      last[j]=t;now[j]=0;
    }
    now[j]+=sh*(1+Math.max(-1,Math.min(1,ce)))*.5;
    if (now[j]>=need[j]) {same++;return 1}
    if (now[j]+old[j]>=need[j]) {cross++;return 2}
    return 0;
  }
  function stats() {
    return {same,cross,stop,wait:touched-same-cross-stop,events,touched,recycled,maxGap,decay:rho};
  }
  return {begin,first,push,score,required,stats,decay:rho,usesCos:pair!==0};
}
if (typeof module!=='undefined' && module.exports) module.exports.makeTime12=makeTime12;
