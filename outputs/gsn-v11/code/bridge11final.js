function prepare(shared,order,cameras){
 const n=order.length,adj=new Uint32Array(n*12),picks={};
 check(shared.adj.length===12*n);
 for(let i=0;i<n;i++){
  const j=order[i];
  for(let k=0;k<12;k++){
   const z=shared.adj[12*i+k],q=i+((z>>>1)^-(z&1));
   adj[12*j+k]=order[q]
  }
 }
 for(const c of cameras)if(shared['pick'+c.view])picks[c.view]=shared['pick'+c.view];
 const K=2048,W=new Uint8Array(K*K);
 check(shared.hebb.length===K*(K+1)/2);
 let k=0;
 for(let i=0;i<K;i++)for(let j=0;j<=i;j++)W[i*K+j]=W[j*K+i]=shared.hebb[k++];
 const history={codes:shared.basis,W,A:shared.probes,V:shared.spikes};
 return {n,order,adj,cameras,picks,history}
}
// For a content-matched local PLY keep the original 32-D row and center for propagation.
// Browser-visible splats retain the same compressed display path.
async function native11(file,m){
 const web=file.size===m.webBytes, offset=web?m.offset:2893;
 check(web||file.size===m.n*440+2893);
 const width=web?93:110, end=offset+width*m.n*4;
 const a=new Float32Array(await file.slice(offset,end).arrayBuffer());
 const readout=web?new Uint8Array(await file.slice(end).arrayBuffer()):null;
 const xyz=new Float32Array(3*m.n), f=new Float32Array(m.n*32);
 for(let i=0;i<m.n;i++){
  const u=width*i,b=32*i;let norm=0;
  for(let j=0;j<3;j++)xyz[i*3+j]=a[u+j];
  for(let j=0;j<32;j++){const x=a[u+61+j];f[b+j]=x;norm+=x*x}
  if(!web&&norm>0){const factor=1/Math.sqrt(norm);for(let j=0;j<32;j++)f[b+j]*=factor}
 }
 return {xyz,f,readout}
}
// Only the selected neurons are read. Unseen points never contribute an intercept.
function pooled11(f,ids){
 const start=performance.now(),mean=new Float64Array(32);let count=0;
 for(const id of ids){
  let s=0;
  for(let k=0;k<32;k++){const x=f[32*id+k];mean[k]+=x;s+=x*x}
  if(s>0)count++
 }
 if(count)for(let k=0;k<32;k++)mean[k]/=count;
 return {mean:Float32Array.from(mean),seen:count,ms:performance.now()-start}
}
