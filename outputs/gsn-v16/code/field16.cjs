'use strict';
/*
 * One membrane per physical family, one causal traversal per click.
 * A factor carries a trained directed address matrix, not a cached response.
 */
const fs=require('node:fs'), assert=require('node:assert/strict'), path=require('node:path'), crypto=require('node:crypto');
const lib=path.resolve(__dirname,'../../gsn-v14/ray/decode12.js');
const src=fs.readFileSync(lib,'utf8');
function sha(a){return crypto.createHash('sha256').update(a).digest('hex')}
function get(f,T){
 const b=fs.readFileSync(f);
 return new T(b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength));
}
const K=2048;
function factor({n,cs,raw,alpha},query14,task,args,method){
 const {valid,f,threshold}=args;
 const C=[0,1,2,3].map(l=>cs.subarray(l*n,(l+1)*n)),[c0,c1,c2,c3]=C;
 const [w0,w1,w2]=[0,1,2].map(l=>raw.subarray(l*K*K,(l+1)*K*K));
 const same=method.includes('uniform'),rms=method.includes('rms'),mid=method.includes('mid');
 const [a,b,c]=[0,1,2].map(k=>alpha.subarray(k*n,(k+1)*n));
 if(same)for(let i=0;i<n;i++){
   const s=1/((!!c0[i])+(!!c1[i])+(!!c2[i])||1);
   a[i]=c0[i]?s:0;b[i]=c1[i]?s:0;c[i]=c2[i]?s:0
 }
 function mix(i,x,y,z){
   const mean=a[i]*x+b[i]*y+c[i]*z;
   if(!rms&&!mid)return mean;
   const v=Math.sqrt(a[i]*x*x+b[i]*y*y+c[i]*z*z);
   return mid?(mean+v)*.5:v
 }
 function syn(i,j){
   const x=w0[c0[i]*K+c0[j]],y=w1[c1[i]*K+c1[j]];
   const p=c2[i]*K,q=c3[i]*K,d=c2[j],e=c3[j];
   const z=(d===e&&p===q)?w2[p+d]:(w2[p+d]+w2[q+d]+w2[p+e]+w2[q+e])*.25;
   return mix(i,x,y,z)/255
 }
 const levels=C.map((codes,k)=>{
    const W=[w0,w1,w2,w2][k],post=new Float32Array(K);
    const query=query14({...args,n,codes,W,post},'reciprocal');
    const context=task({n,codes,W,K});
    return {query,context,post}
 });
 const [p,q,r,s]=levels.map(l=>l.post);
 let source=-1,z=0,cut=0,unc=0;
 function run(i){
   source=i;z=cut=unc=0;
   const w=[a[i],b[i],c[i]*.5,c[i]*.5];
   for(let k=0;k<4;k++){
      const v=levels[k];
      v.query(i);
      const y=v.context(i);
      z+=w[k]*y.z;unc+=w[k]*y.u;cut+=w[k]*y.cut
   }
 }
 function base(j){
   const u=c2[j],v=c3[j];
   return mix(source,p[c0[j]],q[c1[j]],.25*(r[u]+s[u]+r[v]+s[v]))
 }
 return {run,base,syn,context:()=>({z,u:unc,cut})}
}
function modified(){
 let s=src;
 function replace(a,b){assert.equal(s.split(a).length,2,a);s=s.replace(a,b)}
 replace('function makePure11({read14','function makePure11({factors,method,read14');
 replace('const syn=(a,b)=>W[codes[a]*K+codes[b]]/255;',`
 const joint=factor(factors,query14,task,{n,codes,W,f,K,valid,adj,dot,threshold},method);
 const syn=joint.syn;`);
 replace('const query=query14({n,codes,W,f,K,valid,adj,dot,threshold,post},"reciprocal");','const query=joint.run;');
 replace('const context=task({n,codes,W,K});','const context=joint.context;');
 replace('const base=post[codes[j]],v=cs=dot(seed,j);','const base=joint.base(j),v=cs=dot(seed,j);');
 replace('agree+=Math.sqrt(W[c+e]*W[e*K+codes[j]])/255;obs++','const other=adj[12*j+r];agree+=Math.sqrt(syn(j,other)*syn(other,j));obs++');
 replace('const source=W[codes[seed]*K+codes[j]]/255;','const source=syn(seed,j);');
 const local={exports:{}};
 new Function('module','factor',s)(local,factor);return local.exports
}
const mixed=modified(),native=require(lib);
function field(dir){
 const m=JSON.parse(fs.readFileSync(dir+'/meta.json')),n=m.n;
 const xyz=get(dir+'/xyz',Float32Array),f=get(dir+'/features',Float32Array);
 const adj=get(dir+'/'+(m.adjfile||'adj'),Uint32Array);
 const parent=get(dir+'/parent',Int32Array),next=new Int32Array(parent.length).fill(-1);
 assert.equal(sha(f),m.feature);assert.equal(sha(adj),m.adj);assert.equal(sha(parent),m.parent);
 assert.equal(parent.length,m.total);assert.equal(sha(xyz),m.xyz);
 for(let i=n;i<parent.length;i++){const j=parent[i];assert(j>=0&&j<n);next[i]=next[j];next[j]=i}
 for(let i=0;i<n;i++){
   assert.equal(parent[i],i);let q=0;
   for(let k=0;k<32;k++)q+=f[i*32+k]**2;
   if(q>0){let r=1/Math.sqrt(q);for(let k=0;k<32;k++)f[i*32+k]*=r}
 }
 const unit=sha(f);
 const cs=get(dir+'/codes',Uint16Array),raw=get(dir+'/raw',Uint8Array);
 assert([n,4*n].includes(cs.length));assert([K*K,3*K*K].includes(raw.length));assert.equal(sha(raw),m.factors.raw);
 assert.equal(sha(cs),m.factors.codes);
 function make(method){
   let codes=cs.subarray(0,n),W=raw.subarray(0,K*K),factors=null;
   const joint=method!=='base' && !m.packs[method];
   if(joint){
      const alpha=get(dir+'/alpha',Float32Array);
      const cal=method.split('_')[0].includes('cal'),study=method.split('_')[1];
      const matrix=study?get(dir+'/'+study,Uint8Array):cal?get(dir+'/cal',Uint8Array):raw;
      if(study)assert.equal(sha(matrix),m.extra[study]);
      assert.equal(sha(alpha),m.factors.alpha);if(cal&&!study)assert.equal(sha(matrix),m.factors.cal);
      factors={cs,raw:matrix,n,alpha}
   }else if(method!=='base'){
      const c=get(dir+'/'+method+'.codes',Uint16Array),g=get(dir+'/'+method+'.W',Uint8Array);
      assert.equal(sha(c),m.packs[method].codes);assert.equal(sha(g),m.packs[method].gain);
      codes=c;W=g
   }
   const net=(joint?mixed:native).makePure11({n,xyz,adj,codes,W,weights:m.weights,read14:m.read14,factors,method},f);
   function predict(seed){
      const result=net.predict(seed<0?-1:parent[seed]);
      if(seed<0)return result;
      assert.equal(parent[seed],result.ids[0]);
      let extra=0;
      for(const i of result.ids)for(let j=next[i];j!==-1;j=next[j])extra++;
      result.events.aliases=extra;
      if(!extra)return result;
      const ids=new Int32Array(result.ids.length+extra),waves=[];
      let k=0,head=0;
      for(const end of result.waves){
         for(;head<end;head++)for(let j=result.ids[head];j!==-1;j=next[j])ids[k++]=j;
         waves.push(k)
      }
      assert.equal(k,ids.length);
      const a=ids.indexOf(seed);assert(a>=0);ids[a]=ids[0];ids[0]=seed;
      return {...result,ids,waves}
   }
   return {net,predict,unit,validate(){assert.equal(sha(f),unit)}}
 }
 return {make,m}
}
module.exports={field,sha};
if(require.main===module){
 const dir=process.argv[2],{make,m}=field(dir);
 for(const [tag,method]of Object.entries(m.methods)){
    const {net,predict,unit,validate}=make(method);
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
       const bytes=Buffer.from(out.ids.buffer,out.ids.byteOffset,out.ids.byteLength);
       fs.writeFileSync(fd,bytes);
       rec.push({seed,ends:m.interactive?out.waves:undefined,N:out.ids.length,ms,cpu_ms:(delta.user+delta.system)/1000,waves:out.waves.length,blocked:out.blocked,anchor_ms:out.anchorMs,pulse_ms:out.propagateMs,...e,sha:sha(bytes)})
    }
    fs.closeSync(fd);validate();
    fs.writeFileSync(dir+'/'+tag+'.json',JSON.stringify({rec,unit,stats:net.stats,method}))
 }
}
