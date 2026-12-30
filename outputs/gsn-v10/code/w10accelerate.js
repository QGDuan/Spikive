// SIMD is optional. A restrictive static-site policy, browser support or an allocation
// failure can select the JavaScript implementation of the same probability model.
let receiveModule;
function fastTeacher(d,n,order,b,v,count){
 if(typeof receiveBytes==='undefined'||typeof WebAssembly==='undefined')return null;
 const levels=d.codes.length/n;
 check(Number.isInteger(levels)&&levels>0&&d.books.length===levels*256*32);
 try{
  if(!receiveModule)receiveModule=new WebAssembly.Module(Uint8Array.from(atob(receiveBytes),x=>x.charCodeAt(0)));
  const offset=131072,entry=offset+4096,fn=entry+1024,bn=fn+n*128;
  const row=(bn+b.byteLength+15)&~15,exposure=row+n*60;
  const queueOff=exposure+n*12,wavesOff=queueOff+n*4,startsOff=wavesOff+4*(n+2);
  const edgeOff=startsOff+4*(n+1),pages=Math.ceil((edgeOff+n*27*4)/65536);
  const memory=new WebAssembly.Memory({initial:pages,maximum:pages});
  const api=new WebAssembly.Instance(receiveModule,{env:{memory,exp:Math.exp}}).exports;
  const bits=new Int32Array(memory.buffer,entry,15*12),values=new Float32Array(memory.buffer,entry,15*12);
  const f=new Float32Array(memory.buffer,fn,n*32),tokens=new Uint8Array(memory.buffer,bn,b.length);
  tokens.set(b);
  new Float32Array(memory.buffer,offset,417).set(d.stop);
  new Float32Array(memory.buffer,offset+2048,417).set(d.reliability);
  for(let k=0;k<15;k++){
   const a=v[k],j=k*12;
   bits[j]=a.dict;bits[j+1]=a.stride;bits[j+2]=a.quality;bits[j+3]=a.node;bits[j+4]=a.c;
   bits[j+5]=a.rows;bits[j+6]=a.cols;bits[j+7]=a.offset
  }
  // Stage the compressed inputs and the candidate means in the future BFS arena.
  const ord=row,cb=ord+4*n,code=cb+4*d.books.length;
  const size=Math.max(...v.map(z=>z.rows));
  const means=row,weights=means+count*128,tmp=weights+4*count,support=tmp+size*128;
  if(Math.max(code+d.codes.length,support+4*size)>memory.buffer.byteLength)return null;
  new Uint32Array(memory.buffer,ord,n).set(order);
  new Float32Array(memory.buffer,cb,d.books.length).set(Float32Array.from(d.books,halfword));
  new Uint8Array(memory.buffer,code,d.codes.length).set(d.codes);
  api.decode(n,ord,code,cb,levels,fn);
  new Uint8Array(memory.buffer,row,132*count).fill(0);
  api.pool(n,bn,fn,entry,means,weights,tmp,support);
  const sums=new Float32Array(memory.buffer,means,32*count).slice(),mass=new Float32Array(memory.buffer,weights,count).slice();
  const starts=new Uint32Array(memory.buffer,startsOff,n+1),edges=new Uint32Array(memory.buffer,edgeOff,27*n);
  const queue=new Int32Array(memory.buffer,queueOff,n),waves=new Int32Array(memory.buffer,wavesOff,n+2);
  function prepare(surface){
   new Uint8Array(memory.buffer,exposure,n*15).set(surface);
   api.prepare(bn,fn,offset,offset+2048,entry,row,exposure,n);
   new Int32Array(memory.buffer,exposure,n*3).fill(0);
   starts[0]=0
  }
  function run(seed,z,epoch,start,tAnchor){
   const count=api.propagate(seed,z.S,z.mx,n,epoch,startsOff,edgeOff,exposure,queueOff,wavesOff);
   const elapsed=performance.now()-tAnchor;
   return {ids:queue.slice(0,count),waves:Array.from(waves.subarray(2,2+waves[0])),blocked:waves[1],anchorMs:tAnchor-start,propagateMs:elapsed}
  }
  function setPrompt(z){
   for(let i=0;i<15;i++){
    const h=z.prompt[i],j=i*12;
    bits[j+5]=h.code;bits[j+6]=h.winner;bits[j+7]=h.label;
    values[j+8]=h.conf;values[j+9]=h.surf;values[j+10]=h.w;values[j+11]=h.a
   }
  }
  return {f,tokens,sums,mass,edges,starts,prepare,setPrompt,run}
 }catch(_){return null}
}
