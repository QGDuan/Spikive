let vectorModule12;
function vector12(d,n,order){
 const levels=d.codes.length/n;
 check(levels===16&&d.books.length===levels*256*32&&order.length===n);
 try{
  vectorModule12??=new WebAssembly.Module(Uint8Array.from(atob(vector12Bytes),x=>x.charCodeAt(0)));
  const ptr=131072,cb=ptr+4*n,code=cb+d.books.length*4,base=code+d.codes.length;
  const pages=Math.ceil((base+128*n)/65536);
  const memory=new WebAssembly.Memory({initial:pages,maximum:pages});
  const api=new WebAssembly.Instance(vectorModule12,{env:{memory}}).exports;
  new Uint32Array(memory.buffer,ptr,n).set(order);
  const books=new Float32Array(memory.buffer,cb,d.books.length);
  for(let j=0;j<books.length;j++)books[j]=halfword(d.books[j]);
  new Uint8Array(memory.buffer,code,d.codes.length).set(d.codes);
  api.expand(n,ptr,code,cb,levels,base);
  return {f:new Float32Array(memory.buffer,base,n*32),path:'SIMD'}
 }catch(err){
  return {f:features(d,n,order),path:'JS'}
 }
}
