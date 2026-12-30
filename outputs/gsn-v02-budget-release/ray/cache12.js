// Use immutable, content-addressed resources. Never trust data from disk without a digest.
let w10cache;
function storage12(){
 return w10cache??=Promise.resolve().then(()=>caches.open('gsn-surfaces-33')).catch(()=>null)
}
async function W10fetch(path,priority='auto',retry=false){
 const url=new URL(path,self.location.href).href,cache=await storage12();
 const hit=!retry&&await cache?.match(url).catch(()=>null);
 if(hit)return hit;
 const resp=await fetch(url,{priority,cache:retry?'reload':'default'});
 if(!resp.ok)throw Error('资源下载失败 '+resp.status);
 if(cache&&resp.status===200)cache.put(url,resp.clone()).catch(()=>{});
 return resp
}
async function W10read(desc,dir='',priority='auto',onbytes=()=>{},retry=false){
 const entries=await Promise.all(desc.parts.map(async p=>{
   const r=await W10fetch(dir+p,priority,retry),b=await r.arrayBuffer();
   if(!retry)onbytes(b.byteLength);return b
 }));
 try{
  const blob=new Blob(entries);
  if(blob.size!==desc.packed)throw Error('资源不完整');
  const digest=async()=>{
   if(!globalThis.crypto?.subtle||!desc.sha)return;
   const b=entries.length===1?entries[0]:await blob.arrayBuffer();
   const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',b)),x=>x.toString(16).padStart(2,'0')).join('');
   if(hash!==desc.sha)throw Error('资源校验失败')
  };
  const [raw]=await Promise.all([new Response(blob.stream().pipeThrough(new DecompressionStream(desc.kind))).arrayBuffer(),digest()]);
  if(raw.byteLength!==desc.raw)throw Error('解压失败');
  return raw
 }catch(e){
  const cache=await storage12();
  await Promise.all(desc.parts.map(p=>cache?.delete(new URL(dir+p,self.location.href)).catch(()=>null)));
  if(retry)throw e;
  return W10read(desc,dir,priority,onbytes,true)
 }
}
