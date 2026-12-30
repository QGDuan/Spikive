// The offline package stores each immutable binary part as a self-contained
// local script so double-clicking works even when file:// fetch is blocked.
const localParts=new Map();
function supplyPart(path,data){localParts.get(path)?.(data)}
async function packageFetch(path,{signal}={}){
 if(!/^\.\/(data|context)\/[a-z0-9/-]+\.bin$/.test(path))throw Error('找不到数据分片');
 if(signal?.aborted)throw new DOMException('已切换','AbortError');
 return new Promise((resolve,reject)=>{
  const el=document.createElement('script');
  function end(){if(localParts.get(path)===supply)localParts.delete(path);signal?.removeEventListener('abort',stop);el.remove()}
  function stop(){end();reject(new DOMException('已切换','AbortError'))}
  function supply(encoded){
   end();
   try{
    let b;
    if(Uint8Array.fromBase64)b=Uint8Array.fromBase64(encoded);
    else{const s=atob(encoded);b=new Uint8Array(s.length);for(let j=0;j<s.length;j++)b[j]=s.charCodeAt(j)}
    resolve(new Response(b))
   }catch(e){reject(e)}
  }
  signal?.addEventListener('abort',stop,{once:true});
  el.onerror=()=>{end();reject(Error('本地分片不存在，请完整解压后重试'))};
  localParts.set(path,supply);
  el.src=path+'.js';
  document.head.append(el)
 })
}
