// Execute the shipping Worker in separate, minimal realms. Only the five
// permitted packs for the active model exist. Remove camera ID tables and
// erase the language head. Require exact firing order on all recorded seeds.
'use strict';
const fs=require('node:fs'),vm=require('node:vm'),path=require('node:path'),zlib=require('node:zlib'),crypto=require('node:crypto'),a=require('node:assert/strict');
const root=path.resolve(__dirname,'..'),ray=root+'/ray',source=fs.readFileSync(ray+'/decode12.js','utf8');
const packs=require(ray+'/data10/manifest.json');
const keys=require(process.env.P11_TMP+'/keys.json');
const hash=v=>crypto.createHash('sha256').update(v).digest('hex');
async function check(sc,t){
 const k=sc+'-'+t,p=sc+'_'+t;
 const ids=[sc+'-gs',sc+'-geo',k+'-pose',k,k+'-syn'];
 const manifest=Object.fromEntries(ids.map(id=>[id,structuredClone(packs[id])]));
 // The browser needs picks to turn pixel coordinates into seeds. For this
 // isolation test, provide the common seed directly and remove all pick pairs.
 const allowed=new Map();
 for(const [id,m]of Object.entries(manifest)){
  const compressed=Buffer.concat(m.parts.map(x=>fs.readFileSync(ray+'/data10/'+x)));
  a.equal(hash(compressed),m.sha);
  const blob=zlib.inflateSync(compressed);
  for(const [name,[pos,kind,n]]of Object.entries(m.map)){
   if(/^pick/.test(name))delete m.map[name];
   if(name==='readout'){a.equal(kind,'|u1');blob.fill(0,pos,pos+n)}
  }
  allowed.set(m,blob)
 }
 const log=[],used=new Set();
 const scope={self:{postMessage(data){if(data.type==='error')throw Error(data.message);log.push(data)}},
  importScripts:x=>a.equal(x,'cache12.js'),navigator:{deviceMemory:4},
  W10read:async m=>{a(allowed.has(m));used.add(m);return allowed.get(m)},
  performance,atob,WebAssembly,console};
 vm.runInNewContext(source,scope);
 const send=data=>scope.self.onmessage({data});
 await send({type:'load',scene:sc,teacher:t,cameras:[],manifest});
 a.equal(used.size,5);
 const loaded=log.pop();
 a.equal(loaded.type,'loaded');a(!new Uint8Array(loaded.head).some(Boolean));
 a.equal(Object.keys(loaded.picks).length,0);
 const proof=require(root+'/metrics/p11_ids/'+p+'_W12.json');
 const states=[],seeds=keys[p].seeds;
 for(let i=0;i<seeds.length;i++){
  const seed=seeds[i];
  await send({type:'click',teacher:t,seed});
  const x=log.pop();a.equal(x.type,'result');
  a.equal(JSON.stringify(x.waves),JSON.stringify(proof.waves[i]));
  states.push(Buffer.from(x.ids.buffer));
 }
 const digest=hash(Buffer.concat(states));a.equal(digest,proof.proof.result);
 // A substituted teacher identity must fail before attempting inference.
 manifest[k+'-syn'].teacher='wrong';
 await a.rejects(()=>send({type:'teacher',scene:sc,teacher:t,cameras:[],manifest}));
 const row={scene:sc,teacher:t,n:seeds.length,registeredPacks:ids.length,files:used.size,headZero:true,otherTeachers:0,cameras:0,misbindingRejected:true,orderAndWavesMatched:true,hash:digest};
 console.log(JSON.stringify(row))
}
(async()=>{for(const t of ['sam1','sam2','dinov3','radio'])await check(process.argv[2],t)})().catch(e=>{console.error(e);process.exitCode=1});
