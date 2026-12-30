'use strict';
const _spRoot = process.env.SPIKIVE_ROOT || require('node:path').resolve(__dirname,'../../..');
const _spData = process.env.SPIKIVE_DATA || _spRoot + '/data';
// A scene is sealed by its own ready/*.json. This script never reads task
// answers or any old graph. Canonical row order, lossless PLY channel bytes.
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto'),A=require('node:assert/strict'),z=require('node:zlib');
const home=path.resolve(__dirname,'../studio'),ray=path.resolve(__dirname,'../../gsn-v35/ray'),root=process.env.SRC35||(_spData+'/gsn-v35');
const tag=process.argv[2],args=require('node:util').parseArgs({args:process.argv.slice(3),options:{fit:{type:'string'},ply:{type:'string'},name:{type:'string'}}}).values;
const fit=path.resolve(args.fit||path.join(root,'fit')),ply=path.resolve(args.ply||path.join(fit,'ply'));
const name=args.name||'direct';A.match(name,/^[A-Za-z0-9_-]+$/);A.match(tag,/^d_[A-Za-z0-9_]+$/);
const rel=path.join(home,'work',name),models=path.join(rel,'w14d'),meta=path.join(rel,'meta');
for(const d of [models,meta])fs.mkdirSync(d,{recursive:true});
const hash=b=>crypto.createHash('sha256').update(b).digest('hex'),read=(d,p)=>fs.readFileSync(path.join(d,p));
const atomic=(dest,b)=>{const temp=dest+'.'+process.pid+'.tmp';fs.writeFileSync(temp,b);fs.renameSync(temp,dest)};
const W14=require(path.join(ray,'worker29.js'));
const stamp=performance.now(),ready=read(fit,'ready/'+tag+'.json'),r=JSON.parse(ready),n=r.n,key=tag+'_sam2',k='eval/learn/V30/'+key;
A.equal(tag,r.scene);A.equal(r.teacher,'sam2');A.equal(r.method,'V30');A.equal(r.style,'odds');A.equal(r.levels,255);A.ok(r.addresses>=1&&r.addresses<=2048);
A.ok(n>=1&&n<1048576&&r.frozen);
const geometry=JSON.parse(read(path.resolve(__dirname,'../../gsn-v35/studio'),'checks/optics35.json')).surfaces[tag];
A.equal(geometry.n,n);A.equal(geometry.geometrySha,r.geometry_sha);A.equal(geometry.xyzSha,r.xyz_sha);
function verified(p,h){const b=read(fit,p);A.equal(hash(b),r[h],p);return b}
function binary(file,h,T,len){const b=verified(file,h);A.equal(b.byteLength,len*T.BYTES_PER_ELEMENT);return new T(b.buffer,b.byteOffset,len)}
function field(){
 const a=read(ply,tag+'/sam2.ply'),q=JSON.parse(read(ply,tag+'/sam2.json'));
 A.equal(q.n,n);A.equal(q.geometry_sha,r.geometry_sha);A.equal(a.length,q.header+440*n);A.equal(hash(a),q.ply_sha);
 const xyz=new Float32Array(n*3),f=new Float32Array(n*32),u=new Uint8Array(xyz.buffer),v=new Uint8Array(f.buffer);
 for(let i=0,p=q.header;i<n;i++,p+=440){u.set(a.subarray(p,p+12),12*i);v.set(a.subarray(p+244,p+372),128*i)}
 A.equal(hash(xyz),r.xyz_sha);A.equal(hash(f),q.feature_sha);
 // A separately requested frozen field is recorded even when geometry matches.
 if(!args.ply){A.equal(q.ply_sha,r.ply_sha);A.equal(q.feature_sha,r.feature_sha)}
 return {xyz,f,q}
}
const {xyz,f,q}=field(),adj=binary('eval/'+tag+'.adj','adj_sha',Uint32Array,12*n),codes=binary(k+'.idx','idx',Uint16Array,n),W=binary(k+'.aff','W',Uint8Array,2048**2);
A.ok(codes.every(v=>v<2048)&&adj.every(v=>v<n));A.equal(new Set(codes).size,r.addresses);
const T=JSON.parse(verified('models/time12/'+key+'.json','time_sha')),S=JSON.parse(verified('models/end14/'+key+'.json','end_sha')),L=JSON.parse(read(fit,k+'.json'));
for(const h of [T,S,L]){A.equal(h.scene,tag);A.equal(h.teacher,'sam2')}
A.equal(T.feature_sha,r.feature_sha);A.equal(T.adj_sha,r.adj_sha);A.equal(S.feature,r.feature_sha);A.equal(S.adj,r.adj_sha);
A.equal(L.idx,r.idx);A.equal(L.W,r.W);A.equal(L.feature,r.feature_sha);A.equal(L.geometry,r.geometry_sha);
const weights=T.w,read14=S.sphere;A.equal(weights.length,5);A.equal(read14.length,4);A.ok([...weights,...read14].every(Number.isFinite));
const net=W14.makePure11({n,xyz,adj,codes,W,weights,read14},f,'learned-odds');
net.finish();
const local=net.d.local,gsha=hash(local),c=local.length,coeff=Buffer.allocUnsafe(2*c);
for(let i=0;i<c;i++){coeff[i]=local[i]&255;coeff[c+i]=(local[i]>>>8)&15}
const build=performance.now()-stamp;
function make(raw,marker){
 const payload=z.deflateSync(raw,{level:1});A.ok(z.inflateSync(payload).equals(raw));
 const sha=hash(payload),partSize=8*1024*1024,parts=[],pieces=[];
 for(let p=0;p<payload.length;p+=partSize){
  const piece=payload.subarray(p,p+partSize),filename=tag+marker+sha.slice(0,20)+'-'+parts.length+'.bin';
  atomic(path.join(models,filename),piece);parts.push(filename);pieces.push(hash(piece))
 }
 return {kind:'deflate',raw:raw.length,packed:payload.length,sha,parts,pieces}
}
const map={},raw=Buffer.allocUnsafe(72+xyz.byteLength+adj.byteLength+codes.byteLength+W.byteLength+f.byteLength);
let off=0;
function add(k,typed,type,planar=false){
 const b=Buffer.from(typed.buffer,typed.byteOffset,typed.byteLength),size=typed.BYTES_PER_ELEMENT;
 map[k]=[off,type,typed.length,planar];
 if(!planar)b.copy(raw,off);
 else for(let a=0;a<size;a++)for(let i=0,t=off+a*typed.length;i<typed.length;i++)raw[t+i]=b[i*size+a];
 off+=b.length
}
add('temporal',Float64Array.from(weights),'<f8');add('end14',Float64Array.from(read14),'<f8');
add('xyz',xyz,'<f4',true);add('f',f,'<f4',true);add('adj',adj,'<u4',true);
add('codes',codes,'<u2',true);add('W',W,'|u1');A.equal(off,raw.length);
const active=make(raw,'-'),edge=make(coeff,'-fixed-');
const entry={n,mode:'physical35',sha:active.sha,map,...active,xyzSha:r.xyz_sha,featureSha:q.feature_sha,fSha:q.feature_sha,graphSha:gsha,geometrySha:r.geometry_sha,edges:{...edge,source:active.sha}};
A.equal(hash(read(fit,'ready/'+tag+'.json')),hash(ready));
const receipt={scene:tag,rule:r.rule,decoder:r.method,name,ready:hash(ready),fit,ply,plySha:q.ply_sha,trainingFeature:r.feature_sha,extraField:q.feature_sha!==r.feature_sha,geometrySha:r.geometry_sha,worker:hash(read(ray,'worker29.js')),W:r.W,idx:r.idx,adj:r.adj_sha,time:r.time_sha,end:r.end_sha,entry,buildMs:build,totalMs:performance.now()-stamp};
atomic(path.join(meta,tag+'.json'),JSON.stringify(receipt,null,2)+'\n');
console.log(tag,n,gsha.slice(0,18),active.packed,edge.packed,Math.round(build),Math.round(receipt.totalMs))

