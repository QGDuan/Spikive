'use strict';
// A single front-to-back optical pick, never a nearest-centre substitution.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const o=path.resolve(__dirname,'../..');
const {pixelRay}=require(path.join(o,'gsn-v19/runtime/camera.cjs'));
const native=require(path.join(__dirname,'../work/photons.node'));
const [folder,scene,panel]=process.argv.slice(2);
assert(['extended','frontier'].includes(panel));
const read=f=>JSON.parse(fs.readFileSync(f,'utf8'));
const qs=read(0),cameras=read(path.join(o,'gsn-v29',panel,'judge/cameras.json'))[scene];
const lookup=new Map(cameras.map(x=>[x.view,x]));
const m=read(path.join(folder,'sam2.json')),b=fs.readFileSync(path.join(folder,'sam2.ply'));
assert.equal(b.length,m.header+440*m.n);
assert.equal(crypto.createHash('sha256').update(b).digest('hex'),m.ply_sha);
const tree=native.prepare(b.subarray(m.header));
let ms=[];
const result=qs.map(r=>{
 const ray=pixelRay({view:r.src,x:r.x,y:r.y},lookup,true);
 const t=performance.now(),hit=Array.from(native.pick(tree,ray.frame,false));
 ms.push(performance.now()-t);
 assert(Number.isInteger(hit[0])&&hit[0]>=-1&&hit[0]<m.n);
 return hit;
});
process.stdout.write(JSON.stringify({result,ms}));
