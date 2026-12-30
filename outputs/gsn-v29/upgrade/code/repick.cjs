'use strict';
// Render geometry varies, the perspective ray is held fixed across versions.
const fs=require('fs'),path=require('path'),assert=require('assert/strict'),crypto=require('crypto');
const U=path.join(__dirname,'..'),V=path.join(U,'..'),O=path.join(V,'..');
const native=require(path.join(O,'gsn-v18/robot/picker.node'));
const {pixelRay}=require(path.join(O,'gsn-v19/runtime/camera.cjs'));
const read=p=>JSON.parse(fs.readFileSync(p));
const [opt,newP,s,clicks]=process.argv.slice(2), extra=s.startsWith('d_');
const cam=read(extra?path.join(V,'extended/judge/cameras.json'):path.join(O,'gsn-v23/objects/cameras.json'))[s];
const registry=new Map(cam.map(x=>[x.view,x]));
function pick(file){
 const m=read(file+'.json'),b=fs.readFileSync(file+'.ply');
 assert.equal(b.length,440*m.n+m.header);
 assert.equal(crypto.createHash('sha256').update(b).digest('hex'),m.ply_sha);
 const tree=native.prepare(b.subarray(m.header));
 return read(clicks).map(r=>{
  const ray=pixelRay({view:r.src,x:r.x,y:r.y},registry,true);
  return Array.from(native.pick(tree,ray.frame,false))
 });
}
const seeds=pick(opt),refined=pick(newP),query=read(clicks);
assert.deepEqual(seeds.map(s=>s[0]),query.map(q=>q.seed));
console.log(JSON.stringify({query,seeds,refined}));
