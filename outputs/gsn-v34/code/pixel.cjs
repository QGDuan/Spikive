// Cast the exact mapped subpixel ray, without rounding to a different photograph.
const fs=require("node:fs"),path=require("node:path"),assert=require("node:assert/strict");
const O=path.resolve(__dirname,'../..');
const {pixelRay}=require(path.join(O,'gsn-v19/runtime/camera.cjs'));
const native=require(path.join(O,'gsn-v18/robot/picker.node'));
const [root,scene,folder,mode]=process.argv.slice(2);
const get=p=>JSON.parse(fs.readFileSync(p));
const qs=get(root+'/rays/'+scene+'.json'),table=get(root+'/cameras/'+scene+'.json');
const m=get(folder+'/sam2.json'),b=fs.readFileSync(folder+'/sam2.ply');
assert.equal(m.ply_sha,require('node:crypto').createHash('sha256').update(b).digest('hex'));
const tree=native.prepare(b.subarray(m.header));
const out=qs.map(r=>{
 const map=table[r.src],core=mode==='core';
 const ray=pixelRay({view:r.src,x:core?r.x0:r.x,y:core?r.y0:r.y},new Map([[r.src,core?map.old:map.new]]),false);
 const hit=Array.from(native.pick(tree,ray.frame,false));
 if(core)assert.equal(hit[0],r.old);
 return hit;
});
process.stdout.write(JSON.stringify(out))
