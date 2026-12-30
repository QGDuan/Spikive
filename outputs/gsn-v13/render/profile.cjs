'use strict';
// Offline loop counters for the same single-lane view. No profiling code
// is embedded in the browser renderer and instrumentation is not timed.
const fs=require('node:fs'),assert=require('node:assert/strict');
const {scene,pose,sha,ray,cfg}=require('./scene.cjs');
function instrument(root){
 const code=fs.readFileSync(root+'/w10splat.js','utf8');
 const profile=code
  .replace('for(let l=0;l<count;l++){','let visible=0, horizonCount=0, pixels=0, candidates=0, valid=0, active=0,maxArea=0;for(let l=0;l<count;l++){')
  .replace('let red=dc[j]','visible++; horizonCount+=horizon; let live=0, covered=0; let red=dc[j]')
  .replace('const Uy=u1*delta','covered+=Math.max(0,hi-lo+1);const Uy=u1*delta')
  .replace('const denom=1-p*uu','candidates++;const denom=1-p*uu')
  .replace('const mass=a*w0;', 'valid++;live++;const mass=a*w0;')
  .replace('  }\n }\n for(let j=0;j<raster.length','  }\n if(live)active++;pixels+=covered;maxArea=Math.max(maxArea,covered);\n }\n for(let j=0;j<raster.length')
  .replace('raster[j+3]=a*255\n }','raster[j+3]=a*255\n }\n return {count,visible,horizonCount,active,pixels,candidates,valid,maxArea}');
 return new Function('module',profile+';return module.exports.draw')({exports:{}});
}
const oldDraw=instrument(ray),newDraw=instrument(process.env.T13+'/new');
const rows=[];
for(const sc of Object.keys(cfg.catalog)){
 const p=pose(scene(sc,'sam2'));
 const old=oldDraw(p),rgba=sha(p.raster),ids=sha(p.idbuf);
 const fresh=newDraw(p);
 assert.equal(sha(p.raster),rgba);assert.equal(sha(p.idbuf),ids);
 assert.equal(old.valid,fresh.valid);assert.equal(old.active,fresh.active);
 rows.push({sc,teacher:'sam2',width:p.w,height:p.h,old,new:fresh,rgba,ids});
 console.log(sc,old.horizonCount,old.pixels,fresh.pixels,old.valid);
}
fs.writeFileSync('metrics/footprint.json',JSON.stringify(rows,null,1))
