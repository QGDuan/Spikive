'use strict';
// Emit a static worker, with no eval at runtime. Parameters and graph are
// attached by pack14.py, never chosen from scene identity in the application.
const fs=require('node:fs'),path=require('node:path'),a=require('node:assert/strict');
const root=path.resolve(process.argv[2]),recipe=process.argv[3];
let src=fs.readFileSync(__dirname+'/fast13.js','utf8');
function replaceOnce(before,after){
 a.equal(src.split(before).length,2,before);
 src=src.replace(before,after)
}
if(recipe!=='base'){
 src=require('./pulse14.cjs').build(recipe,src,true);
 src="'use strict';\n"+src.replace("'use strict';\n",'');
 replaceOnce('return {codes,W,weights:Array.from(pack.temporal)};',`check(pack.end14?.length===4&&pack.end14.every(Number.isFinite),'终端参数不完整');
 return {codes,W,weights:Array.from(pack.temporal),read14:Array.from(pack.end14)};`);
 const cubic=!recipe.endsWith('_linear');
 if(cubic){
   replaceOnce('return {directions,weights,sh,active,target}',`return {directions,weights,sh,active,target,kernel:d.kernel14(seed)}`);
   replaceOnce('return {n,d:{row,relay:local,local,dictionary:f},predict',`// Materialise the 12 support values only for the inspected source.
 function kernel14(i){
   const out=[];
   for(let k=0;k<12;k++){
     const j=adj[12*i+k],x=xyz[3*j]-xyz[3*i],y=xyz[3*j+1]-xyz[3*i+1],z=xyz[3*j+2]-xyz[3*i+2];
     const inv=1/Math.sqrt(x*x+y*y+z*z||1);
     out.push([x*inv,y*inv,z*inv,edge(i,j)])
   }
   return out
 }
 return {n,d:{row,relay:local,local,dictionary:f,kernel14},predict`);
   replaceOnce(' // Lazily compute the constant and first-degree real SH moments of the',' // The positive zonal kernel (1 + cos(angle))^3 spans real SH 0..3 on the');
   replaceOnce('  let q0=0,qx=0,qy=0,qz=0,dx=0,dy=0,dz=0;','');
   replaceOnce('   dx+=x;dy+=y;dz+=z;q0+=s;qx+=s*x;qy+=s*y;qz+=s*z','');
   replaceOnce('const s=sim[k]=edge(i,j);','sim[k]=edge(i,j);');
 }
 if(src.includes('function query14(')){
   // Only reciprocal votes are shipped. Avoid a redundant second K^2 pass.
   src=src.replace(/,mass=new Float64Array\(K\);/,';').replace(/   let v=0;for\(let j=1;j<K;j\+\+\)v\+=W\[K\*i\+j\].*?\n/,'\n');
   src=src.replace(/ const near=mode.startsWith\('local'\)[^\n]*/,' const num=3;')
    .replace(/      if\(\(mode==='reciprocal'.*\)z\*=/,'      z*=')
    .replace(/      if\(mode==='(cavity|wide|dense)'\&?[^\n]*\n/g,'\n')
    .replace(/     if\(mode==='blend'[^\n]*\n/g,'\n')
    .replace(/     if\(mode==='admit'[^\n]*\n/g,recipe.includes('residual')?'     a=(a+base)/2;\n':'\n');
 }
 // Epoch wrap also invalidates the core membership stamps.
 src=src.replace('epoch=1;stamp.fill(0);done.fill(0)','epoch=1;stamp.fill(0);done.fill(0);mem.fill(0)');
 src=src.replace('const {z,u:unc,cut}=context(seed);','const {z,u:unc,cut}=context(seed);');
}
if(recipe.startsWith('equal_')||recipe.startsWith('sphere_')){
 src=src.replace(/    const angular=1.*\n    const anchor=.*\n/,'')
        .replace('const core=b,[b0,prior,pair,gain]=weights;', 'const core=b;')
        .replace("     if(mode==='floor')a=Math.min(a,base);","")
        .replace(/\n{3,}/g,'\n\n')
        .replace(' const mem14', ' const mem14')
        .replace(' const fixed=mode===', ' const fixed=mode===');
 if(recipe.startsWith('sphere_'))src=src.replace(/    const source=W\[codes\[seed\].*\n/,'');
 // Keep an independent core stamp even for the optional fixed-window control.
 src=src.replace('const readout14=new Int32Array(n);','const coreEpoch14=new Uint32Array(n),readout14=new Int32Array(n);')
        .replace('done.fill(0);mem.fill(0)','done.fill(0);mem.fill(0);coreEpoch14.fill(0)')
        .replace('mem[seed]=epoch;done','coreEpoch14[seed]=epoch;done')
        .replace('mem[j]=epoch;done','coreEpoch14[j]=epoch;done')
        .replace('done[j]===epoch&&mem[j]===epoch','coreEpoch14[j]===epoch')
        .replace('if(mem[v]===epoch)mass','if(coreEpoch14[v]===epoch)mass');
}
const file=path.join(root,'decode12.js');
fs.writeFileSync(file+'.part',src);fs.renameSync(file+'.part',file);
